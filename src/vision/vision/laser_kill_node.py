

import os
import math
from collections import defaultdict

def quaternion_from_euler(roll, pitch, yaw):
    """RPY(外旋 X→Y→Z) → 四元数 (x, y, z, w)，替代 tf_transformations。"""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from std_msgs.msg import Bool, Int32
from geometry_msgs.msg import PointStamped
from visualization_msgs.msg import Marker
from gazebo_msgs.msg import ModelStates
from gazebo_msgs.srv import DeleteEntity, SpawnEntity, GetEntityState, GetModelList
from ur5e_gripper_control.msg import PestMeasure, PestFireTarget
import tf2_ros

class LaserKillNode(Node):
    def __init__(self):
        super().__init__('laser_kill_node')

        self.declare_parameter('tip_frame', 'laser_beam_tip')
        self.declare_parameter('child_prefix', 'pest')

        self.declare_parameter('max_targets', 100)
        self.declare_parameter('beam_radius', 0.025)
        self.declare_parameter('beam_reach', 0.40)

        self.declare_parameter('carry_refine_m', 0.03)

        self.declare_parameter('adjudicate_truth', True)

        self.declare_parameter('power', 12.0)
        self.declare_parameter('damage_threshold', 1.0)
        self.declare_parameter('damage_decay', 0.0)

        self.declare_parameter('use_mass_model', True)
        self.declare_parameter('lethal_energy_coeff', 2.0e5)
        self.declare_parameter('length_ema_alpha', 0.5)
        self.declare_parameter(
            'sdf_template',
            os.path.join(os.environ['GREENHOUSE_MODELS'], 'models/pest_template/pest.sdf'))

        self.declare_parameter(
            'sdf_template_green',
            os.path.join(os.environ['GREENHOUSE_MODELS'], 'models/pest_template/pest_green.sdf'))
        self.declare_parameter(
            'sdf_template_monarch',
            os.path.join(os.environ['GREENHOUSE_MODELS'], 'models/pest_template/pest_monarch.sdf'))

        self.declare_parameter(
            'respawn_pool_file',
            os.path.join(os.environ['GREENHOUSE_MODELS'], 'leaf_attach_poses.yaml'))
        self.declare_parameter('pool_origin_x', 0.0)
        self.declare_parameter('pool_origin_y', 0.0)
        self.declare_parameter('pool_origin_z', 0.0)

        self.declare_parameter('beam_standoff', 0.30)
        self.declare_parameter('beam_standoff_tol', 0.10)
        self.declare_parameter('beam_align_tol_deg', 15.0)
        self.tip_frame = self.get_parameter('tip_frame').value
        self.child_prefix = self.get_parameter('child_prefix').value
        self.max_targets = self.get_parameter('max_targets').value
        self.beam_radius = float(self.get_parameter('beam_radius').value)
        self.beam_reach = float(self.get_parameter('beam_reach').value)
        self.carry_refine_m = float(self.get_parameter('carry_refine_m').value)
        self.adjudicate_truth = bool(self.get_parameter('adjudicate_truth').value)
        self.power = float(self.get_parameter('power').value)
        self.threshold = float(self.get_parameter('damage_threshold').value)
        self.decay = float(self.get_parameter('damage_decay').value)
        self.use_mass_model = bool(self.get_parameter('use_mass_model').value)
        self.lethal_coeff = float(self.get_parameter('lethal_energy_coeff').value)
        self.length_alpha = float(self.get_parameter('length_ema_alpha').value)
        self.sdf_template_path = self.get_parameter('sdf_template').value
        self.beam_standoff = float(self.get_parameter('beam_standoff').value)
        self.beam_standoff_tol = float(self.get_parameter('beam_standoff_tol').value)
        self.beam_align_tol_deg = float(self.get_parameter('beam_align_tol_deg').value)

        self.pest_templates = {}
        for key, param, mesh_len in [
                ('orig', 'sdf_template', 0.5141),
                ('green', 'sdf_template_green', 1.0),
                ('monarch', 'sdf_template_monarch', 1.0)]:
            path = self.get_parameter(param).value
            try:
                with open(path, 'r') as f:
                    self.pest_templates[key] = (f.read(), mesh_len)
            except Exception as exc:
                self.get_logger().warn(f'failed to load {param} {path}: {exc}')
        self.sdf_xml = self.pest_templates.get('orig', ('', 1.0))[0]

        self.respawn_pool = []
        pool_file = self.get_parameter('respawn_pool_file').value
        ox = float(self.get_parameter('pool_origin_x').value)
        oy = float(self.get_parameter('pool_origin_y').value)
        oz = float(self.get_parameter('pool_origin_z').value)
        if pool_file:
            try:
                import yaml
                with open(pool_file, 'r') as f:
                    try:
                        data = yaml.safe_load(f)
                    except yaml.YAMLError:
                        self.get_logger().info(
                            'respawn pool safe_load failed (numpy tags); '
                            'using unsafe_load')
                        f.seek(0)
                        data = yaml.unsafe_load(f)
                entries = (data or {}).get('leaf_attach_poses', [])
                self.respawn_pool = [
                    (float(e['x']) + ox, float(e['y']) + oy, float(e['z']) + oz,
                     float(e['roll']), float(e['pitch']), float(e['yaw']))
                    for e in entries]
                self.get_logger().info(
                    f'respawn pool: {len(self.respawn_pool)} poses from {pool_file}')
            except Exception as exc:
                self.get_logger().warn(
                    f'failed to load respawn pool {pool_file}: {exc}; '
                    'fall back to canonical poses')

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=5.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.damage = defaultdict(float)
        self.length_est = {}
        self.last_time = self.get_clock().now()
        self.fire = False

        self.last_known = {}

        self.fire_anchor = {}

        self.truth_world = {}

        self._lk_diag = {}
        self._ticks = 0

        self.canonical_poses = {}
        self.alive = set()
        self.pest_ids = None
        self.bootstrapped = False
        self.bootstrap_queue = []
        self.spawn_queue = []
        self.respawning = False
        self.respawn_timer = None

        self.sub = self.create_subscription(Bool, '/laser_fire', self.fire_cb, 10)
        self.measure_sub = self.create_subscription(
            PestMeasure, '/pest_measure', self._on_measure, 10)
        self.fire_target_sub = self.create_subscription(
            PestFireTarget, '/pest_fire_target', self._on_fire_target, 10)
        self.truth_sub = self.create_subscription(
            ModelStates, '/model_states', self._on_model_states, 10)
        self.marker_pub = self.create_publisher(Marker, '/laser_beam', 10)
        self.killed_pub = self.create_publisher(Int32, '/pest_killed', 10)
        self.respawned_pub = self.create_publisher(Int32, '/pest_respawned', 10)

        self.beam_from_pub = self.create_publisher(
            PointStamped, '/laser_beam/from', 10)
        self.beam_to_pub = self.create_publisher(
            PointStamped, '/laser_beam/to', 10)
        self.beam_visible_pub = self.create_publisher(
            Bool, '/laser_beam/visible', 10)

        self.delete_client = self.create_client(DeleteEntity, '/delete_entity')
        self.spawn_client = self.create_client(SpawnEntity, '/spawn_entity')
        self.state_client = self.create_client(GetEntityState, '/get_entity_state')

        self.bootstrap_timer = self.create_timer(1.0, self._try_bootstrap)
        self.update_timer = None

        self.get_logger().info('laser_kill_node initializing...')

    def _try_bootstrap(self):

        if not hasattr(self, 'model_list_client'):
            self.model_list_client = self.create_client(
                GetModelList, '/get_model_list')
        if not self.model_list_client.wait_for_service(timeout_sec=0.3):
            return
        if not self.state_client.wait_for_service(timeout_sec=0.3):
            return
        if self.pest_ids is None:

            self.pest_ids = []
            fut = self.model_list_client.call_async(GetModelList.Request())
            fut.add_done_callback(self._on_model_list)

    def _on_model_list(self, future):
        resp = future.result()
        if resp is None:
            self.get_logger().error('GetModelList returned None; will retry')
            self.pest_ids = None
            return
        ids = []
        for n in resp.model_names:
            if n.startswith(self.child_prefix):
                try:
                    ids.append(int(n[len(self.child_prefix):]))
                except ValueError:
                    pass
        ids.sort()
        if not ids:
            self.get_logger().warn(
                f'no entities matching "{self.child_prefix}*" yet; retrying')
            self.pest_ids = None
            return
        if max(ids) > self.max_targets:
            self.get_logger().warn(
                f'{max(ids)} > max_targets={self.max_targets}; '
                'tracking all discovered pests (cap only warns, never drops)')
        self.pest_ids = ids
        self.get_logger().info(
            f'discovered pest ids: {len(ids)} -> {ids}')

        self.bootstrap_queue = list(ids)
        self._bootstrap_next()

    def _bootstrap_next(self):
        if not self.bootstrap_queue:
            return
        pid = self.bootstrap_queue.pop(0)
        req = GetEntityState.Request()
        req.name = f'{self.child_prefix}{pid}'
        req.reference_frame = 'world'
        f = self.state_client.call_async(req)
        f.add_done_callback(lambda fut, p=pid: self._on_state(fut, p))

    def _on_state(self, future, pid):
        resp = future.result()
        if resp is None or not resp.success:
            self.get_logger().warn(f'state query failed for pest{pid}; skipping')
        else:
            p = resp.state.pose.position
            self.canonical_poses[pid] = (p.x, p.y, p.z)
            self.alive.add(pid)
        self._bootstrap_next()
        if (self.pest_ids and
                len(self.canonical_poses) >= len(self.pest_ids) and
                not self.bootstrapped):
            self.bootstrapped = True
            self.bootstrap_timer.cancel()
            self.update_timer = self.create_timer(0.05, self.update)
            self.get_logger().info(
                f'bootstrap done: {len(self.canonical_poses)} pests, '
                f'starting update loop')

    def _on_measure(self, msg: PestMeasure):

        if msg.length <= 0:
            return
        pid = msg.id
        if pid in self.length_est:
            self.length_est[pid] = (self.length_alpha * msg.length +
                                    (1.0 - self.length_alpha) * self.length_est[pid])
        else:
            self.length_est[pid] = msg.length

    def _threshold_for(self, pid):
        """按质量致死模型返回该虫的致死阈值；无长度估计则退回固定阈值。"""
        if self.use_mass_model and pid in self.length_est:
            L = self.length_est[pid]
            return self.lethal_coeff * (L ** 3)
        return self.threshold

    def _on_fire_target(self, msg: PestFireTarget):

        if msg.id < 0:
            if self.fire_anchor:
                self.fire_anchor.clear()
            return
        self.fire_anchor[msg.id] = (msg.px, msg.py, msg.pz)
        self.get_logger().info(
            f'LK anchor pest{msg.id} @ ({msg.px:.3f},{msg.py:.3f},{msg.pz:.3f})')

    def _world_to_base(self, p):
        """世界系点 -> base_link 系（用最新 TF；lookup 失败返回 None）。"""
        try:
            tr = self.tf_buffer.lookup_transform(
                'base_link', 'world', rclpy.time.Time(),
                Duration(seconds=0.2))
        except tf2_ros.TransformException:
            return None
        t = tr.transform.translation
        q = tr.transform.rotation
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        qx, qy, qz, qw = q.x, q.y, q.z, q.w

        rx = ((1 - 2 * (qy * qy + qz * qz)) * x +
              2 * (qx * qy - qw * qz) * y + 2 * (qx * qz + qw * qy) * z)
        ry = (2 * (qx * qy + qw * qz) * x +
              (1 - 2 * (qx * qx + qz * qz)) * y +
              2 * (qy * qz - qw * qx) * z)
        rz = (2 * (qx * qz - qw * qy) * x + 2 * (qy * qz + qw * qx) * y +
              (1 - 2 * (qx * qx + qy * qy)) * z)
        return (rx + t.x, ry + t.y, rz + t.z)

    def _eval_point(self, pid):
        'Fix A: 返回本拍判杀参考点（base_link 系 xyz），无可用点返回 None。'
        if self.adjudicate_truth:
            tw = self.truth_world.get(pid)
            if tw is None:
                return None
            return self._world_to_base(tw)
        p = self.last_known.get(pid)
        if p is None:
            return None
        a = self.fire_anchor.get(pid)
        if a is not None:
            a_b = self._world_to_base(a)
            if a_b is not None:
                d_ref = math.sqrt((p[0] - a_b[0]) ** 2 +
                                  (p[1] - a_b[1]) ** 2 +
                                  (p[2] - a_b[2]) ** 2)
                if d_ref > self.carry_refine_m:
                    self.get_logger().info(
                        f'eval {self.child_prefix}{pid}: live {d_ref*1000:.0f}mm '
                        f'off anchor -> use anchor')
                    return a_b
        return p

    def _on_model_states(self, msg):
        """/model_states → 各 pest 模型 world 真位缓存（判杀真值源）。"""
        try:
            names = msg.name
            poses = msg.pose
            for i, name in enumerate(names):
                if not name.startswith(self.child_prefix):
                    continue
                try:
                    pid = int(name[len(self.child_prefix):])
                except ValueError:
                    continue
                if i >= len(poses):
                    continue
                pos = poses[i].position
                self.truth_world[pid] = (pos.x, pos.y, pos.z)
        except Exception as exc:
            self.get_logger().warn(f'LK _on_model_states: {exc}')

    def fire_cb(self, msg):

        if msg.data != self.fire:
            self.get_logger().info(
                f'LK fire_cb received laser {"ON" if msg.data else "OFF"}')
        if not msg.data:
            self.fire_anchor.clear()
        self.fire = msg.data
        marker = Marker()
        marker.header.frame_id = self.tip_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.type = Marker.ARROW
        marker.ns = 'laser'
        marker.id = 1
        marker.action = Marker.ADD if msg.data else Marker.DELETE
        marker.scale.x = 0.4
        marker.scale.y = 0.01
        marker.scale.z = 0.01
        marker.color.r = 1.0
        marker.color.g = 0.3
        marker.color.a = 1.0
        marker.pose.orientation.w = 1.0
        self.marker_pub.publish(marker)

    def _refresh_last_known(self):
        '每 update 拍（无论开火与否）读各存活害虫最新 TF，缓存最近视觉位。'
        for pid in list(self.alive):
            target = f'{self.child_prefix}{pid}'
            try:

                tr = self.tf_buffer.lookup_transform(
                    'base_link', target, rclpy.time.Time(),
                    Duration(seconds=0.0))
            except tf2_ros.TransformException as e:

                self._lk_diag[pid] = 'EX:' + str(e)
                continue
            t = tr.transform.translation
            was = pid in self.last_known
            self.last_known[pid] = (t.x, t.y, t.z)
            self._lk_diag[pid] = 'ok'
            if not was:
                self.get_logger().info(
                    f'LK LATCHED pest{pid} at ({t.x:.3f},{t.y:.3f},{t.z:.3f}) '
                    f'fire={self.fire}')

    def update(self):
        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds * 1e-9
        self.last_time = now
        self._refresh_last_known()

        self._ticks += 1
        if self._ticks % 20 == 1 or (self.fire and self._ticks % 5 == 1):
            self.get_logger().info(
                f'LK hb t={now.nanoseconds*1e-9:.1f} fire={self.fire} '
                f'alive={sorted(self.alive)} '
                f'lk={sorted(self.last_known)} '
                f'diag={ {k: self._lk_diag.get(k) for k in sorted(self.alive)} }')
        if not self.fire:
            if self.decay > 0.0:
                for k in list(self.damage.keys()):
                    self.damage[k] = max(0.0, self.damage[k] - self.decay * dt)
            self._update_beam()
            return
        try:
            tip_to_base = self.tf_buffer.lookup_transform(
                'base_link', self.tip_frame, rclpy.time.Time(),
                Duration(seconds=0.2))
        except tf2_ros.TransformException:
            self._update_beam()
            return
        tx0 = tip_to_base.transform.translation.x
        ty0 = tip_to_base.transform.translation.y
        tz0 = tip_to_base.transform.translation.z
        q = tip_to_base.transform.rotation

        b_x = 2.0 * (q.x * q.z + q.w * q.y)
        b_y = 2.0 * (q.y * q.z - q.w * q.x)
        b_z = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        for pid in list(self.alive):
            target_frame = f'{self.child_prefix}{pid}'

            p = self._eval_point(pid)
            if p is None:
                continue
            dx = p[0] - tx0
            dy = p[1] - ty0
            dz = p[2] - tz0
            along = dx * b_x + dy * b_y + dz * b_z
            lat2 = (dx*dx + dy*dy + dz*dz) - along*along
            lat = math.sqrt(lat2) if lat2 > 0.0 else 0.0
            self.get_logger().info(
                f'eval {target_frame}: axial={along:.3f} lat={lat:.3f} '
                f'(reach={self.beam_reach:.2f} r={self.beam_radius:.3f})')

            if along <= 0.0 or lat > self.beam_radius or along > self.beam_reach:
                continue
            self.damage[target_frame] += self.power * dt
            thr = self._threshold_for(pid)
            self.get_logger().info(
                f'hit {target_frame}: damage={self.damage[target_frame]:.2f}'
                f'/{thr:.2f}')
            if self.damage[target_frame] >= thr:
                self._request_kill(pid, target_frame)
        self._update_beam()

    def _publish_beam(self, from_pt, to_pt, vis):
        """发布光束 from/to（world 系）与 visible，供 laser_beam_plugin 绘制。"""
        stamp = self.get_clock().now().to_msg()
        f = PointStamped()
        f.header.frame_id = 'world'
        f.header.stamp = stamp
        if from_pt:
            f.point.x, f.point.y, f.point.z = from_pt
        t = PointStamped()
        t.header.frame_id = 'world'
        t.header.stamp = stamp
        if to_pt:
            t.point.x, t.point.y, t.point.z = to_pt
        self.beam_from_pub.publish(f)
        self.beam_to_pub.publish(t)
        self.beam_visible_pub.publish(Bool(data=vis))

    def _update_beam(self):
        '依据"指定位姿"判据发布光束可见性：'
        beam_vis = False
        beam_from = None
        beam_to = None
        if self.fire:
            try:
                w_to_tip = self.tf_buffer.lookup_transform(
                    'world', self.tip_frame, rclpy.time.Time(),
                    Duration(seconds=0.2))
            except tf2_ros.TransformException:
                w_to_tip = None
            if w_to_tip is not None:
                wt = w_to_tip.transform
                tip_w = (wt.translation.x, wt.translation.y, wt.translation.z)
                q = wt.rotation

                ax = 2.0 * (q.x * q.z + q.w * q.y)
                ay = 2.0 * (q.y * q.z - q.w * q.x)
                az = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
                best_pid = None
                best_d = None
                best_pos = None
                for pid in list(self.alive):
                    try:
                        w_to_p = self.tf_buffer.lookup_transform(
                            'world', f'{self.child_prefix}{pid}',
                            rclpy.time.Time(), Duration(seconds=0.2))
                    except tf2_ros.TransformException:
                        continue
                    pp = w_to_p.transform.translation
                    d = math.sqrt((pp.x - tip_w[0]) ** 2 +
                                  (pp.y - tip_w[1]) ** 2 +
                                  (pp.z - tip_w[2]) ** 2)
                    if best_d is None or d < best_d:
                        best_d = d
                        best_pid = pid
                        best_pos = (pp.x, pp.y, pp.z)
                if (best_pid is not None and
                        abs(best_d - self.beam_standoff) <= self.beam_standoff_tol):
                    dx = best_pos[0] - tip_w[0]
                    dy = best_pos[1] - tip_w[1]
                    dz = best_pos[2] - tip_w[2]
                    dl = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if dl > 1e-6:
                        cosang = (dx * ax + dy * ay + dz * az) / dl
                        cosang = max(-1.0, min(1.0, cosang))
                        ang = math.degrees(math.acos(cosang))
                        if ang <= self.beam_align_tol_deg:
                            beam_vis = True
                            beam_from = tip_w
                            beam_to = best_pos
        self._publish_beam(beam_from, beam_to, beam_vis)

    def _request_kill(self, pid, name):

        if pid not in self.alive:
            return
        self.alive.discard(pid)
        self.damage[name] = 0.0
        self.last_known.pop(pid, None)
        self.truth_world.pop(pid, None)
        self.fire_anchor.pop(pid, None)
        self.length_est.pop(pid, None)

        self.killed_pub.publish(Int32(data=pid))
        if not self.delete_client.service_is_ready():
            self.get_logger().warn('/delete_entity not ready; entity not removed')
        else:
            req = DeleteEntity.Request()
            req.name = name
            fut = self.delete_client.call_async(req)
            fut.add_done_callback(lambda f, n=name: self._on_delete(f, n))

        if not self.alive and not self.respawning:
            self.respawning = True

            self.respawn_timer = self.create_timer(2.0, self._respawn_once)

    def _on_delete(self, future, name):
        resp = future.result()
        if resp is None:
            self.get_logger().warn(f'delete {name}: no response')
        elif not resp.success:
            self.get_logger().warn(f'delete {name} failed: {resp.status_message}')
        else:
            self.get_logger().info(f'delete {name} success')

    def _respawn_once(self):

        if self.respawn_timer is not None:
            self.respawn_timer.cancel()
            self.respawn_timer = None
        if not self.respawning:
            return
        self.respawning = False
        if not self.spawn_client.service_is_ready():
            self.get_logger().warn('/spawn_entity not ready; cannot respawn')
            return
        self.get_logger().info('all pests dead — respawning')
        n = len(self.canonical_poses)
        import random
        rng = random.Random()
        if self.respawn_pool:
            k = min(n, len(self.respawn_pool))
            spawn_poses = rng.sample(self.respawn_pool, k)
            pids = sorted(self.canonical_poses.keys())[:k]
        else:
            spawn_poses = [(x, y, z, 0.0, 0.0, 0.0)
                           for (x, y, z) in self.canonical_poses.values()]
            pids = sorted(self.canonical_poses.keys())
        type_keys = list(self.pest_templates.keys()) or ['orig']

        self.spawn_queue = []
        for pid, (x, y, z, roll, pitch, yaw) in zip(pids, spawn_poses):

            tkey = rng.choice(type_keys)
            tpl, mesh_len = self.pest_templates.get(tkey, ('', 1.0))
            L = rng.uniform(0.05, 0.12)
            s = L / mesh_len
            xml = (tpl.replace('{{SCALE}}', f'{s:.6f}')
                      .replace('{{COLX}}', f'{0.4*L:.4f}')
                      .replace('{{COLY}}', f'{1.1*L:.4f}')
                      .replace('{{COLZ}}', f'{0.25*L:.4f}'))
            q = quaternion_from_euler(roll, pitch, yaw)
            self.spawn_queue.append((pid, x, y, z, q, xml, tkey, L))
        self._spawn_next()

    def _spawn_next(self):
        if not self.spawn_queue:
            return
        pid, x, y, z, q, xml, tkey, L = self.spawn_queue.pop(0)
        req = SpawnEntity.Request()
        req.name = f'{self.child_prefix}{pid}'
        req.xml = xml
        req.robot_namespace = ''
        req.initial_pose.position.x = float(x)
        req.initial_pose.position.y = float(y)
        req.initial_pose.position.z = float(z)
        req.initial_pose.orientation.x = float(q[0])
        req.initial_pose.orientation.y = float(q[1])
        req.initial_pose.orientation.z = float(q[2])
        req.initial_pose.orientation.w = float(q[3])
        req.reference_frame = 'world'
        self.get_logger().info(
            f'respawn pest{pid}: type={tkey} L={L:.3f}m')
        fut = self.spawn_client.call_async(req)
        fut.add_done_callback(lambda f, p=pid: self._on_spawn(f, p))

    def _on_spawn(self, future, pid):
        resp = future.result()
        if resp is None or not resp.success:
            msg = '' if resp is None else resp.status_message
            self.get_logger().warn(f'spawn pest{pid} failed: {msg}')
        else:
            self.get_logger().info(f'respawned pest{pid}')
            self.alive.add(pid)
            self.truth_world.pop(pid, None)
            self.length_est.pop(pid, None)
            self.respawned_pub.publish(Int32(data=pid))
        self._spawn_next()

def main(args=None):
    rclpy.init(args=args)
    node = LaserKillNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
