#!/usr/bin/env python3
'毛毛虫运动节点 —— 只驱动 Gazebo 模型移动，追踪定位完全交给视觉。'
import os
import math
import random
import time

import numpy as np
import rclpy
from .ros_lifecycle import run_node
from rclpy.node import Node

from geometry_msgs.msg import Point, Quaternion
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import GetModelList, GetEntityState, SetEntityState
from std_msgs.msg import Int32

CATERPILLAR_PIDS = [
    1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 23,
    25, 26, 28, 29, 31, 32, 34, 35, 37, 38, 40, 41, 43, 44, 46, 47,
    49, 50, 52, 53, 55, 56, 58, 59, 61, 62, 64, 65, 67, 68, 70, 71,
    73, 74, 76, 77, 79, 80, 82, 83,
]
GOLDEN_ANGLE = 2.399963

def rpy_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return Quaternion(
        x=sr * cp * cy - cr * sp * sy,
        y=cr * sp * cy + sr * cp * sy,
        z=cr * cp * sy - sr * sp * cy,
        w=cr * cp * cy + sr * sp * sy)

class CaterpillarMove(Node):
    def __init__(self):
        super().__init__('caterpillar_move')
        self.declare_parameter('child_prefix', 'pest')

        self.declare_parameter('move_pids', [])
        self.declare_parameter('path_radius', 0.05)
        self.declare_parameter('speed', 0.006)
        self.declare_parameter('gait_freq', 0.6)
        self.declare_parameter('arch_amp', 0.006)
        self.declare_parameter('pitch_amp', 0.15)
        self.declare_parameter('update_hz', 8.0)
        self.declare_parameter('send_window', 2)

        self.declare_parameter(
            'config_file',
            os.environ.get('GREENHOUSE_CONFIG',''))
        self.declare_parameter('leaf_patch_m', 0.03)
        self.declare_parameter('leaf_turn_rate', 1.5)
        self.declare_parameter('turn_dwell_s', 0.0)

        self.declare_parameter('stationary', True)

        self.declare_parameter('motion_mode', '')
        self.declare_parameter('motion_amp', 0.10)
        self.declare_parameter('motion_omega', 0.40)

        self.prefix = self.get_parameter('child_prefix').value
        self.move_pids = list(self.get_parameter('move_pids').value)
        self.path_radius = float(self.get_parameter('path_radius').value)
        self.speed = float(self.get_parameter('speed').value)
        self.gait_freq = float(self.get_parameter('gait_freq').value)
        self.arch_amp = float(self.get_parameter('arch_amp').value)
        self.pitch_amp = float(self.get_parameter('pitch_amp').value)
        self.update_hz = float(self.get_parameter('update_hz').value)
        self.send_window = max(1, int(self.get_parameter('send_window').value))
        self.config_file = self.get_parameter('config_file').value
        self.leaf_patch_m = float(self.get_parameter('leaf_patch_m').value)
        self.leaf_turn_rate = float(self.get_parameter('leaf_turn_rate').value)
        self.turn_dwell_s = float(self.get_parameter('turn_dwell_s').value)
        self.motion_mode = str(self.get_parameter('motion_mode').value).strip()
        if self.motion_mode not in ('', 'static', 'const', 'sin'):
            self.get_logger().warn(
                f"motion_mode '{self.motion_mode}' unknown; fallback to legacy")
            self.motion_mode = ''
        self.motion_amp = float(self.get_parameter('motion_amp').value)
        self.motion_omega = float(self.get_parameter('motion_omega').value)
        self.leaf_z_floor = 0.003

        self.pests = {}
        self.pest_orient = {}

        sv = self.get_parameter('stationary').value
        self.stationary = (sv if isinstance(sv, bool)
                           else str(sv).strip().lower() == 'true')
        self.dead = set()
        from .delete_barrier import DeleteBarrier
        self.delete_barrier = DeleteBarrier()
        self._pending = 0
        self._inflight = 0
        self._target = {}
        self._tick_count = 0
        self._set_ok = 0
        self._set_fail = 0
        self._warned_not_ready = False
        self._last_t = 0.0
        self._rr = 0
        self._last_set_log_tick = -1
        self.leaf = {}
        self._plants = []
        self._last_walk_t = None
        self._walk_dt = 1.0 / self.update_hz
        self._mot_every = max(1, int(round(self.update_hz)))

        self.model_cli = self.create_client(GetModelList, '/get_model_list')
        self.state_cli = self.create_client(GetEntityState, '/get_entity_state')
        self.set_cli = self.create_client(SetEntityState, '/set_entity_state')

        self.create_subscription(Int32, '/pest_killed', self._on_killed, 10)
        self.motion_stopped_pub = self.create_publisher(Int32, '/pest_motion_stopped', 10)
        self.create_subscription(Int32, '/pest_delete_pending', self._on_delete_pending, 10)
        self.create_subscription(Int32, '/pest_respawned', self._on_respawned, 10)

        self.bootstrap_timer = self.create_timer(1.0, self._try_bootstrap)

    def _try_bootstrap(self):
        self.get_logger().info('bootstrap: checking services '
                               f'(model={self.model_cli.service_is_ready()}, '
                               f'state={self.state_cli.service_is_ready()}, '
                               f'set={self.set_cli.service_is_ready()})')
        if not self.model_cli.wait_for_service(timeout_sec=0.5):
            self.get_logger().warn('bootstrap: /get_model_list NOT ready')
            return
        if not self.state_cli.wait_for_service(timeout_sec=0.5):
            self.get_logger().warn('bootstrap: /get_entity_state NOT ready')
            return
        if not self.set_cli.wait_for_service(timeout_sec=0.5):
            self.get_logger().warn('bootstrap: /set_entity_state NOT ready')
            return
        self.get_logger().info('bootstrap: all services ready; GetModelList...')
        self.bootstrap_timer.cancel()
        fut = self.model_cli.call_async(GetModelList.Request())
        fut.add_done_callback(self._on_model_list)

    def _on_model_list(self, future):
        resp = future.result()
        if resp is None:
            self.get_logger().error('GetModelList returned None; retrying')
            self.bootstrap_timer = self.create_timer(2.0, self._try_bootstrap)
            return
        names = sorted(n for n in resp.model_names
                       if n.startswith(self.prefix))
        if not names:
            self.get_logger().warn(
                f'no "{self.prefix}*" entities in Gazebo; retrying in 2s')
            self.bootstrap_timer = self.create_timer(2.0, self._try_bootstrap)
            return
        self._queue = names
        self._pending = len(names)
        self.get_logger().info(f'bootstrap: {self._pending} pest entities; '
                               'GetEntityState (serial)...')
        self._fetch_next_state()

    def _fetch_next_state(self):
        """一次只发一个 GetEntityState，回一个再发下一个 —— 避免大量并发
        async future 卡死单线程 executor（实测并发一多就只回 4 个卡死）。"""
        if not self._queue:
            self._start()
            return
        name = self._queue.pop(0)
        req = GetEntityState.Request()
        req.name = name
        req.reference_frame = 'world'
        f = self.state_cli.call_async(req)
        f.add_done_callback(lambda fut, n=name: self._on_state(fut, n))

    def _on_state(self, future, name):
        resp = future.result()
        if resp is None or not resp.success:
            self.get_logger().warn(f'GetEntityState failed for {name}')
        else:
            try:
                pid = int(name[len(self.prefix):])
                p = resp.state.pose.position
                q = resp.state.pose.orientation
                self.pests[pid] = (p.x, p.y, p.z)
                self.pest_orient[pid] = (q.x, q.y, q.z, q.w)
            except ValueError:
                self.get_logger().warn(f'skipping non-indexed name: {name}')
        self._pending -= 1
        if self._pending % 20 == 0:
            self.get_logger().info(f'bootstrap: pending {self._pending}')
        self._fetch_next_state()

    def _start(self):
        targets = self.move_pids or sorted(self.pests.keys())
        self.move_pids = [p for p in targets if p in self.pests]
        if not self.move_pids:
            self.get_logger().warn('no move targets; idle')
            return
        if self.motion_mode == 'static':
            self.get_logger().info(
                f'analytic static {len(self.move_pids)} caterpillars (v=0, '
                f'frozen at spawn leaf poses) @ {self.update_hz}Hz')
        elif self.motion_mode == 'const':
            self.get_logger().info(
                f'analytic const {len(self.move_pids)} caterpillars: '
                f'v={self.speed}m/s one-way ±leaf_patch={self.leaf_patch_m}m '
                f'(far-end teleport reset, MOT-logged) @ {self.update_hz}Hz')
            self._setup_leaf_states()
        elif self.motion_mode == 'sin':
            self.get_logger().info(
                f'analytic sin {len(self.move_pids)} caterpillars: '
                f'A={self.motion_amp}m w={self.motion_omega}rad/s '
                f'(peak {self.motion_amp * self.motion_omega:.3f}m/s) '
                f'@ {self.update_hz}Hz')
            self._setup_leaf_states()
        elif self.stationary:
            self.get_logger().info(
                f'stationary leaf-hold {len(self.move_pids)} caterpillars '
                f'@ {self.update_hz}Hz (spawn leaf poses; no wriggle)')
        else:
            self.get_logger().info(
                f'wriggling {len(self.move_pids)} caterpillars: '
                f'r={self.path_radius}m v={self.speed}m/s '
                f'gait={self.gait_freq}Hz arch={self.arch_amp}m '
                f'pitch={self.pitch_amp}rad @ {self.update_hz}Hz')
            self._setup_leaf_states()

        self.create_timer(1.0 / self.update_hz, self._tick)

    def _on_killed(self, msg):
        pid = int(msg.data)
        self.dead.add(pid)
        self._target.pop(pid, None)

    def _on_respawned(self, msg):
        self.delete_barrier.respawn(int(msg.data))
        self.dead.discard(int(msg.data))

    def _on_delete_pending(self, msg):
        pid = int(msg.data)
        self._target.pop(pid, None)
        if self.delete_barrier.stop(pid):
            self.motion_stopped_pub.publish(Int32(data=pid))

    def _tick(self):

        t = time.monotonic()
        self._last_t = t
        self._tick_count += 1

        if self._last_walk_t is None:
            self._last_walk_t = t
            self._walk_dt = 1.0 / self.update_hz
        else:
            self._walk_dt = max(0.0, min(t - self._last_walk_t, 1.0))
        self._last_walk_t = t
        if self._tick_count % 16 == 0:
            self.get_logger().info(
                f'tick#{self._tick_count}: t={t:.1f} inflight={self._inflight} '
                f'set_ready={self.set_cli.service_is_ready()} '
                f'ok={self._set_ok} fail={self._set_fail}')

        for pid in self.move_pids:
            if pid in self.dead:
                continue
            self._target[pid] = self._gait_pose(pid, t)

        if (self.motion_mode in ('const', 'sin')
                and self._tick_count % self._mot_every == 0):
            for pid in self.move_pids:
                if pid in self.dead:
                    continue
                leaf = self.leaf.get(pid)
                if leaf is None or not leaf.get('ok'):
                    continue
                self._mot_log(pid, 'TRK', leaf['a'], leaf)
        self._kick()

    def _quat_to_rot(self, q):
        """Quaternion (x,y,z,w) -> 3x3 旋转矩阵（标量在 w，列=体轴 world 分量）。"""
        x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        n = math.hypot(w, x, y, z)
        if n < 1e-12:
            return np.eye(3)
        x, y, z, w = x / n, y / n, z / n, w / n
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])

    def _setup_leaf_states(self):
        '每只虫：以 canonical 出生位姿定义叶面走道 —— P0=叶片表面点，'
        patch = self.leaf_patch_m
        n_leaf = 0
        for pid in self.move_pids:
            P0 = np.array(self.pests[pid], dtype=float)
            q = self.pest_orient.get(pid)
            if q is None:
                self.leaf[pid] = {'ok': False}
                continue
            R0 = self._quat_to_rot(q)
            n = R0[:, 2]
            if float(n[2]) < -0.2:
                self.leaf[pid] = {'ok': False}
                continue
            ex = R0[:, 0]
            ex = ex - np.dot(ex, n) * n
            ex = ex / np.linalg.norm(ex)
            ey = np.cross(n, ex)
            rng = random.Random(pid)
            self.leaf[pid] = {
                'ok': True, 'P0': P0, 'n': n, 'ex': ex, 'ey': ey,

                'a': rng.uniform(-patch, patch), 'b': 0.0,
                'dir': 1.0 if rng.random() < 0.5 else -1.0,
                'dwell_until': -1.0,
                'dwell_dir': 1.0,
                'patch': patch, 'rng': rng,

                'a_lo': -patch, 'a_hi': patch,
                'phi': rng.uniform(0.0, 2.0 * math.pi),
            }
            n_leaf += 1
        self.get_logger().info(
            f'leaf-attach: {n_leaf}/{len(self.move_pids)} on-leaf plane '
            f'(patch<={patch * 1000:.0f}mm, canonical-normal anchored)')

    @staticmethod
    def _wrap_angle(a):
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def _rot_to_quat(R):
        """3x3 旋转矩阵 -> Quaternion（Shepperd 法，标量在 w）。"""
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            return Quaternion(x=(R[2, 1] - R[1, 2]) / s,
                              y=(R[0, 2] - R[2, 0]) / s,
                              z=(R[1, 0] - R[0, 1]) / s,
                              w=0.25 * s)
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            return Quaternion(x=0.25 * s,
                              y=(R[0, 1] + R[1, 0]) / s,
                              z=(R[0, 2] + R[2, 0]) / s,
                              w=(R[2, 1] - R[1, 2]) / s)
        if R[1, 1] > R[2, 2]:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            return Quaternion(x=(R[0, 1] + R[1, 0]) / s,
                              y=0.25 * s,
                              z=(R[1, 2] + R[2, 1]) / s,
                              w=(R[0, 2] - R[2, 0]) / s)
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        return Quaternion(x=(R[0, 2] + R[2, 0]) / s,
                          y=(R[1, 2] + R[2, 1]) / s,
                          z=0.25 * s,
                          w=(R[1, 0] - R[0, 1]) / s)

    def _gait_pose(self, pid, t):
        '目标位姿：motion_mode 受控解析（static/const/sin）优先；否则沿用'
        if self.motion_mode == 'static':
            return self._static_pose(pid)
        leaf = self.leaf.get(pid)
        ok = leaf is not None and leaf.get('ok')
        if self.motion_mode in ('const', 'sin'):
            if not ok:
                return self._gait_pose_circle(pid, t)
            if self.motion_mode == 'const':
                return self._gait_pose_const(pid, t, leaf)
            return self._gait_pose_sin(pid, t, leaf)
        if self.stationary:
            return self._static_pose(pid)
        if not ok:
            return self._gait_pose_circle(pid, t)
        return self._gait_pose_leaf(pid, t, leaf)

    def _static_pose(self, pid):
        """静止贴叶（#6）：固定在世界出生位姿（位置+姿态），每拍回写同一
        位姿 —— 全部毛虫静止附着在叶片上、不悬空、不蠕动。"""
        x, y, z = self.pests[pid]
        q = self.pest_orient.get(pid)
        st = EntityState()
        st.name = f'{self.prefix}{pid}'
        st.reference_frame = 'world'
        st.pose.position = Point(x=float(x), y=float(y), z=float(z))
        if q is None:
            st.pose.orientation = rpy_to_quat(0.0, 0.0, 0.0)
        else:
            st.pose.orientation = Quaternion(
                x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3]))
        return st

    def _gait_pose_leaf(self, pid, t, leaf):
        '走道爬行（贴叶不悬空，#8 + 场景重建）：位置始终在 canonical 叶面'
        dt = getattr(self, '_walk_dt', 1.0 / self.update_hz)
        patch = leaf['patch']
        a = leaf['a']
        d = leaf['dir']
        if leaf['dwell_until'] < 0.0:

            step = self.speed * dt
            a += d * step
            if a > patch:
                a = patch
                if self.turn_dwell_s > 0.0:
                    leaf['dwell_until'] = t + self.turn_dwell_s
                    leaf['dwell_dir'] = -1.0
                else:
                    d = -1.0
            elif a < -patch:
                a = -patch
                if self.turn_dwell_s > 0.0:
                    leaf['dwell_until'] = t + self.turn_dwell_s
                    leaf['dwell_dir'] = 1.0
                else:
                    d = 1.0
        else:

            if t >= leaf['dwell_until']:
                d = leaf['dwell_dir']
                leaf['dwell_until'] = -1.0
        n = leaf['n']
        pos = leaf['P0'] + a * leaf['ex'] + leaf['b'] * leaf['ey']

        if pos[2] < self.leaf_z_floor:
            a = -a
            d = -d
            pos = leaf['P0'] + a * leaf['ex'] + leaf['b'] * leaf['ey']
        leaf['a'], leaf['dir'] = a, d

        tangent = d * leaf['ex']
        tangent = tangent - np.dot(tangent, n) * n
        tn = np.linalg.norm(tangent)
        tangent = tangent / tn if tn > 1e-6 else leaf['ex']
        z_axis = n
        y_axis = np.cross(z_axis, tangent)
        y_axis = y_axis / np.linalg.norm(y_axis)
        arch = self.pitch_amp * math.sin(2.0 * math.pi * self.gait_freq * t
                                         + math.pi / 2.0)
        c, s = math.cos(arch), math.sin(arch)
        Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        R = np.column_stack([tangent, y_axis, z_axis]) @ Ry
        st = EntityState()
        st.name = f'{self.prefix}{pid}'
        st.reference_frame = 'world'
        st.pose.position = Point(x=float(pos[0]), y=float(pos[1]),
                                 z=float(pos[2]))
        st.pose.orientation = self._rot_to_quat(R)
        return st

    def _build_ctrl_state(self, pid, leaf, a, d, t):
        '由解析 a(t) 与行进方向 d 构建 EntityState：pos=P0+ex·a+b·ey 贴叶面，'
        pos = leaf['P0'] + a * leaf['ex'] + leaf['b'] * leaf['ey']
        n = leaf['n']
        tangent = d * leaf['ex']
        tangent = tangent - np.dot(tangent, n) * n
        tn = np.linalg.norm(tangent)
        tangent = tangent / tn if tn > 1e-6 else leaf['ex']
        z_axis = n
        y_axis = np.cross(z_axis, tangent)
        y_axis = y_axis / np.linalg.norm(y_axis)
        arch = self.pitch_amp * math.sin(2.0 * math.pi * self.gait_freq * t
                                         + math.pi / 2.0)
        c, s = math.cos(arch), math.sin(arch)
        Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        R = np.column_stack([tangent, y_axis, z_axis]) @ Ry
        st = EntityState()
        st.name = f'{self.prefix}{pid}'
        st.reference_frame = 'world'
        st.pose.position = Point(x=float(pos[0]), y=float(pos[1]),
                                 z=float(pos[2]))
        st.pose.orientation = self._rot_to_quat(R)
        return st

    def _gait_pose_const(self, pid, t, leaf):
        '受控匀速（const）：a(t) 沿 +ex 单向常速 v，到远端 a_hi 重定位回'
        dt = getattr(self, '_walk_dt', 1.0 / self.update_hz)
        a = leaf['a'] + self.speed * dt
        d = 1.0
        if a >= leaf['a_hi']:
            self._mot_log(pid, 'RESET', leaf['a'], leaf)
            a = leaf['a_lo']
        leaf['a'] = a
        leaf['dir'] = d
        return self._build_ctrl_state(pid, leaf, a, d, t)

    def _gait_pose_sin(self, pid, t, leaf):
        """受控三角（sin）：a(t)=A·sin(ωt+φ_pid)，行进方向=da/dt 符号
        （过零即掉头，位置连续）。CV-Kalman 对加速度失配由此暴露（Step-2）。"""
        A = self.motion_amp
        w = self.motion_omega
        phi = leaf['phi']
        a = A * math.sin(w * t + phi)
        vinst = A * w * math.cos(w * t + phi)
        d = 1.0 if vinst >= 0.0 else -1.0
        leaf['a'] = a
        leaf['dir'] = d
        return self._build_ctrl_state(pid, leaf, a, d, t)

    def _mot_log(self, pid, kind, a, leaf=None):
        'MOT 轨道日志（受控模式 ~1Hz/只 + 重定位事件）：wall=单调墙钟、'
        try:
            sim = self.get_clock().now().nanoseconds * 1e-9
        except Exception:
            sim = -1.0
        if leaf is not None:
            pos = leaf['P0'] + a * leaf['ex'] + leaf['b'] * leaf['ey']
            x, y, z = pos[0], pos[1], pos[2]
        else:
            p = self.pests.get(pid)
            x, y, z = (p if p is not None else (0.0, 0.0, 0.0))
        self.get_logger().info(
            f'MOT pid={pid} mode={self.motion_mode} kind={kind} '
            f'wall={time.monotonic():.3f} sim={sim:.3f} '
            f'a={a:.5f} xyz=({x:.4f},{y:.4f},{z:.4f})')

    def _gait_pose_circle(self, pid, t):
        """回退步态：水平小圆净前进 + 垂直拱背（原实现，供离植株过远的虫用）。"""
        r = max(self.path_radius, 1e-6)
        w = self.speed / r
        th = GOLDEN_ANGLE * pid + w * t
        arch = self.arch_amp * math.sin(2 * math.pi * self.gait_freq * t)
        pitch = self.pitch_amp * math.sin(2 * math.pi * self.gait_freq * t
                                          + math.pi / 2)
        x0, y0, z0 = self.pests[pid]
        st = EntityState()
        st.name = f'{self.prefix}{pid}'
        st.reference_frame = 'world'
        st.pose.position = Point(
            x=x0 + r * math.cos(th),
            y=y0 + r * math.sin(th),
            z=z0 + arch)
        st.pose.orientation = rpy_to_quat(0.0, pitch, th + math.pi / 2)
        return st

    def _kick(self):
        '串行发送器：至多 send_window 个在途 SetEntityState。回一笔立即续发'
        spins = 0
        while (self._inflight < self.send_window
               and spins < len(self.move_pids)):
            spins += 1
            pid = self._next_pid()
            if pid is None:
                return
            st = self._target.get(pid)
            if st is None or pid in self.dead:
                continue
            self._send(pid, st)

    def _next_pid(self):
        n = len(self.move_pids)
        if n == 0:
            return None
        pid = self.move_pids[self._rr % n]
        self._rr += 1
        return pid

    def _send(self, pid, state):
        if pid in self.delete_barrier.pending:
            return
        if not self.set_cli.service_is_ready():
            if not self._warned_not_ready:
                self.get_logger().warn('set_entity_state NOT ready; skipping')
                self._warned_not_ready = True
            return
        if (pid == 20 and self._tick_count % 32 == 0
                and self._tick_count != self._last_set_log_tick):
            self._last_set_log_tick = self._tick_count
            p = state.pose.position
            q = state.pose.orientation
            self.get_logger().info(
                f'SET pest20 t={self._last_t:.1f} -> '
                f'({p.x:.4f}, {p.y:.4f}, {p.z:.4f}) '
                f'ori=({q.x:.3f}, {q.y:.3f}, {q.z:.3f}, {q.w:.3f})')
        if not self.delete_barrier.begin(pid):
            return
        self._inflight += 1
        req = SetEntityState.Request()
        req.state = state
        fut = self.set_cli.call_async(req)
        fut.add_done_callback(lambda f, p=pid: self._on_set_done(f, p))

    def _on_set_done(self, future, pid):
        confirmed = False
        self._inflight = max(0, self._inflight - 1)
        try:
            r = future.result()
            confirmed = r is not None
            if r is not None and r.success:
                self._set_ok += 1
            else:

                self._set_fail += 1
                if pid not in self.dead:
                    self.dead.add(pid)
        except Exception:
            self._set_fail += 1
        if self.delete_barrier.finish(pid, confirmed=confirmed):
            self.motion_stopped_pub.publish(Int32(data=pid))
        self._kick()

def main(args=None):
    run_node(CaterpillarMove, args)

if __name__ == '__main__':
    main()
