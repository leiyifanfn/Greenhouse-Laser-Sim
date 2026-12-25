from .diagnostic_events import diagnostic_from_environment

import math
import os
import json
import time
from .bootstrap_request import RequestDeadline
from rclpy.clock import Clock, ClockType

import rclpy
import yaml
from .association_policy import select_frame_targets, select_target, validate_policy
from .association_depth_audit import association_depth_record
from .tf_provenance import transform_record
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException

from tf2_ros import Buffer, TransformBroadcaster, TransformListener, TransformException
from tf2_geometry_msgs import do_transform_point

from geometry_msgs.msg import TransformStamped, PointStamped
from std_msgs.msg import Int32
from sensor_msgs.msg import CameraInfo
from vision_msgs.msg import Detection2DArray
from gazebo_msgs.srv import GetModelList, GetEntityState
from ur5e_gripper_control.msg import PestMeasure

class _CVKalmanAxis:
    '单轴 2-state [pos, vel] 离散常速 Kalman（Step-1a 多目标追踪内部）。'
    __slots__ = ('pos', 'vel', 'p00', 'p01', 'p11', 'r', 'q')

    def __init__(self, pos, r, q):
        self.pos = float(pos)
        self.vel = 0.0
        self.r = float(r)
        self.q = float(q)
        self.p00 = float(r * r)
        self.p01 = 0.0
        self.p11 = 1e-3

    def reset(self, pos):
        'E（canonical 锚定重捕获）用：把轴状态**重置**到观测点、速度归零、'
        self.pos = float(pos)
        self.vel = 0.0
        self.p00 = float(self.r * self.r)
        self.p01 = 0.0
        self.p11 = 1e-3

    def extrap_pos(self, dt):
        return self.pos + self.vel * dt

    def step(self, z, dt):
        if dt < 0.0:
            dt = 0.0
        q = self.q

        npos = self.pos + self.vel * dt
        p00 = (self.p00 + 2.0 * dt * self.p01 + dt * dt * self.p11
               + q * dt ** 3 / 3.0)
        p01 = self.p01 + dt * self.p11 + q * dt * dt / 2.0
        p11 = self.p11 + q * dt

        s = p00 + self.r * self.r
        k0 = p00 / s
        k1 = p01 / s
        y = float(z) - npos
        self.pos = npos + k0 * y
        self.vel = self.vel + k1 * y
        self.p00 = p00 * (1.0 - k0)
        self.p01 = p01 * (1.0 - k0)
        self.p11 = p11 - k1 * p01

class _PestTrack:
    'Step-1a 追踪单元：一个被连续观测的目标（临时编号 tid）。'
    __slots__ = ('tid', 'gid', 'ax', 'ay', 'az', 'obs_t', 'n_obs',
                 'born_t', 'll')

    def __init__(self, tid, gid, x, y, z, r, q, t0):
        self.tid = tid
        self.gid = gid
        self.ax = _CVKalmanAxis(x, r, q)
        self.ay = _CVKalmanAxis(y, r, q)
        self.az = _CVKalmanAxis(z, r, q)
        self.obs_t = t0
        self.born_t = t0
        self.n_obs = 1
        self.ll = 0.0

    def state_pos(self):
        return (self.ax.pos, self.ay.pos, self.az.pos)

    def state_vel(self):
        return (self.ax.vel, self.ay.vel, self.az.vel)

    def extrap(self, t):
        dt = max(0.0, t - self.obs_t)
        return (self.ax.extrap_pos(dt), self.ay.extrap_pos(dt),
                self.az.extrap_pos(dt))

    def step(self, x, y, z, t):
        dt = max(0.0, t - self.obs_t)
        self.ax.step(x, dt)
        self.ay.step(y, dt)
        self.az.step(z, dt)
        self.obs_t = t
        self.n_obs += 1

    def reset(self, x, y, z, t):
        """E 用：三轴同时重置到观测点（见 _CVKalmanAxis.reset），观测时刻归本帧。
        gid/born_t 不动 —— 身份与 TTL 语义不变，只重开状态估计。"""
        self.ax.reset(x)
        self.ay.reset(y)
        self.az.reset(z)
        self.obs_t = t
        self.n_obs += 1

class DetTF(Node):
    def __init__(self):
        super().__init__('det_tf')
        self._d1 = diagnostic_from_environment('det_tf')
        self.declare_parameter('tf_provenance_enabled', False)
        self.tf_provenance_enabled = bool(
            self.get_parameter('tf_provenance_enabled').value)
        self.declare_parameter('source_observation_enabled', False)
        self.source_observation_enabled = bool(
            self.get_parameter('source_observation_enabled').value)
        self.declare_parameter('require_exact_source_tf', False)
        self.require_exact_source_tf = self.get_parameter('require_exact_source_tf').value

        self.declare_parameter('cls_name', 'caterpillar')
        self.declare_parameter('child_prefix', 'pest')
        self.declare_parameter('canonical_frame', 'world')

        self.declare_parameter('camera_frame', 'zed_camera_center_optical_frame')
        self.declare_parameter('cam_info_topic', '/zed/zed_node/rgb/camera_info')
        self.declare_parameter('match_threshold', 0.15)
        self.declare_parameter('association_policy', 'legacy')

        self.declare_parameter('meas_bias_x', 0.0)
        self.declare_parameter('meas_bias_y', 0.0)

        self.declare_parameter('config_file', '')
        self.declare_parameter('track_enable', False)

        self.declare_parameter('track_assoc_gate', 0.15)

        self.declare_parameter('track_innov_gate', 0.03)

        self.declare_parameter('track_bind_gate', 0.06)
        self.declare_parameter('track_coast_s', 2.5)

        self.declare_parameter('track_coast_max_dt', 0.0)
        self.declare_parameter('track_r', 0.04)
        self.declare_parameter('track_q', 0.005)
        self.declare_parameter('track_unbound_ttl', 5.0)

        self.declare_parameter('track_bound_ttl', 8.0)

        self.declare_parameter('track_anchor_gate', 0.0)

        self.declare_parameter('track_anchor_span', 0.0)

        self.declare_parameter('track_anchor_margin', 0.010)

        self.declare_parameter('track_lane_gate', 0.0)

        self.cls_name = self.get_parameter('cls_name').value
        self.child_prefix = self.get_parameter('child_prefix').value
        self.canonical_frame = self.get_parameter('canonical_frame').value
        self.camera_frame = self.get_parameter('camera_frame').value
        self.match_threshold = float(self.get_parameter('match_threshold').value)
        self.association_policy = validate_policy(
            self.get_parameter('association_policy').value)
        if self.association_policy == 'frame_nearest_cost' and (
                not math.isfinite(self.match_threshold) or self.match_threshold <= 0):
            raise ValueError('frame association threshold must be positive and finite')
        self.association_depth_diagnostics = (
            os.environ.get('VISUAL_SERVOING_ASSOCIATION_DEPTH_DIAGNOSTICS') == '1')
        self.cam_info_topic = self.get_parameter('cam_info_topic').value
        self.meas_bias_x = float(self.get_parameter('meas_bias_x').value)
        self.meas_bias_y = float(self.get_parameter('meas_bias_y').value)

        self.declare_parameter('dedicated_tf_receiver', False)
        self.tf_buffer = Buffer()
        self.tf_receiver = None
        if self.get_parameter('dedicated_tf_receiver').value:
            from .tf_receiver import DedicatedTfReceiver
            self.tf_receiver = DedicatedTfReceiver(self.tf_buffer, self)
            self.tf_listener = None
        else:
            self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.fx = None
        self.fy = None
        self.create_subscription(CameraInfo, self.cam_info_topic,
                                 self._on_caminfo, 10)
        self.measure_pub = self.create_publisher(PestMeasure, '/pest_measure', 10)

        self.seen_pub = self.create_publisher(Int32, '/pest_seen', 10)
        source_topic = ('/pest_exact_observation_source' if self.require_exact_source_tf
                        else '/pest_real_observation_source')
        self.source_observation_pub = (
            self.create_publisher(TransformStamped, source_topic, 10)
            if self.source_observation_enabled else None)
        if self.source_observation_enabled:
            self.get_logger().info('SOURCE_OBSERVATION_ENABLED')

        self.canonical_map = {}
        self.original_map = {}
        self._pending_states = 0

        self.create_subscription(Int32, '/pest_killed', self._on_killed, 10)
        self.create_subscription(Int32, '/pest_respawned', self._on_respawned, 10)

        self.model_list_cli = self.create_client(GetModelList, '/get_model_list')
        self.entity_state_cli = self.create_client(GetEntityState, '/get_entity_state')

        self.det_sub = None
        self._bootstrap_deadline = RequestDeadline()
        self._bootstrap_future = None
        self._bootstrap_request_spec = None
        self.bootstrap_timer = self.create_timer(1.0, self._try_bootstrap)
        self.bootstrap_watchdog = self.create_timer(
            0.25, self._bootstrap_tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

        self._trk_load_config()
        if self.trk_en and self.association_policy != 'legacy':
            raise ValueError('non-legacy association requires track_enable=false')
        self.get_logger().info(f'association_policy={self.association_policy}')
        self.coast_timer = self.create_timer(0.25, self._trk_tick)

    def _on_caminfo(self, msg: CameraInfo):
        K = msg.k
        if K[0] > 0:
            self.fx = K[0]
        if K[4] > 0:
            self.fy = K[4]

    def _bootstrap_call(self, client, request, callback, retry=False):
        token = self._bootstrap_deadline.begin(time.monotonic(), retry=retry)
        self._bootstrap_request_spec = (client, request, callback)
        self._bootstrap_future = None
        try:
            future = client.call_async(request)
        except Exception as ex:
            self.get_logger().warn(f'bootstrap request send failed: {ex}; awaiting bounded retry')
            return
        self._bootstrap_future = future

        def completed(result):
            if not self._bootstrap_deadline.finish(token):
                return
            self._bootstrap_future = None
            callback(result)

        future.add_done_callback(completed)

    def _bootstrap_tick(self):
        action = self._bootstrap_deadline.poll(time.monotonic())
        if action is None:
            return
        client, request, callback = self._bootstrap_request_spec
        future = self._bootstrap_future
        self._bootstrap_future = None
        if future is not None:
            client.remove_pending_request(future)
            future.cancel()
        label = getattr(request, 'name', 'model_list')
        if action == 'exhausted':
            self.get_logger().error(
                f'bootstrap failed: request={label} timeout retries exhausted; detection remains disabled')
            self.bootstrap_watchdog.cancel()
            return
        self.get_logger().warn(
            f'bootstrap timeout: request={label} retry={self._bootstrap_deadline.retries}')
        self._bootstrap_call(client, request, callback, retry=True)

    def _try_bootstrap(self):

        if not self.model_list_cli.wait_for_service(timeout_sec=0.5):
            self.get_logger().info('waiting /get_model_list ...')
            return
        if not self.entity_state_cli.wait_for_service(timeout_sec=0.5):
            self.get_logger().info('waiting /get_entity_state ...')
            return
        self.bootstrap_timer.cancel()
        self._bootstrap_call(self.model_list_cli, GetModelList.Request(), self._on_model_list)

    def _on_model_list(self, future):
        try:
            resp = future.result()
        except Exception as ex:
            self.get_logger().error(f'GetModelList exception: {ex}; retrying')
            self.bootstrap_timer.reset()
            return
        if resp is None:
            self.get_logger().error('GetModelList returned None; retrying')
            self.bootstrap_timer.reset()
            return
        pest_names = sorted(
            n for n in resp.model_names if n.startswith(self.child_prefix)
        )
        if not pest_names:
            self.get_logger().warn(
                f'no entities with prefix "{self.child_prefix}" in Gazebo; retrying'
            )
            self.bootstrap_timer.reset()
            return

        self._pending_names = list(pest_names)
        self._fetch_next_state()

    def _fetch_next_state(self):
        if not self._pending_names:
            self.bootstrap_watchdog.cancel()
            self.get_logger().info(
                f'canonical map ready: {len(self.canonical_map)} entries'
            )
            self.get_logger().info('association_canonical_snapshot ' + json.dumps(dict(
                frame=self.canonical_frame, threshold_m=self.match_threshold,
                policy=self.association_policy, canonical=self.canonical_map)))

            self._anchor_gate_finalize(monotone=False)

            self._lane_finalize()
            self.det_sub = self.create_subscription(
                Detection2DArray, 'detection', self.det_callback, 10
            )
            return
        name = self._pending_names.pop(0)
        req = GetEntityState.Request()
        req.name = name
        req.reference_frame = self.canonical_frame
        self._bootstrap_call(self.entity_state_cli, req,
                             lambda fut, n=name: self._on_entity_state(fut, n))

    def _on_entity_state(self, future, name):
        try:
            resp = future.result()
        except Exception as ex:
            self.get_logger().warn(f'GetEntityState exception for {name}: {ex}')
            self._fetch_next_state()
            return
        if resp is None or not resp.success:
            self.get_logger().warn(f'GetEntityState failed for {name}')
        else:
            try:
                idx = int(name[len(self.child_prefix):])
                p = resp.state.pose.position
                self.canonical_map[idx] = (p.x, p.y, p.z)
                self.original_map[idx] = (p.x, p.y, p.z)
                self.get_logger().info(
                    f'canonical {name} = ({p.x:.3f}, {p.y:.3f}, {p.z:.3f})'
                )
            except ValueError:
                self.get_logger().warn(f'skipping non-indexed pest name: {name}')
        self._fetch_next_state()

    def _on_killed(self, msg: Int32):
        pid = msg.data
        if self.canonical_map.pop(pid, None) is not None:
            self.get_logger().info(f'pest{pid} killed — removed from canonical map')

        for tid, tk in list(self._tracks.items()):
            if tk.gid == pid:
                self.get_logger().info(f'pest{pid} killed — dropping track{tid}')
                self._tracks.pop(tid, None)

        if getattr(self, 'trk_anchor_gate', 0.0) > 0.0:
            self._anchor_gate_finalize(monotone=True)

    def _on_respawned(self, msg: Int32):
        pid = msg.data
        coords = self.original_map.get(pid)
        if coords is None:
            self.get_logger().warn(f'respawn of pest{pid} with no original coords')
            return
        self.canonical_map[pid] = coords
        self.get_logger().info(f'pest{pid} respawned — restored to canonical map')

        if getattr(self, 'trk_anchor_gate', 0.0) > 0.0:
            self._anchor_gate_finalize(monotone=True)

    def _now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _trk_load_config(self):
        self.trk_en = bool(self.get_parameter('track_enable').value)
        gate = float(self.get_parameter('track_assoc_gate').value)
        ingate = float(self.get_parameter('track_innov_gate').value)
        bgate = float(self.get_parameter('track_bind_gate').value)
        coast = float(self.get_parameter('track_coast_s').value)
        cmax = float(self.get_parameter('track_coast_max_dt').value)
        r = float(self.get_parameter('track_r').value)
        q = float(self.get_parameter('track_q').value)
        ttl = float(self.get_parameter('track_unbound_ttl').value)
        bttl = float(self.get_parameter('track_bound_ttl').value)
        agate = float(self.get_parameter('track_anchor_gate').value)
        aspan = float(self.get_parameter('track_anchor_span').value)
        amarg = float(self.get_parameter('track_anchor_margin').value)
        lgate = float(self.get_parameter('track_lane_gate').value)
        cfgf = str(self.get_parameter('config_file').value).strip()
        if cfgf:
            try:
                with open(cfgf) as f:
                    data = yaml.safe_load(f) or {}
                tk = data.get('tracking') or {}
                if 'enable' in tk:
                    self.trk_en = bool(tk['enable'])
                gate = float(tk.get('assoc_gate', gate))
                ingate = float(tk.get('innov_gate', ingate))
                bgate = float(tk.get('bind_gate', bgate))
                coast = float(tk.get('coast_s', coast))
                cmax = float(tk.get('coast_max_dt', cmax))
                r = float(tk.get('r', r))
                q = float(tk.get('q', q))
                ttl = float(tk.get('unbound_ttl', ttl))
                bttl = float(tk.get('bound_ttl', bttl))
                agate = float(tk.get('anchor_gate', agate))
                aspan = float(tk.get('anchor_span', aspan))
                amarg = float(tk.get('anchor_margin', amarg))
                lgate = float(tk.get('lane_gate', lgate))
            except Exception as ex:
                self.get_logger().warn(f'tracking config load failed: {ex}')
        self.trk_gate = gate
        self.trk_innov = ingate
        self.trk_bind_gate = bgate
        self.trk_coast_s = coast
        self.trk_coast_max_dt = cmax
        self.trk_r = r
        self.trk_q = q
        self.trk_ttl = ttl
        self.trk_bound_ttl = bttl

        self.trk_anchor_req = agate
        self.trk_anchor_span = aspan
        self.trk_anchor_margin = amarg
        self.trk_anchor_gate = 0.0

        self.trk_lane_req = lgate
        self.trk_lane_gate = 0.0
        self._lane_c = None
        self._lane_u = None
        self._n_lane_rej = 0
        self._last_lane_log = 0.0
        self._trk_pending = []
        self._tracks = {}
        self._next_tid = 1
        self._frame_used_tracks = set()
        self._tick_n = 0
        self._last_bind_reject = 0.0
        if self.trk_en:
            self.get_logger().info(
                f'tracking ENABLED gate={gate:.3f} innov={ingate:.3f} '
                f'bind_gate={bgate:.3f} '
                f'coast={coast:.1f} coast_dt={cmax:.2f} '
                f'r={r:.3f} q={q:.4f} ttl={ttl:.1f} bttl={bttl:.1f}')
            self.get_logger().info(
                f'anchor gate requested={agate:.3f} span={aspan:.3f} '
                f'margin={amarg:.3f} (生效值待 canonical 就绪后计算)')
        else:
            self.get_logger().info('tracking disabled (legacy per-frame NN path)')
        self.get_logger().info(
            f'lane gate requested={lgate:.3f} (生效值待锚齐后计算；0=关闭)')

    def _canonical_half_spacing(self):
        'canonical 锚的**最近邻间距的一半**(m)。这是 E 的身份安全硬上界：'
        pts = list(self.canonical_map.values())
        if len(pts) < 2:
            return 0.0
        best = None
        for i in range(len(pts)):
            xi, yi, zi = pts[i]
            for j in range(i + 1, len(pts)):
                xj, yj, zj = pts[j]
                d2 = (xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2
                if best is None or d2 < best:
                    best = d2
        return 0.5 * (best ** 0.5)

    def _anchor_gate_finalize(self, monotone=True):
        '由 canonical_map **自己算**生效的 E 门，并做启动自检。'
        req = float(getattr(self, 'trk_anchor_req', 0.0))
        span = float(getattr(self, 'trk_anchor_span', 0.0))
        marg = float(getattr(self, 'trk_anchor_margin', 0.010))
        if req <= 0.0:
            self.trk_anchor_gate = 0.0
            return
        if span <= 0.0:
            self.trk_anchor_gate = 0.0
            self.get_logger().error(
                f'anchor gate DISABLED: track_anchor_gate={req:.3f} 但 '
                f'track_anchor_span 未申报(=0)。请填本配置实际部署的虫行程半跨'
                f'（const 档=leaf_patch_m，sin 档=motion_amp）—— 门必须由它算出来，'
                f'不许硬编码（M3：盲写 0.13 在 patch=0.12 时只剩 10mm 余量）。')
            return
        half = self._canonical_half_spacing()
        if half > 0.0 and span >= half:
            self.trk_anchor_gate = 0.0
            self.get_logger().error(
                f'anchor gate DISABLED: 半跨 span={span:.3f}m ≥ 半间距 '
                f'{half:.3f}m ⇒ 虫会走到离**邻虫的锚**更近处，帧级 argmin 会'
                f'张冠李戴（**打错虫**，且是静默的）。请先把 leaf_patch_m / '
                f'motion_amp 降到 {half:.3f} 以下再开 E。')
            return
        caps = [req, span + marg]
        if half > 0.0:
            caps.append(half)
        gate = min(caps)
        if monotone:
            prev = float(getattr(self, 'trk_anchor_gate', 0.0))
            if 0.0 < prev < gate:
                gate = prev
        self.trk_anchor_gate = gate
        self.get_logger().info(
            f'anchor gate ENABLED: 生效={gate:.3f} (请求={req:.3f} '
            f'半间距={half:.3f} 半跨={span:.3f} 余量={half - span:.3f} '
            f'margin={marg:.3f} anchors={len(self.canonical_map)})')

    @staticmethod
    def _perp_to_line(c, u, p):
        """点 p 到「过 c、方向 u」这条**无限长直线**的垂轴距 (m)。"""
        dx, dy, dz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
        t = dx * u[0] + dy * u[1] + dz * u[2]
        return math.sqrt(max(0.0, dx * dx + dy * dy + dz * dz - t * t))

    def _lane_finalize(self):
        '由 canonical 锚自己拟合**跑道中心线**，算出生效的垂轴闸。'
        req = float(getattr(self, 'trk_lane_req', 0.0))
        if req <= 0.0:
            self.trk_lane_gate = 0.0
            return
        pts = list(getattr(self, 'original_map', {}).values())
        if len(pts) < 2:
            self.trk_lane_gate = 0.0
            self.get_logger().error(
                f'lane gate DISABLED: track_lane_gate={req:.3f} 但锚只有 '
                f'{len(pts)} 个（<2 ⇒ 跑道方向不可定）。')
            return

        best = None
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d2 = sum((pts[i][k] - pts[j][k]) ** 2 for k in range(3))
                if best is None or d2 > best[0]:
                    best = (d2, pts[i], pts[j])
        _d2, pa, pb = best
        if _d2 <= 1e-12:
            self.trk_lane_gate = 0.0
            self.get_logger().error('lane gate DISABLED: 锚全部重合，方向不可定。')
            return
        L = math.sqrt(_d2)
        u = tuple((pb[k] - pa[k]) / L for k in range(3))
        c = tuple(sum(p[k] for p in pts) / len(pts) for k in range(3))
        resid = [self._perp_to_line(c, u, p) for p in pts]
        rmax = max(resid)
        if rmax > req * 0.5:
            self.trk_lane_gate = 0.0
            self.get_logger().error(
                f'lane gate DISABLED: 锚自身的垂轴残差 max={rmax * 1000:.1f}mm > '
                f'门/2={req * 500.0:.1f}mm ⇒ 锚不在一条线上，"跑道线"描述不了虫的'
                f'轨迹，用它当闸只会误杀真观测。')
            return
        self._lane_c = c
        self._lane_u = u
        self.trk_lane_gate = req
        self.get_logger().info(
            f'lane gate ENABLED: 生效={req:.3f} 锚={len(pts)} '
            f'中心=({c[0]:.3f},{c[1]:.3f},{c[2]:.3f}) '
            f'方向=({u[0]:+.4f},{u[1]:+.4f},{u[2]:+.4f}) '
            f'锚残差max={rmax * 1000:.2f}mm')

    def _anchor_assign(self, pts):
        '帧级互斥 argmin：每个 canonical 锚只认领本帧**离它最近的那一个**观测，'
        n = len(pts)
        out = [None] * n
        if self.trk_anchor_gate <= 0.0 or not self.canonical_map:
            return out
        lim = self.trk_anchor_gate ** 2
        cands = []
        for pid, (cx, cy, cz) in self.canonical_map.items():
            best = None
            for i, (x, y, z) in enumerate(pts):
                d2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
                if best is None or d2 < best[0]:
                    best = (d2, pid, i)
            if best is not None and best[0] <= lim:
                cands.append(best)
        cands.sort(key=lambda t: t[0])
        used_pid, used_idx = set(), set()
        for _d2, pid, i in cands:
            if pid in used_pid or i in used_idx:
                continue
            used_pid.add(pid)
            used_idx.add(i)
            out[i] = pid
        return out

    def _trk_flush_pending(self):
        """本帧检测收齐后再做帧级 argmin 分配，然后逐条走 _trk_observe。
        必须帧级：互斥 argmin 要看到本帧**全部**观测（见 _anchor_assign）。"""
        pend = self._trk_pending
        self._trk_pending = []
        if not pend:
            return
        claims = self._anchor_assign([(x, y, z) for _d, x, y, z in pend])
        for (det, x, y, z), pid in zip(pend, claims):
            self._trk_observe(det, x, y, z, anchor_pid=pid)

    def _trk_broadcast(self, gid, x, y, z):
        bx = float(x) + self.meas_bias_x
        by = float(y) + self.meas_bias_y
        bz = float(z)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.canonical_frame
        t.child_frame_id = f'{self.child_prefix}{gid}'
        t.transform.translation.x = bx
        t.transform.translation.y = by
        t.transform.translation.z = bz
        t.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t)

    def _publish_seen(self, gid, x, y, z):
        """Fix B #147：发 /pest_seen=gid（真实观测广播专用）。coast 路径不调它。"""
        m = Int32()
        m.data = int(gid)
        self.seen_pub.publish(m)
        if self.source_observation_pub is not None and (
                not getattr(self, 'require_exact_source_tf', False)
                or getattr(self, '_frame_exact_source_tf', False)):
            source_stamp = self._frame_source_stamp
            if source_stamp.sec or source_stamp.nanosec:
                observed = TransformStamped()
                observed.header.stamp = source_stamp
                observed.header.frame_id = self.canonical_frame
                observed.child_frame_id = f'{self.child_prefix}{gid}'
                observed.transform.translation.x = float(x) + self.meas_bias_x
                observed.transform.translation.y = float(y) + self.meas_bias_y
                observed.transform.translation.z = float(z)
                observed.transform.rotation.w = 1.0
                self.source_observation_pub.publish(observed)
                if getattr(self, '_d1', None) is not None:
                    self._d1.emit('source_publish', lambda: dict(source_stamp=source_stamp.sec*1000000000+source_stamp.nanosec, target=int(gid), frame=self.canonical_frame))

    def _trk_publish_measure(self, gid, det):
        if not (self.fx and self.fy):
            return
        z = float(det.results[0].pose.pose.position.z)
        if z <= 0:
            return
        size_x = float(det.bbox.size_x)
        size_y = float(det.bbox.size_y)
        length = max(size_x / self.fx, size_y / self.fy) * z
        m = PestMeasure()
        m.id = int(gid)
        m.length = float(length)
        self.measure_pub.publish(m)

    def _trk_observe(self, det, x, y, z, anchor_pid=None):
        '一次新检测世界点 → 关联(编号)或出生；命中则 KF 更新并广播平滑位。'
        now = self._now_s()
        tk = self._trk_match(x, y, z, now)
        if tk is None:

            if anchor_pid is not None and self.trk_anchor_gate > 0.0:
                cx, cy, cz = self.canonical_map[anchor_pid]
                d = ((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) ** 0.5
                if d <= self.trk_anchor_gate:
                    tkp = None
                    for t2 in self._tracks.values():
                        if t2.gid == anchor_pid:
                            tkp = t2
                            break
                    if tkp is None:

                        gid = self._trk_spawn(x, y, z, now,
                                              force_pid=anchor_pid, canon_d=d)
                        if gid is not None:
                            self._trk_broadcast(gid, x, y, z)
                            self._trk_publish_measure(gid, det)
                            self._publish_seen(gid, x, y, z)
                        return
                    if tkp.tid not in self._frame_used_tracks:

                        tkp.reset(x, y, z, now)
                        self._frame_used_tracks.add(tkp.tid)
                        if now - tkp.ll > 1.0:
                            tkp.ll = now
                            self.get_logger().info(
                                f'E reacq track{tkp.tid}->pest{anchor_pid} '
                                f'anchor_d={d:.3f}m n={tkp.n_obs} (KF reset)')
                        self._trk_broadcast(anchor_pid, x, y, z)
                        self._trk_publish_measure(anchor_pid, det)
                        self._publish_seen(anchor_pid, x, y, z)
                        return

            if self._frame_used_tracks:
                for t2 in self._tracks.values():
                    if t2.tid not in self._frame_used_tracks:
                        continue
                    ex, ey, ez = t2.extrap(now)

                    if ((x - ex) ** 2 + (y - ey) ** 2
                            + (z - ez) ** 2) < self.trk_innov ** 2:
                        return
            gid = self._trk_spawn(x, y, z, now)
            if gid is not None:
                self._trk_broadcast(gid, x, y, z)
                self._trk_publish_measure(gid, det)
                self._publish_seen(gid, x, y, z)
            return

        tk.step(x, y, z, now)
        self._frame_used_tracks.add(tk.tid)
        gid = tk.gid
        if gid is None:

            if now - tk.ll > 2.0:
                tk.ll = now
                self.get_logger().info(
                    f'track{tk.tid} (unbound) obs n={tk.n_obs} — no identity')
            return
        if now - tk.ll > 1.0:
            tk.ll = now
            px, py, pz = tk.state_pos()
            vx, vy, vz = tk.state_vel()
            self.get_logger().info(
                f'obs track{tk.tid}->pest{gid} n={tk.n_obs} '
                f'p=({px:.3f},{py:.3f},{pz:.3f}) v=({vx:.3f},{vy:.3f},{vz:.3f})')
        px, py, pz = tk.state_pos()
        self._trk_broadcast(gid, px, py, pz)
        self._trk_publish_measure(gid, det)
        self._publish_seen(gid, px, py, pz)

    def _trk_match(self, x, y, z, now):

        for want_bound in (True, False):
            best, best_d2 = None, self.trk_innov ** 2
            for tk in self._tracks.values():
                if tk.tid in self._frame_used_tracks:
                    continue
                if want_bound and tk.gid is None:
                    continue
                ex, ey, ez = tk.extrap(now)
                d2 = (x - ex) ** 2 + (y - ey) ** 2 + (z - ez) ** 2
                if d2 < best_d2:
                    best_d2, best = d2, tk
            if best is not None:
                return best
        return None

    def _trk_spawn(self, x, y, z, now, force_pid=None, canon_d=None):
        used_pids = {tk.gid for tk in self._tracks.values()
                     if tk.gid is not None}

        if force_pid is not None:
            if force_pid in used_pids:
                return None
            tid = self._next_tid
            self._next_tid += 1
            self._tracks[tid] = _PestTrack(tid, force_pid, x, y, z,
                                           self.trk_r, self.trk_q, now)
            self._frame_used_tracks.add(tid)
            self.get_logger().info(
                f'spawn track{tid} -> pest{force_pid} '
                f'(E anchor d={float(canon_d or 0.0):.3f}m, bind_gate bypassed)')
            return force_pid

        best_pid, best_d2 = None, self.trk_bind_gate ** 2
        for pid, (cx, cy, cz) in self.canonical_map.items():
            if pid in used_pids:
                continue
            d2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
            if d2 < best_d2:
                best_d2, best_pid = d2, pid
        tid = self._next_tid
        self._next_tid += 1
        if best_pid is not None:
            self._tracks[tid] = _PestTrack(tid, best_pid, x, y, z,
                                           self.trk_r, self.trk_q, now)
            self.get_logger().info(
                f'spawn track{tid} -> pest{best_pid} '
                f'(canonical d={best_d2 ** 0.5:.3f}m)')
            return best_pid

        self._tracks[tid] = _PestTrack(tid, None, x, y, z,
                                       self.trk_r, self.trk_q, now)

        if best_pid is None:
            near = None
            for pid, (cx, cy, cz) in self.canonical_map.items():
                if pid in used_pids:
                    continue
                d2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
                if d2 < self.trk_gate ** 2 and (near is None or d2 < near[1]):
                    near = (pid, d2)
            if near is not None and now - self._last_bind_reject > 5.0:
                self._last_bind_reject = now
                self.get_logger().info(
                    f'spawn rejected by bind_gate={self.trk_bind_gate:.3f}: '
                    f'point d={near[1] ** 0.5:.3f}m from free pest{near[0]} '
                    f'(would bind under assoc_gate={self.trk_gate:.3f})')
        self.get_logger().info(
            f'spawn track{tid} (unbound; no free canonical slot)')
        return None

    def _trk_tick(self):
        if not self.trk_en:
            return
        now = self._now_s()
        self._tick_n += 1
        reap = []
        n_bound = n_coast = n_release = 0
        for tk in self._tracks.values():
            if tk.gid is None:
                if now - tk.born_t > self.trk_ttl:
                    reap.append(tk.tid)
                continue
            n_bound += 1
            if now - tk.obs_t > self.trk_bound_ttl:

                self.get_logger().info(
                    f'release track{tk.tid}->pest{tk.gid} '
                    f'(stale {now - tk.obs_t:.1f}s > {self.trk_bound_ttl:.1f}s; '
                    'slot freed)')
                reap.append(tk.tid)
                n_release += 1
                continue
            if now - tk.obs_t > self.trk_coast_s:
                continue

            ex, ey, ez = tk.extrap(tk.obs_t + self.trk_coast_max_dt)
            self._trk_broadcast(tk.gid, ex, ey, ez)
            n_coast += 1
        for tid in reap:
            self._tracks.pop(tid, None)
        if self._tick_n % 20 == 0:
            self.get_logger().info(
                f'track tick: {len(self._tracks)} tracks (bound={n_bound}) '
                f'coast-bcast={n_coast} reaped={len(reap)} '
                f'release={n_release}')

    def det_callback(self, msg: Detection2DArray):
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('association_input', lambda: dict(source_stamp=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec, count=len(msg.detections)))
        if not self.canonical_map:
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('association_reject', lambda: dict(reason='missing_canonical_map', source_stamp=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec))
            return
        if self.trk_en:
            self._frame_used_tracks = set()
            self._trk_pending = []
        self._dcb = getattr(self, '_dcb', 0) + 1
        if self._dcb % 50 == 0:
            nc = sum(1 for d in msg.detections
                     if d.id == self.cls_name and d.results)
            self.get_logger().info(
                f'det_cb #{self._dcb}: total={len(msg.detections)} '
                f'caterpillar={nc}')
        try:
            cam_to_canonical = self.tf_buffer.lookup_transform(
                self.canonical_frame,
                self.camera_frame,
                rclpy.time.Time(),
                Duration(seconds=0.2),
            )
        except TransformException as ex:
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('tf_reject', lambda: dict(reason='latest_tf_unavailable', error_type=type(ex).__name__, source_stamp=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec))
            self.get_logger().warn(f'TF lookup failed: {ex}')
            return

        corr_tf = None
        historical_error = 'zero_requested_stamp'
        hs = msg.header.stamp
        self._frame_source_stamp = hs
        if hs.sec != 0 or hs.nanosec != 0:
            try:
                corr_tf = self.tf_buffer.lookup_transform(
                    self.canonical_frame, self.camera_frame, hs,
                    Duration(seconds=0.2))
                historical_error = None
            except TransformException as ex:
                historical_error = f'{type(ex).__name__}: {ex}'
                corr_tf = None
        self._frame_exact_source_tf = bool(
            corr_tf is not None and corr_tf.header.stamp == hs)
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('tf_selected', lambda: dict(source_stamp=hs.sec*1000000000+hs.nanosec, exact_source=self._frame_exact_source_tf, historical_error=historical_error, tf_stamp=(corr_tf if corr_tf is not None else cam_to_canonical).header.stamp.sec*1000000000+(corr_tf if corr_tf is not None else cam_to_canonical).header.stamp.nanosec))

        frame_candidates = None
        frame_matches = {}
        if self.association_policy == 'frame_nearest_cost':

            frame_candidates, points = {}, {}
            for index, det in enumerate(msg.detections):
                if det.id != self.cls_name or not det.results:
                    continue
                cam_p = det.results[0].pose.pose.position
                ps = PointStamped()
                ps.header.frame_id = self.camera_frame
                ps.point.x, ps.point.y, ps.point.z = (
                    float(cam_p.x), float(cam_p.y), float(cam_p.z))
                latest = do_transform_point(ps, cam_to_canonical).point
                corrected = (do_transform_point(ps, corr_tf).point
                             if corr_tf is not None else latest)
                frame_candidates[index] = (latest, corrected)
                xyz = (float(corrected.x), float(corrected.y), float(corrected.z))
                if self.trk_lane_gate > 0.0 and self._perp_to_line(
                        self._lane_c, self._lane_u, xyz) > self.trk_lane_gate:
                    continue
                points[index] = xyz
            competition = select_frame_targets(
                points, self.canonical_map, self.match_threshold,
                lambda index: repr(msg.detections[index]))
            frame_matches = competition['matches']
            self.get_logger().info('association_frame ' + json.dumps(dict(
                stamp_ns=hs.sec * 1000000000 + hs.nanosec,
                policy=self.association_policy, decisions=competition['decisions'])))

        used_ids = set()
        for detection_index, det in enumerate(msg.detections):
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('association_candidate', lambda: dict(source_stamp=hs.sec*1000000000+hs.nanosec, candidate_index=detection_index, class_id=det.id, has_depth=bool(det.results), primary_class=det.results[0].hypothesis.class_id if det.results else None))
            if det.id != self.cls_name or not det.results:
                continue
            cam_p = det.results[0].pose.pose.position

            ps = PointStamped()
            ps.header.frame_id = self.camera_frame
            ps.point.x = float(cam_p.x)
            ps.point.y = float(cam_p.y)
            ps.point.z = float(cam_p.z)

            if frame_candidates is None:
                world_latest = do_transform_point(ps, cam_to_canonical).point
                world_p = (do_transform_point(ps, corr_tf).point
                           if corr_tf is not None else world_latest)
            else:
                world_latest, world_p = frame_candidates[detection_index]
            if self.tf_provenance_enabled:
                record = transform_record(
                    hs, detection_index,
                    corr_tf if corr_tf is not None else cam_to_canonical,
                    cam_p, world_p, corr_tf is not None, historical_error)
                self.get_logger().info('tf_provenance ' + json.dumps(record))

            if self.trk_lane_gate > 0.0:
                pp = self._perp_to_line(
                    self._lane_c, self._lane_u,
                    (float(world_p.x), float(world_p.y), float(world_p.z)))
                if pp > self.trk_lane_gate:
                    if getattr(self, '_d1', None) is not None:
                        self._d1.emit('association_reject', lambda: dict(source_stamp=hs.sec*1000000000+hs.nanosec, candidate_index=detection_index, reason='lane_gate', perpendicular_m=float(pp)))
                    self._n_lane_rej += 1
                    _t = self._now_s()
                    if _t - self._last_lane_log > 5.0:
                        self._last_lane_log = _t
                        self.get_logger().info(
                            f'lane gate: 拒观测 perp={pp * 1000:.0f}mm > '
                            f'{self.trk_lane_gate * 1000:.0f}mm '
                            f'(累计 {self._n_lane_rej} 框)')
                    continue

            if self.trk_en:

                if self.trk_anchor_gate > 0.0:

                    self._trk_pending.append(
                        (det, float(world_p.x), float(world_p.y),
                         float(world_p.z)))
                else:
                    self._trk_observe(det, float(world_p.x), float(world_p.y),
                                      float(world_p.z))
                continue

            if frame_candidates is None:
                best_id, best_d2 = select_target(
                    (world_p.x, world_p.y, world_p.z), self.canonical_map,
                    used_ids, self.match_threshold, self.association_policy)
            else:
                best_id, best_d2 = frame_matches.get(
                    detection_index, (None, self.match_threshold ** 2))
            if best_id is None:
                if getattr(self, '_d1', None) is not None:
                    self._d1.emit('association_reject', lambda: dict(source_stamp=hs.sec*1000000000+hs.nanosec, candidate_index=detection_index, reason='no_selected_target', distance_squared=best_d2))
                continue
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('association_selected', lambda: dict(source_stamp=hs.sec*1000000000+hs.nanosec, candidate_index=detection_index, target=int(best_id), distance_squared=best_d2))
            self.get_logger().info(f'matched pest{best_id} at d={best_d2**0.5:.3f}m')

            nearest_pid = min(self.canonical_map, key=lambda pid: (
                (world_p.x - self.canonical_map[pid][0]) ** 2
                + (world_p.y - self.canonical_map[pid][1]) ** 2
                + (world_p.z - self.canonical_map[pid][2]) ** 2))
            nearest_xyz = self.canonical_map[nearest_pid]
            nearest_distance = math.sqrt(
                (world_p.x - nearest_xyz[0]) ** 2
                + (world_p.y - nearest_xyz[1]) ** 2
                + (world_p.z - nearest_xyz[2]) ** 2)
            self.get_logger().info(
                f'assoc frame={hs.sec}.{hs.nanosec:09d} order={detection_index} '
                f'primary={det.results[0].hypothesis.class_id} selected={best_id} '
                f'nearest_all={nearest_pid} nearest_d={nearest_distance:.6f} '
                f'nearest_used={nearest_pid in used_ids} '
                f'world=({world_p.x:.6f},{world_p.y:.6f},{world_p.z:.6f})')
            if self.association_depth_diagnostics:
                record = association_depth_record(
                    det,
                    stamp_ns=hs.sec * 1000000000 + hs.nanosec,
                    order=detection_index,
                    selected_id=best_id,
                    selected_distance_m=math.sqrt(best_d2),
                    nearest_id=nearest_pid,
                    nearest_distance_m=nearest_distance,
                )
                if record is not None:
                    self.get_logger().info(
                        'association_depth_audit ' + json.dumps(record))
            used_ids.add(best_id)
            if corr_tf is not None:
                gx, gy, gz = self.canonical_map[best_id]

                rdx = float(world_latest.x) - gx
                rdy = float(world_latest.y) - gy
                rdz = float(world_latest.z) - gz
                cdx = float(world_p.x) - gx
                cdy = float(world_p.y) - gy
                cdz = float(world_p.z) - gz
                raw_d = (rdx * rdx + rdy * rdy + rdz * rdz) ** 0.5
                corr_d = (cdx * cdx + cdy * cdy + cdz * cdz) ** 0.5
                c0 = cam_to_canonical.transform.translation
                c1 = corr_tf.transform.translation
                d_cam = ((c1.x - c0.x) ** 2 + (c1.y - c0.y) ** 2
                         + (c1.z - c0.z) ** 2) ** 0.5
                self.get_logger().info(
                    f'tcorr pest{best_id}: raw_d={raw_d:.3f} corr_d={corr_d:.3f} '
                    f'd_cam={d_cam:.3f}')

            bx = float(world_p.x) + self.meas_bias_x
            by = float(world_p.y) + self.meas_bias_y
            bz = float(world_p.z)

            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = self.canonical_frame
            t.child_frame_id = f'{self.child_prefix}{best_id}'
            t.transform.translation.x = bx
            t.transform.translation.y = by
            t.transform.translation.z = bz
            t.transform.rotation.w = 1.0
            self.tf_broadcaster.sendTransform(t)
            self._publish_seen(best_id, world_p.x, world_p.y, world_p.z)

            if self.fx and self.fy:
                z = float(cam_p.z)
                if z > 0:
                    size_x = float(det.bbox.size_x)
                    size_y = float(det.bbox.size_y)
                    length = max(size_x / self.fx, size_y / self.fy) * z
                    m = PestMeasure()
                    m.id = best_id
                    m.length = float(length)
                    self.measure_pub.publish(m)

        if self.trk_en and self.trk_anchor_gate > 0.0:

            self._trk_flush_pending()

def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = DetTF()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if node is not None:
                receiver = getattr(node, 'tf_receiver', None)
                if receiver is not None:
                    receiver.close()
                node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()
