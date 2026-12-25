#!/usr/bin/env python3
'巡视/消杀编排节点（底盘开环 + 环绕巡检 + 50mm 对准 + 质量致死）。'
from patrol.diagnostic_events import diagnostic_from_environment
import csv
import json
import math
import os
import time
from threading import RLock
from patrol.inspection_feedback import InspectionFeedback
from collections import deque

import numpy as np
import rclpy
import yaml
from patrol.experiment_session import (
    ExperimentClock, ExperimentSession, ExperimentSessionError)
from patrol.replan_policy import geometry_decision
from patrol.reuse_guard import reuse_decision
from patrol.prefire_recheck import prefire_action, prefire_decision
from patrol.prefire_observation import observation_readiness
from patrol.visual_refine import source_target, aligned_rotation
from patrol.roll_continuity import roll_reference_diagnostic, global_roll_limit
from patrol.servo_tracking import local_fire_cap, tracking_sample
from patrol.planning_retry import plan_with_retry
from patrol.aim_direction_retry import shoulderward_pose
from patrol.arrival_consistency import SimWallRate, consistent_plan
from patrol.planning_relocation import relocation_request
from patrol.arrival_geometry import arrival_components, arrival_tf_timing
from patrol.kalman_axis import CVKalmanAxis
from patrol.tcp_hcr_prediction import SourceKalmanBank, estimated_arrival_ns
from patrol.prediction_diagnostics import prediction_history
from patrol.prediction_readiness import readiness_snapshot, prioritize_ready_pids
from patrol.lock_consistency import consistent_lock
from patrol.view_attempt_gate import ViewAttemptGate, select_diagnostic_views
from patrol.scene_stability import wait_base_stable
from rclpy.duration import Duration
from rclpy.clock import Clock, ClockType
from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node

from std_msgs.msg import Int32, Bool
from std_srvs.srv import Trigger
from gazebo_msgs.msg import ModelStates
from gazebo_msgs.srv import GetEntityState
from geometry_msgs.msg import Twist, TwistStamped, Pose, Point, PoseStamped, TransformStamped
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from tf2_ros import Buffer, TransformException
from vision.tf_receiver import DedicatedTfReceiver
from tf2_msgs.msg import TFMessage
from ur5e_gripper_control.srv import (PlanToPose, PlanCartesianPath, Fire,
                                     StartJointTrajectory, SyncCollisionWorld)
from ur5e_gripper_control.msg import PestFireTarget

from moveit_msgs.srv import (ApplyPlanningScene, GetPositionIK,
                             GetStateValidity)
from moveit_msgs.msg import (PlanningScene, PlanningSceneWorld, CollisionObject,
                             MoveItErrorCodes)
from shape_msgs.msg import SolidPrimitive

ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

JOINT_TRAJ_TOPIC = "/ur5e_arm_controller/joint_trajectory"

READY_JOINTS = [0.0, 4.7124, 0.0, 0.0, -1.5707, 0.0]

def rpy_to_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr]])

def matrix_to_rpy(R):
    p = math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))
    return (math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0]))

def pose_to_matrix(x, y, z, roll, pitch, yaw):
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(roll, pitch, yaw)
    T[:3, 3] = [x, y, z]
    return T

def tf_to_matrix(ts):
    t = ts.transform.translation
    q = ts.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [t.x, t.y, t.z]
    return T

def _wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a

def z_axis_to_rotation(z):
    """返回把 +z 对齐到单位向量 z 的旋转矩阵（列为 [x y z]）。"""
    z = np.asarray(z, dtype=float)
    z = z / np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(z, up)) > 0.99:
        up = np.array([1.0, 0.0, 0.0])
    y = np.cross(up, z)
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)

MODEL_MINSPAN_S = 6.0
MODEL_EPS = 0.20
MODEL_MOTION_RATIO = 0.5
MODEL_OMEGA_LO, MODEL_OMEGA_HI = 0.05, 2.0

MODEL_HIST_S = 32.0

TIP_CONFIRM_N = 3
TIP_CONFIRM_S = 2.0
TIP_STALE_S = 1.0
TIP_KEEP_S = 6.0
TIP_OMEGA_FLOOR = 0.05

def _m_fit(pts, kind):
    """按 kind 拟合单轴历史 pts=[(wall, val)]，返回含 'k'/'rms' 的字典或 None。"""
    n = len(pts)
    t = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    if kind == 'hold':
        if n < 3:
            return None
        m = float(y.mean())
        return dict(k='hold', X0=m, rms=float(np.sqrt(((y - m) ** 2).mean())))
    if kind == 'line':
        if n < 3 or np.ptp(t) < 1e-6:
            return None
        c, *_ = np.linalg.lstsq(np.column_stack([np.ones(n), t]), y, rcond=None)
        r = c[0] + c[1] * t - y
        return dict(k='line', X0=float(c[0]), V=float(c[1]),
                    rms=float(np.sqrt((r ** 2).mean())))
    return _m_fit_harm(pts, t, y)

def _m_fit_harm(pts, t, y):
    'X0 + A·sin(ω·w+φ)：固定 ω 时对 (X0, a, b) 线性 ⇒ ω 粗扫 + 三分细化。'
    n = len(pts)
    if n < 6 or np.ptp(t) < 1e-6:
        return None

    def solve(w):
        A = np.column_stack([np.ones(n), np.sin(w * t), np.cos(w * t)])
        try:
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
        except np.linalg.LinAlgError:
            return None
        r = A @ c - y
        return float(np.sqrt((r ** 2).mean())), c

    best, bw = None, None
    w = MODEL_OMEGA_LO
    while w <= MODEL_OMEGA_HI:
        s = solve(w)
        if s is not None and (best is None or s[0] < best[0]):
            best, bw = s, w
        w += 0.02
    if best is None:
        return None
    lo, hi = bw - 0.02, bw + 0.02
    for _ in range(40):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        s1, s2 = solve(m1), solve(m2)
        if s1 is None or s2 is None:
            break
        if s1[0] < s2[0]:
            hi, best, bw = m2, s1, m1
        else:
            lo, best, bw = m1, s2, m2
    c = best[1]
    return dict(k='harm', X0=float(c[0]), A=float(math.hypot(c[1], c[2])), w=bw,
                phi=float(math.atan2(c[2], c[1])), rms=best[0])

def _m_val(m, tf):
    """取模型在时刻 tf（墙钟）的预测值。"""
    if m['k'] == 'hold':
        return m['X0']
    if m['k'] == 'line':
        return m['X0'] + m['V'] * tf
    return m['X0'] + m['A'] * math.sin(m['w'] * tf + m['phi'])

def _m_speed_p50(pts):
    """窗内相邻观测的实测速度中位数（m/s）——物理可达界的速度上界。"""
    sp = [abs(y1 - y0) / (w1 - w0) for (w0, y0), (w1, y1) in zip(pts, pts[1:])
          if w1 - w0 > 1e-3]
    sp.sort()
    return sp[len(sp) // 2] if sp else 0.0

class PestMotionKalman:
    '3 轴解耦常量速度 Kalman：每收一帧 pest{pid} TF 就更新（纯在线速度'

    def __init__(self, r=0.035 ** 2, q_accel=0.005):
        self.axes = [CVKalmanAxis(r, q_accel) for _ in range(3)]
        self.last_t = None
        self.p = None
        self.v = None
        self.innov = None

        self.hist = deque(maxlen=400)
        self.last_kinds = None

    def update(self, t_sim, xyz, wall=None):
        """t_sim = ROS sim 秒；TF 断流 >2s 视为丢跟踪，直接重新初始化。"""
        if self.last_t is None or (t_sim - self.last_t) > 2.0:
            for a, z in zip(self.axes, xyz):
                a.init(z)
            self.innov = None
        else:
            dt = t_sim - self.last_t
            self.innov = [a.step(z, dt) for a, z in zip(self.axes, xyz)]
        self.last_t = t_sim
        if wall is not None:
            self.hist.append((float(wall), (float(xyz[0]), float(xyz[1]),
                                            float(xyz[2]))))
        self.p = np.array([a.x[0] for a in self.axes])
        self.v = np.array([a.x[1] for a in self.axes])

    def predict(self, horizon):
        if self.p is None:
            return None
        return self.p + self.v * horizon

    def predict_model(self, horizon, now_wall, hist_s=MODEL_HIST_S, ho_s=8.0,
                      eps=MODEL_EPS):
        '拟合运动模型后预测 now_wall+horizon（**墙钟**）处的位置。'
        if self.p is None or now_wall is None or len(self.hist) < 6:
            return None
        win = [s for s in self.hist if s[0] >= now_wall - float(hist_s)]
        if len(win) < 6:
            return None
        kinds, out = [], []
        for i in range(3):
            wi = [(w, p[i]) for w, p in win]
            k, v = self._axis_model(wi, now_wall, float(horizon), float(ho_s),
                                    float(eps), float(self.p[i]))
            kinds.append(k or '-')
            out.append(v)
        self.last_kinds = '/'.join(kinds)
        return np.array(out)

    @staticmethod
    def _axis_model(wi, now_w, T, ho_s, eps, fb):
        """单轴：选模型 + 钳位。返回 (kind 或 None, 预测值)。"""
        tf = now_w + T
        span = wi[-1][0] - wi[0][0]
        y = np.array([p[1] for p in wi])

        kind = None
        if span >= MODEL_MINSPAN_S:
            mh = float(y.mean())
            rms_hold = float(np.sqrt(((y - mh) ** 2).mean()))
            moving = True
            if rms_hold > 0.0:
                ins = [m['rms'] for m in (_m_fit(wi, k) for k in ('line', 'harm'))
                       if m is not None]
                moving = bool(ins) and min(ins) <= MODEL_MOTION_RATIO * rms_hold

            if moving:
                hoe = min(ho_s, max(1.0, span / 3.0))
                th = now_w - hoe
                tr = [p for p in wi if p[0] <= th]
                te = [p for p in wi if p[0] > th]
                if len(tr) >= 3 and te:
                    errs = {}
                    for k in ('hold', 'line', 'harm'):
                        m = _m_fit(tr, k)
                        if m is None:
                            continue
                        errs[k] = math.sqrt(sum((_m_val(m, w) - v) ** 2
                                                for w, v in te) / len(te))
                    if errs:
                        bst = min(errs.values())
                        for k in ('hold', 'line', 'harm'):
                            if k in errs and errs[k] <= bst * (1.0 + eps):
                                kind = k
                                break

        if kind is None:
            kind = 'hold' if span >= MODEL_MINSPAN_S else None
        v = fb
        if kind is not None:
            m = _m_fit(wi, kind)
            if m is not None:
                v = _m_val(m, tf)
            else:
                kind = None

        d = _m_speed_p50(wi) * T
        v = min(max(v, float(y.min()) - d), float(y.max()) + d)
        return (kind, v)

class TplanEstimator:
    '滚动窗口 Tplan 估计：取最近 window 次实测规划墙钟时长的均值（用户'

    def __init__(self, window=30, prior_s=0.65, anchor='mean'):
        self.window = max(2, int(window))
        self.prior_s = float(prior_s)
        self.anchor = anchor if anchor in ('mean', 'median') else 'mean'
        self.samples = deque(maxlen=self.window)

    def add(self, wall_s):
        if wall_s > 0:
            self.samples.append(float(wall_s))

    def estimate(self):
        n = len(self.samples)
        if n == 0:
            return self.prior_s
        vals = [self.prior_s] * (self.window - n) + list(self.samples)
        if self.anchor == 'median':
            return float(np.median(vals))
        return float(np.mean(vals))

class PatrolNode(Node):
    def __init__(self):
        super().__init__('patrol_node')
        self._d1 = diagnostic_from_environment('patrol')
        self.declare_parameter('config_file',
                               os.environ.get('GREENHOUSE_CONFIG',''))

        self.declare_parameter('camera_frame', 'zed_camera_center')
        self.declare_parameter('tip_frame', 'laser_beam_tip')
        self.declare_parameter('plan_frame', 'tool0')
        self.declare_parameter('pest_prefix', 'pest')

        cfg_path = self.get_parameter('config_file').value
        self.cfg = yaml.safe_load(open(cfg_path))
        n_route = len(self.cfg.get('rows', self.cfg.get('stations', [])))
        self.get_logger().info(
            f'loaded config: {len(self.cfg["plants"])} plants, '
            f'{n_route} route passes')

        self.camera_frame = self.get_parameter('camera_frame').value
        self.tip_frame = self.get_parameter('tip_frame').value
        self.plan_frame = self.get_parameter('plan_frame').value
        self.pest_prefix = self.get_parameter('pest_prefix').value

        self.base_speed = float(self.cfg['base']['linear_speed'])

        self.drive_enabled = bool(self.cfg['base'].get('drive_enabled', True))
        self.inspect = self.cfg['inspection']
        self.relocation_request = relocation_request(self.inspect)
        self.lock_gate = self.inspect.get('lock_consistency', {}) or {}
        self.lock_gate_enabled = bool(self.lock_gate.get('enabled', False))
        self.lock_observations = {}
        self.lock_diagnostics = {}
        if self.lock_gate_enabled:
            if (self.cfg.get('aim', {}).get('mode', 'current') != 'current' or
                    self.lock_gate.get('stationary_experiment') is not True):
                raise ValueError('lock_consistency requires current mode and '
                                 'explicit stationary_experiment=true')
            consistent_lock([], 0, 0, window_s=self.lock_gate['window_s'],
                            min_samples=self.lock_gate['min_samples'],
                            tolerance_m=self.lock_gate['tolerance_m'])
        self.laser_cfg = self.cfg['laser']

        self.tf_buffer = Buffer()
        self.tf_receiver = DedicatedTfReceiver(self.tf_buffer, self)

        self.timer_group = MutuallyExclusiveCallbackGroup()
        self.srv_group = MutuallyExclusiveCallbackGroup()
        self.plan_cli = self.create_client(PlanToPose, 'plan_to_pose',
                                           callback_group=self.srv_group)
        self.local_correction_cli = self.create_client(
            PlanToPose, 'plan_local_correction', callback_group=self.srv_group)
        self.cartesian_cli = self.create_client(
            PlanCartesianPath, 'plan_cartesian_path',
            callback_group=self.srv_group)
        self.exec_cli = self.create_client(Trigger, 'execute_plan',
                                           callback_group=self.srv_group)
        self.joint_start_cli = self.create_client(
            StartJointTrajectory, 'start_joint_trajectory', callback_group=self.srv_group)
        self.motion_idle_cli = self.create_client(
            Trigger, 'motion_idle', callback_group=self.srv_group)
        self.world_frame_planning = self.declare_parameter(
            'world_frame_planning', os.environ.get('VISUAL_SERVOING_WORLD_FRAME_PLANNING','0')=='1').value
        self.scene_sync_enabled = (self.world_frame_planning or
            os.environ.get('VISUAL_SERVOING_SCENE_COORDINATE_SYNC', '0') == '1')
        self.scene_sync_cli = self.create_client(
            SyncCollisionWorld, 'sync_collision_world', callback_group=self.srv_group)
        self.motion_stopped_cli = self.create_client(
            Trigger, 'motion_stopped', callback_group=self.srv_group)
        self.scene_invalidate_cli = self.create_client(
            Trigger, 'invalidate_scene_coordinates', callback_group=self.srv_group)
        self._scene_generation = 0

        self.abort_cli = self.create_client(Trigger, 'abort_execution',
                                            callback_group=self.srv_group)
        self.ready_return_cli = self.create_client(Trigger, 'plan_ready_return', callback_group=self.srv_group)
        self.ready_cli = self.create_client(Trigger, 'go_ready',
                                            callback_group=self.srv_group)
        self.fire_cli = self.create_client(Fire, 'fire',
                                           callback_group=self.srv_group)

        self.fire_target_pub = self.create_publisher(
            PestFireTarget, '/pest_fire_target', 10)
        self.scene_cli = self.create_client(ApplyPlanningScene,
                                            '/apply_planning_scene',
                                            callback_group=self.srv_group)

        self.ik_cli = self.create_client(GetPositionIK, '/compute_ik',
                                         callback_group=self.srv_group)

        self.valid_cli = self.create_client(GetStateValidity,
                                            '/check_state_validity',
                                            callback_group=self.srv_group)

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tf_sub = self.create_subscription(
            TFMessage, '/tf', self._on_tf, 100)
        self.tf_static_sub = self.create_subscription(
            TFMessage, '/tf_static', self._on_tf, 100)
        self.killed_sub = self.create_subscription(
            Int32, '/pest_killed', self._on_killed, 10)
        self.respawned_sub = self.create_subscription(
            Int32, '/pest_respawned', self._on_respawned, 10)
        self._drive_lock = RLock()
        self._inspection_feedback = InspectionFeedback(ARM_JOINTS)
        self._execute_unconfirmed = None
        self._inspection_started_ns = 0
        self.arm_joints = None
        self.js_sub = self.create_subscription(
            JointState, '/joint_states', self._on_joint_states, 10)

        self._model_states = None
        self._ms_sub = self.create_subscription(
            ModelStates, '/model_states', self._on_model_states, 10)
        self._tip_logged = False

        self._ms_n = 0
        self._tip_hist = deque()
        self._tip_idx = -1
        self._tip_warned = False

        self.active_pests = {}
        self.active_pest_time = {}

        self.last_real_obs_time = {}
        self.real_obs_frames = {}
        self.prefire_observations = {}
        self.prefire_source_frames = {}
        self.prefire_source_positions = {}
        self.source_obs_received_total = 0
        self.source_obs_accepted_total = 0

        self.last_real_obs_pos = {}

        self._dec_hold_tried_epoch = {}
        self.seen_sub = self.create_subscription(
            Int32, '/pest_seen', self._on_pest_seen, 10)

        self.active_timeout = float(self.inspect.get('active_timeout', 1.0))

        self._stop_ros = None
        self._seq_still_ros = None
        self._engage_deadline_mono = None
        self.carry_refine_m = float(self.cfg.get(
            'aim', {}).get('carry_refine_m', 0.03))

        self.aim_cfg = self.cfg.get('aim', {})
        self.aim_mode = self.aim_cfg.get('mode', 'current')
        global_roll_continuity = self.aim_cfg.get('global_roll_continuity_enabled', False)
        if not isinstance(global_roll_continuity, bool):
            raise ValueError('global_roll_continuity_enabled must be a boolean')

        self.global_roll_continuity_enabled = global_roll_continuity
        self.global_roll_max_axis_change_rad = global_roll_limit(
            self.aim_cfg, bool(self.get_parameter('use_sim_time').value))
        self._roll_reference_diagnostics = deque(maxlen=500)
        self.aim_planner = str(self.aim_cfg.get('planner', 'RRTConnectkConfigDefault'))
        retry_after_view = self.aim_cfg.get('retry_after_new_view_enabled', False)
        if not isinstance(retry_after_view, bool):
            raise ValueError('retry_after_new_view_enabled must be a boolean')
        self.view_attempt_gate = ViewAttemptGate(enabled=retry_after_view)
        self.aim_plan_budget = float(self.aim_cfg.get('plan_timeout_sec', 0.0))
        self.aim_plan_wait = float(self.aim_cfg.get('plan_wait_sec', 20.0))
        self.predict_plan_retry_enabled = bool(
            self.aim_cfg.get('predict_plan_retry_enabled', False))
        self.initial_plan_retry_enabled = bool(
            self.aim_cfg.get('initial_plan_retry_enabled', False))
        if self.predict_plan_retry_enabled and not (
                math.isfinite(self.aim_plan_budget) and self.aim_plan_budget > 0
                and math.isfinite(self.aim_plan_wait) and self.aim_plan_wait > 0):
            raise ValueError('predict_plan_retry_enabled requires explicit positive '
                             'plan_timeout_sec and plan_wait_sec')
        if self.initial_plan_retry_enabled and not (
                math.isfinite(self.aim_plan_budget) and self.aim_plan_budget > 0
                and math.isfinite(self.aim_plan_wait) and self.aim_plan_wait > 0):
            raise ValueError('initial_plan_retry_enabled requires explicit positive '
                             'plan_timeout_sec and plan_wait_sec')
        self.tplan_est = TplanEstimator(
            window=self.aim_cfg.get('tplan_window', 30),
            prior_s=self.aim_cfg.get('tplan_prior_s', 0.65),
            anchor=self.aim_cfg.get('tplan_anchor', 'mean'))
        self.texec_c_s = float(self.aim_cfg.get('texec_c_s', 0.394))
        self.sense_delay_s = float(self.aim_cfg.get('sense_delay_s', 0.15))
        self.reuse_eps_m = float(self.aim_cfg.get('reuse_eps_m', 0.03))
        self.kalman_r = float(self.aim_cfg.get('kalman_r', 0.035 ** 2))
        self.kalman_q = float(self.aim_cfg.get('kalman_q', 0.005))
        self.kalman = {}

        self.aim_model_predict = bool(self.aim_cfg.get('model_predict', True))
        self.model_hist_s = float(self.aim_cfg.get('model_hist_s', MODEL_HIST_S))
        self.model_ho_s = float(self.aim_cfg.get('model_ho_s', 8.0))
        self.model_eps = float(self.aim_cfg.get('model_eps', MODEL_EPS))

        self.replan_pos_m = float(self.aim_cfg.get('replan_pos_m', 0.07))
        self.reuse_guard_enabled = bool(self.aim_cfg.get('reuse_guard_enabled', False))
        prefire_enabled = self.aim_cfg.get('prefire_recheck_enabled', False)
        if not isinstance(prefire_enabled, bool):
            raise ValueError('prefire_recheck_enabled must be a boolean')
        self.prefire_recheck_enabled = prefire_enabled
        observation_only = self.aim_cfg.get('prefire_observation_only_enabled', False)
        if not isinstance(observation_only, bool):
            raise ValueError('prefire_observation_only_enabled must be a boolean')
        self.prefire_observation_only_enabled = observation_only
        visual_refine = self.aim_cfg.get('prefire_visual_refine_enabled', False)
        if not isinstance(visual_refine, bool):
            raise ValueError('prefire_visual_refine_enabled must be a boolean')
        if visual_refine and not observation_only:
            raise ValueError('visual refinement requires prefire source observations')
        self.prefire_visual_refine_enabled = visual_refine
        self.local_servo_tracking_enabled = self.aim_cfg.get('local_servo_tracking_enabled', False)
        self.local_servo_gain = float(self.aim_cfg.get('local_servo_gain', 2.))
        if not isinstance(self.local_servo_tracking_enabled, bool):
            raise ValueError('local_servo_tracking_enabled must be a boolean')
        if self.local_servo_tracking_enabled:
            if (not self.get_parameter('use_sim_time').value or not visual_refine or
                    self.aim_mode != 'predict_replan' or
                    self.aim_cfg.get('local_servo_enabled') is not True or
                    not math.isfinite(self.local_servo_gain) or not 0 < self.local_servo_gain <= 10):
                raise ValueError('local tracking requires explicit simulation ownership, predict_replan and visual gates')
            self.local_twist_pub = self.create_publisher(
                TwistStamped, '/local_servo/delta_twist_cmds', 10)
            self.local_tracking_clients = {name: self.create_client(
                Trigger, '/'+name, callback_group=self.srv_group) for name in (
                    'acquire_local_control', 'release_local_control',
                    'local_control_active',
                    'local_servo/start_servo', 'local_servo/stop_servo')}
        self.prefire_visual_refine_local_enabled = bool(
            self.aim_cfg.get('prefire_visual_refine_local_enabled', False))
        if self.prefire_visual_refine_local_enabled and (
                not visual_refine or not self.get_parameter('use_sim_time').value):
            raise ValueError('local correction requires visual refinement in simulation')
        self.prefire_visual_refine_max_offset_m = float(self.aim_cfg.get(
            'prefire_visual_refine_max_offset_m', self.carry_refine_m))
        if visual_refine and not (math.isfinite(
                self.prefire_visual_refine_max_offset_m) and
                self.prefire_visual_refine_max_offset_m > 0):
            raise ValueError('visual refinement requires a positive finite offset bound')
        self.prefire_observation_wait_s = float(
            self.aim_cfg.get('prefire_observation_wait_s', 0.0))
        if observation_only and (prefire_enabled or
                not self.view_attempt_gate.enabled or
                not math.isfinite(self.prefire_observation_wait_s) or
                self.prefire_observation_wait_s <= 0):
            raise ValueError('prefire observation-only requires an explicit positive wait, '
                             'retry after new view, and no geometry recheck')
        self.source_obs_group = (MutuallyExclusiveCallbackGroup()
                                 if observation_only else None)
        source_topic = ('/pest_exact_observation_source'
                        if self.aim_cfg.get('tcp_hcr_prediction') is not None
                        else '/pest_real_observation_source')
        self.source_obs_sub = (self.create_subscription(
            TransformStamped, source_topic,
            self._on_source_observation, 100,
            callback_group=self.source_obs_group) if observation_only else None)
        self.prefire_recheck_wait_s = float(
            self.aim_cfg.get('prefire_recheck_wait_s', 0.0))
        if self.prefire_recheck_enabled and (
                not math.isfinite(self.prefire_recheck_wait_s) or
                self.prefire_recheck_wait_s <= 0):
            raise ValueError('prefire_recheck_enabled requires an explicit '
                             'positive prefire_recheck_wait_s')
        self.reobserve_window_s = float(
            self.aim_cfg.get('reobserve_window_s', 1.0))
        self.target_width_m = float(self.aim_cfg.get('target_width_m', 0.010))
        self.lateral_coverage_k = float(
            self.aim_cfg.get('lateral_coverage_k', 2.448))
        self.lateral_sigma_m = float(
            self.aim_cfg.get('lateral_sigma_m', math.sqrt(self.kalman_r)))
        cap = self.aim_cfg.get('lateral_replan_cap_m')
        self.lateral_replan_cap_m = None if cap is None else float(cap)
        if (self.lateral_replan_cap_m is not None and
                (not math.isfinite(self.lateral_replan_cap_m)
                 or self.lateral_replan_cap_m <= 0)):
            raise ValueError('lateral_replan_cap_m must be positive and finite')
        _standoff = float(self.laser_cfg['standoff'])
        self.depth_min_m = float(
            self.aim_cfg.get('depth_min_m', _standoff - 0.02))
        self.depth_max_m = float(
            self.aim_cfg.get('depth_max_m', _standoff + 0.02))
        self.reobserve_consecutive = max(
            1, int(self.aim_cfg.get('reobserve_consecutive', 3)))
        self.reobserve_cooldown_s = max(
            0.0, float(self.aim_cfg.get('reobserve_cooldown_s', 0.5)))
        self._last_reobserve_sim = float('-inf')
        self.budget_margin_s = float(self.aim_cfg.get('budget_margin_s', 1.0))
        self.replan_max = int(self.aim_cfg.get('replan_max', 3))
        self.tf_stale_s = float(self.aim_cfg.get('tf_stale_s', 0.5))
        self.geometry_uncertainty_record_only = bool(
            self.aim_cfg.get('geometry_uncertainty_record_only', False))
        if self.local_servo_tracking_enabled and (
                self.lateral_replan_cap_m is None or self.lateral_replan_cap_m > .003 or
                self.reobserve_consecutive != 3 or self.tf_stale_s != .5):
            raise ValueError('local tracking retains cap <=3 mm, three frames and 0.5 s freshness')
        self.local_servo_fire_cap_m = local_fire_cap(
            self.aim_cfg.get('local_servo_fire_cap_m'),
            self.lateral_replan_cap_m if self.lateral_replan_cap_m is not None else .003)
        if self.geometry_uncertainty_record_only and (
                not self.get_parameter('use_sim_time').value or
                self.aim_mode != 'predict_replan' or
                self.lateral_replan_cap_m is None or
                self.lateral_replan_cap_m > .003 or
                self.reobserve_consecutive != 3 or self.tf_stale_s != .5):
            raise ValueError('uncertainty record-only requires simulation, '
                             'predict_replan, cap <= 3 mm, 3 frames and 0.5 s freshness')
        self.arrival_consistency_enabled = self.aim_cfg.get('arrival_consistency_enabled', False)
        if not isinstance(self.arrival_consistency_enabled, bool):
            raise ValueError('arrival_consistency_enabled must be boolean')
        if self.arrival_consistency_enabled and (
                not self.get_parameter('use_sim_time').value or
                self.aim_mode != 'predict_replan' or not self.aim_model_predict or
                not self.predict_plan_retry_enabled or self.lateral_replan_cap_m is None or
                self.lateral_replan_cap_m > .003):
            raise ValueError('arrival consistency requires simulated model prediction, '
                             'bounded prediction retry and cap <=3mm')
        self.arrival_clock_rate = SimWallRate() if self.arrival_consistency_enabled else None
        self.tcp_hcr_state = None
        candidate = self.aim_cfg.get('tcp_hcr_prediction')
        if candidate is not None:
            if (not isinstance(candidate, dict) or not self.arrival_consistency_enabled
                    or not observation_only or self.tf_stale_s != .5
                    or self.reobserve_consecutive != 3):
                raise ValueError('TCP-HCR prediction requires existing arrival and source guards')
            self.tcp_hcr_state = SourceKalmanBank(
                r=self.kalman_r, q=self.kalman_q, fresh_s=self.tf_stale_s,
                min_samples=self.reobserve_consecutive,
                innovation_limit_sq=float(candidate.get('innovation_limit_sq', 'nan')),
                max_horizon_s=float(candidate.get('max_horizon_sim_s', 'nan')))
            self.tcp_hcr_risk_limit = candidate.get('risk_limit_m')
            if self.tcp_hcr_risk_limit is not None:
                self.tcp_hcr_risk_limit = float(self.tcp_hcr_risk_limit)
                if not math.isfinite(self.tcp_hcr_risk_limit) or self.tcp_hcr_risk_limit <= 0:
                    raise ValueError('TCP-HCR risk_limit_m must be finite and positive')
        self.aim_direction_retry_enabled = self.aim_cfg.get('aim_direction_retry_enabled', False)
        if not isinstance(self.aim_direction_retry_enabled, bool):
            raise ValueError('aim_direction_retry_enabled must be boolean')
        if self.aim_direction_retry_enabled and (
                not self.arrival_consistency_enabled or not self.initial_plan_retry_enabled or
                self.aim_mode != 'predict_replan' or
                self.aim_planner != 'RRTConnectkConfigDefault' or
                not self.get_parameter('use_sim_time').value):
            raise ValueError('aim direction retry requires simulated arrival consistency and bounded initial retry')
        self._prediction_aim_turn_rad = 0.

        self.dec_hold_enable = bool(self.aim_cfg.get('decision_hold_enable', True))
        self.fresh_stop_observation_enabled = bool(
            self.aim_cfg.get('fresh_stop_observation_enabled', False))
        self.prediction_readiness_enabled = bool(
            self.aim_cfg.get('prediction_readiness_enabled', False))

        self.prediction_readiness_schedule_enabled = bool(
            self.aim_cfg.get('prediction_readiness_schedule_enabled', False))
        self.prediction_readiness_stop_wait_s = float(
            self.aim_cfg.get('prediction_readiness_stop_wait_s', 0.0))
        if (not math.isfinite(self.prediction_readiness_stop_wait_s) or
                self.prediction_readiness_stop_wait_s < 0):
            raise ValueError('prediction_readiness_stop_wait_s must be finite and nonnegative')
        self.dec_hold_sec = float(self.aim_cfg.get('decision_hold_sec', 4.0))
        _fso = float(self.laser_cfg['standoff'])
        self.dec_hold_standoff = max(
            float(self.aim_cfg.get('decision_hold_standoff', 0.35)),
            _fso + 0.03)

        self.monitor_group = MutuallyExclusiveCallbackGroup()
        self.monitor = {}
        mon_hz = max(1.0, float(self.aim_cfg.get('monitor_hz', 10.0)))
        self.monitor_timer = self.create_timer(
            1.0 / mon_hz, self._monitor_tick,
            callback_group=self.monitor_group)

        self.trial_csv = str(self.aim_cfg.get('trial_csv', ''))
        self.trial_tag = str(self.aim_cfg.get('speed_tag', ''))
        self.trial_rows = []
        self._trial_n = 0
        self._aim_log = None
        self._trial_lock = RLock()
        self._aim_attempt_n = 0
        self._fired_trial_logs = {}

        self._aim_cooldown_streak = int(self.aim_cfg.get(
            'plan_fail_cooldown_streak', 1))
        self._aim_cooldown_wps = int(self.aim_cfg.get(
            'plan_fail_cooldown_wps', 2))
        self._aim_fail_streak = {}
        self._aim_cooldown_until = {}

        self.state_cli = self.create_client(GetEntityState, '/get_entity_state',
                                            callback_group=self.srv_group)

        self._gz_dt = None

        self.state = 'init'
        self._error_logged = False
        self.row_idx = 0
        self.station_idx = 0
        self.plant_idx = 0
        self.view_idx = 0
        self.views = []
        self._reach_mask = []
        self._reach_done_for_plant = False

        self.kill_queue = []
        self.current_kill_pid = None
        self.pending_killed = set()

        self._pass_executed_views_start = 0
        self.pass_kills = 0
        self.total_kills = 0
        self.pass_idx = 0
        self.respawn_detected = False
        self.experiment = None
        self._experiment_init_error = None

        self.T_world_base = None
        self.T_plan_tip = None
        self.T_tip_cam = None

        self._init_experiment_session()
        if self._experiment_init_error:
            self.state = 'error'

        self.timer = self.create_timer(0.5, self._tick,
                                       callback_group=self.timer_group)
        if self.experiment is not None:

            self.deadline_group = MutuallyExclusiveCallbackGroup()
            self.deadline_timer = self.create_timer(
                0.1, self._check_experiment_deadline,
                callback_group=self.deadline_group,
                clock=Clock(clock_type=ClockType.STEADY_TIME))
        if self.arrival_consistency_enabled:
            self.arrival_clock_group = MutuallyExclusiveCallbackGroup()
            self.arrival_clock_timer = self.create_timer(
                .05, self._sample_arrival_clock, callback_group=self.arrival_clock_group,
                clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _on_tf(self, msg: TFMessage):
        now = self.get_clock().now()
        t_sim = now.nanoseconds * 1e-9

        wall_now = time.monotonic()
        for t in msg.transforms:
            cid = t.child_frame_id
            if not cid.startswith(self.pest_prefix):
                continue
            try:
                pid = int(cid[len(self.pest_prefix):])
            except ValueError:
                continue
            self.active_pests[pid] = (t.transform.translation.x,
                                      t.transform.translation.y,
                                      t.transform.translation.z)
            self.active_pest_time[pid] = now

            if self.aim_mode != 'current':
                kf = self.kalman.get(pid)
                if kf is None:
                    kf = PestMotionKalman(self.kalman_r, self.kalman_q)
                    self.kalman[pid] = kf
                kf.update(t_sim, self.active_pests[pid], wall=wall_now)

    def _on_joint_states(self, msg: JointState):
        now = self.get_clock().now().nanoseconds
        self._inspection_feedback.update(msg, now)
        sample = self._inspection_feedback.latest(now)
        self.arm_joints = list(sample) if sample is not None else None

    def _fresh_arm(self):
        return self._inspection_feedback.latest(self.get_clock().now().nanoseconds)

    def _on_model_states(self, msg: ModelStates):

        self._model_states = (list(msg.name), list(msg.pose), list(msg.twist))
        self._ms_n += 1

        names = self._model_states[0]
        i = self._tip_idx

        if i < 0 or i >= len(names) or names[i] != 'ur5e_gripper':
            try:
                i = names.index('ur5e_gripper')
            except ValueError:
                return
            self._tip_idx = i
        try:
            q = msg.pose[i].orientation
            tw = msg.twist[i].angular
        except (IndexError, AttributeError):
            return
        w, x, y, z = q.w, q.x, q.y, q.z
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
        ep = time.time()
        self._tip_hist.append((ep, math.degrees(roll), math.degrees(pitch),
                               tw.x, tw.y, tw.z))

        cut = ep - TIP_KEEP_S
        while self._tip_hist and self._tip_hist[0][0] < cut:
            self._tip_hist.popleft()

    def _base_tipped(self, thr_deg=25.0):
        '底座是否侧翻/严重倾斜（用 gazebo 模型真值，TF/odom 看不到）。'
        if not self._tip_hist:
            return False
        now_ep, r_d, p_d = self._tip_hist[-1][0], self._tip_hist[-1][1], self._tip_hist[-1][2]
        if not (abs(r_d) > thr_deg or abs(p_d) > thr_deg):

            self._tip_warned = False
            return False
        if time.time() - now_ep > TIP_STALE_S:
            return False

        cut = now_ep - TIP_CONFIRM_S
        if self._tip_hist[0][0] > cut:

            return False
        win = [h for h in self._tip_hist if h[0] >= cut]
        nfr = len(win)
        if nfr < TIP_CONFIRM_N:
            return False

        n_over = sum(1 for h in win
                     if abs(h[1]) > thr_deg or abs(h[2]) > thr_deg)
        if n_over < nfr:
            self._tip_warned = False
            return False
        ws = [(h[3], h[4], h[5]) for h in win]
        held = now_ep - win[0][0]
        if not self._tip_omega_consistent(ws):

            if not self._tip_warned:
                self._tip_warned = True
                om = self._tip_mean_omega(ws)
                self.get_logger().warn(
                    f'BASE TILT unconfirmed: roll={r_d:.0f}deg pitch={p_d:.0f}deg '
                    f'held={held:.1f}s n={nfr} |omega|={om:.2f}rad/s but not '
                    f'coherent; not treating as tipped')
            return False
        if not self._tip_logged:
            self._tip_logged = True
            om = self._tip_mean_omega(ws)
            self.get_logger().error(
                f'BASE TIPPED: roll={r_d:.0f}deg pitch={p_d:.0f}deg '
                f'(thr {thr_deg:.0f}; confirmed {nfr} frames/{held:.1f}s, '
                f'|omega|={om:.2f}rad/s coherent); stopping before #12 runaway')
        return True

    def _tip_omega_consistent(self, ws):
        '窗口内各帧角速度是否**同向**（相邻点积 >0）。'
        v = [w for w in ws
             if math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
             >= TIP_OMEGA_FLOOR]
        if len(v) < 2:
            return True
        return all(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] > 0.0
                   for a, b in zip(v, v[1:]))

    def _tip_mean_omega(self, ws):
        """窗口内 |ω| 均值（仅取证日志用）。"""
        if not ws:
            return 0.0
        return sum(math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
                   for w in ws) / len(ws)

    def _gz_base_xy(self):
        """底座世界系平面位置（gazebo 真值，TF/odom 不可见时仍可靠）。
        返回 (x, y) 或 None（无缓存/模型不存在）。"""
        if self._model_states is None:
            return None
        names, poses = self._model_states[0], self._model_states[1]
        try:
            i = names.index('ur5e_gripper')
        except ValueError:
            return None
        p = poses[i].position
        return (p.x, p.y)

    def _prune_pests(self):
        now = self.get_clock().now()
        stale = [pid for pid, t in self.active_pest_time.items()
                 if (now - t).nanoseconds * 1e-9 > self.active_timeout]
        for pid in stale:
            self.active_pests.pop(pid, None)
            self.active_pest_time.pop(pid, None)
            self.last_real_obs_time.pop(pid, None)
            self.real_obs_frames.pop(pid, None)
            self.prefire_observations.pop(pid, None)
            getattr(self, 'prefire_source_frames', {}).pop(pid, None)
            getattr(self, 'prefire_source_positions', {}).pop(pid, None)
            self.last_real_obs_pos.pop(pid, None)
            self.lock_observations.pop(pid, None)
            self._dec_hold_tried_epoch.pop(pid, None)
            self.kalman.pop(pid, None)
            candidate = getattr(self, 'tcp_hcr_state', None)
            if candidate is not None:
                candidate.discard(pid)

    def _on_killed(self, msg: Int32):
        counted_for_experiment = True
        if msg.data in self.pending_killed:
            self.get_logger().info(f'pest{msg.data} killed')

        self._record_confirmed_trial(msg.data)
        self.pending_killed.discard(msg.data)
        if self.experiment is not None:
            counted_for_experiment = (
                msg.data in self.experiment.initial_target_ids
                and msg.data not in self.experiment.deleted_target_ids
                and not self.experiment.terminal)
            self.experiment.confirm_deleted(msg.data)
            if self._experiment_terminal():
                self.state = 'done'
        if counted_for_experiment:
            self.pass_kills += 1
            self.total_kills += 1

        self.active_pests.pop(msg.data, None)
        self.active_pest_time.pop(msg.data, None)
        self.last_real_obs_time.pop(msg.data, None)
        self.real_obs_frames.pop(msg.data, None)
        self.prefire_observations.pop(msg.data, None)
        getattr(self, 'prefire_source_frames', {}).pop(msg.data, None)
        getattr(self, 'prefire_source_positions', {}).pop(msg.data, None)
        self.last_real_obs_pos.pop(msg.data, None)
        self.lock_observations.pop(msg.data, None)
        self._dec_hold_tried_epoch.pop(msg.data, None)
        self.kalman.pop(msg.data, None)
        candidate = getattr(self, 'tcp_hcr_state', None)
        if candidate is not None:
            candidate.discard(msg.data)

    def _record_confirmed_trial(self, pid):
        with self._trial_lock:
            candidates = self._fired_trial_logs.pop(pid, [])
            active = self._aim_log
            if (len(candidates) <= 1 and pid in self.pending_killed and
                    active is not None and active.get('pid') == pid and
                    not active.get('_ended', False)):
                active['confirmed_delete_sim_s'] = self._sim_t()
                self._end_aim_once(active, 'killed', killed=True)
                return
            if not candidates:
                return
            if len(candidates) == 1:
                row = dict(candidates[0])
                row['prior_outcome'] = row.get('outcome')
                association = 'single_fired_attempt'
            else:

                row = dict(pid=pid, mode=self.aim_mode)
                association = 'ambiguous_fired_attempts'
            row.update(outcome='killed', killed=True, record_kind='delete_confirmation',
                       confirmation_association=association,
                       confirmation_candidate_count=len(candidates),
                       confirmed_delete_sim_s=self._sim_t())
            self._append_trial_row(row)
            if active is not None and any(active is item for item in candidates):
                active['_ended'] = True
                self._aim_log = None

    def _on_pest_seen(self, msg: Int32):
        'Fix B #147：/pest_seen 只由 det_tf 真实观测广播发出（bound spawn/'
        now = self.get_clock().now()
        self.last_real_obs_time[msg.data] = now
        frames = self.real_obs_frames.setdefault(msg.data, deque(maxlen=32))
        if not frames or now.nanoseconds > frames[-1]:
            frames.append(now.nanoseconds)
        p = self.active_pests.get(msg.data)
        self.last_real_obs_pos[msg.data] = (
            np.array(p) if p is not None else None)
        if getattr(self, 'prefire_recheck_enabled', False) and p is not None:
            history = self.prefire_observations.get(msg.data, ())
            if not history or now.nanoseconds > history[-1][0]:
                self.prefire_observations[msg.data] = (
                    history + ((now.nanoseconds,
                                tuple(float(v) for v in p)),))[-16:]
        if self.lock_gate_enabled and p is not None:
            now = self.get_clock().now().nanoseconds * 1e-9
            cutoff = now - self.lock_gate['window_s']
            history = self.lock_observations.get(msg.data, ())
            self.lock_observations[msg.data] = tuple(
                (t, xyz) for t, xyz in history if cutoff <= t <= now
            ) + ((now, tuple(float(v) for v in p)),)

    def _on_source_observation(self, msg: TransformStamped):
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('source_receive', lambda: dict(source_stamp=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec, frame=msg.header.frame_id, child=msg.child_frame_id))
        self.source_obs_received_total = getattr(self, 'source_obs_received_total', 0) + 1
        if msg.header.frame_id != 'world' or not msg.child_frame_id.startswith('pest'):
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('source_reject', lambda: dict(reason='invalid_frame', source_stamp=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec))
            return
        suffix = msg.child_frame_id[4:]
        if not suffix.isdecimal():
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('source_reject', lambda: dict(reason='invalid_target_suffix', source_stamp=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec))
            return
        stamp = msg.header.stamp
        source_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if source_ns <= 0:
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('source_reject', lambda: dict(reason='nonpositive_stamp', source_stamp=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec))
            return
        frames = self.prefire_source_frames.setdefault(int(suffix), deque(maxlen=32))
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('source_queue_before', lambda: dict(source_stamp=source_ns, target=int(suffix), frames=list(frames), duplicate=source_ns in frames, eviction_expected=len(frames)==frames.maxlen and source_ns not in frames))
        if source_ns not in frames:
            frames.append(source_ns)
            self.source_obs_accepted_total = getattr(
                self, 'source_obs_accepted_total', 0) + 1
            point = (msg.transform.translation.x, msg.transform.translation.y,
                     msg.transform.translation.z)
            if all(math.isfinite(value) for value in point):
                positions = self.prefire_source_positions.setdefault(
                    int(suffix), deque(maxlen=32))
                positions.append((source_ns, point))
                candidate = getattr(self, 'tcp_hcr_state', None)
                if candidate is not None:
                    clock = self.arrival_clock_rate.snapshot(time.monotonic())
                    receipt_ns = self.tf_receiver.node.get_clock().now().nanoseconds
                    candidate.observe(int(suffix), source_ns, receipt_ns, point, clock['epoch'])
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('source_queue_after', lambda: dict(source_stamp=source_ns, target=int(suffix), frames=list(frames), position_stamps=[v[0] for v in self.prefire_source_positions.get(int(suffix),())], accepted_total=self.source_obs_accepted_total))

    def _on_respawned(self, msg: Int32):
        """laser_kill_node 全灭重生信号：存活集合清空才触发 = 所有害虫都死过
        一遍 = "消杀完毕"。置标志，当前趟结束即判 done。"""
        if not self.respawn_detected:
            self.get_logger().info(
                f'pest{msg.data} respawned: all pests were killed at least once '
                f'-> disinfection complete, patrol will finish this pass and '
                f'stop')
        if self.experiment is not None:
            self.experiment.notify_respawn(msg.data)
            if self._experiment_terminal():
                self.state = 'done'
        self.real_obs_frames.pop(msg.data, None)
        self.prefire_observations.pop(msg.data, None)
        getattr(self, 'prefire_source_frames', {}).pop(msg.data, None)
        getattr(self, 'prefire_source_positions', {}).pop(msg.data, None)
        candidate = getattr(self, 'tcp_hcr_state', None)
        if candidate is not None:
            candidate.discard(msg.data)
        self.respawn_detected = True

    def destroy_node(self):
        self.tf_receiver.close()
        return super().destroy_node()

    def _lookup(self, target, source, timeout=0.5, stamp_ns=None):
        stamp = (rclpy.time.Time() if stamp_ns is None
                 else rclpy.time.Time(nanoseconds=int(stamp_ns)))
        return self.tf_buffer.lookup_transform(
            target, source, stamp, Duration(seconds=timeout))

    def _cur_base_xyz(self):
        ts = self._lookup('world', 'base_footprint')
        return (ts.transform.translation.x,
                ts.transform.translation.y)

    def _pass_yaw(self, row):
        """行内扫描方向：plant_ids 升序 = 向东扫 (yaw 0)，降序 = 向西扫 (yaw π)。
        到位后朝行进方向，避免每株之间来回 180° 原地掉头。"""
        if 'yaw' in row:
            yaw = float(row['yaw'])
            if not math.isfinite(yaw):
                raise ValueError('station yaw must be finite')
            return yaw
        ids = row['plant_ids']
        return 0.0 if ids[0] < ids[-1] else math.pi

    def _station_pose_ok(self):
        """Arrival tolerance is not a measurement of rest."""
        goal = getattr(self, '_inspection_station', None)
        if goal is None:
            return True
        x, y, yaw, eps = goal
        frame = self.cfg['base']['base_footprint']
        try:
            deadline = time.monotonic() + .5
            while not self._work_stopped():
                tf = self._lookup('world', frame, timeout=.1)
                st = tf.header.stamp
                stamp = st.sec*1_000_000_000 + st.nanosec
                age = (self.get_clock().now().nanoseconds-stamp)*1e-9
                if stamp > 0 and -.01 <= age <= .1:
                    break
                if time.monotonic() >= deadline:
                    self.get_logger().error(f'Stale station TF: age={age:.4f}s')
                    return False
                time.sleep(.01)
            else:
                return False
            q = tf.transform.rotation
            p = tf.transform.translation
            norm = sum(a*a for a in (q.w,q.x,q.y,q.z))
            angle = math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
            return (tf.header.frame_id == 'world' and tf.child_frame_id == frame
                    and stamp > 0 and -.01 <= age <= .1 and abs(norm-1.) <= 1e-6
                    and math.isfinite(p.z) and math.hypot(x-p.x,y-p.y) <= eps
                    and abs(math.remainder(yaw-angle, math.tau)) <= .08
                    and not self._work_stopped())
        except (TransformException, ValueError, TypeError, AttributeError):
            return False

    def _confirm_inspection_station(self):
        """Use the existing base stability definition for world-frame arrivals too."""
        try:
            if not self._station_pose_ok():
                return False
            stable = self._wait_stable_scene_base()
            self.get_logger().info('INSPECTION_BASE_STABILITY ' + json.dumps(stable))
            return stable['ready'] and self._station_pose_ok()
        except RuntimeError:
            return False

    def _drive_command(self, command):
        """Recheck after blocking TF reads and serialize publication with termination."""
        with self._drive_lock:
            if not self._work_stopped() and self.state != 'error':
                if self.experiment is None:
                    self.cmd_vel_pub.publish(command)
                    return True
                if self.experiment.dispatch_while_running(
                        lambda: self.cmd_vel_pub.publish(command)):
                    return True
            self.cmd_vel_pub.publish(Twist())
            return False

    def _drive_open_loop(self, dist):
        """沿 +x 开环走 dist 米（正=向前，负=向后）。"""
        if not self.drive_enabled:
            return
        v = self.base_speed
        sign = 1.0 if dist >= 0 else -1.0
        sim_dur = abs(dist) / v
        twist = Twist()
        twist.linear.x = sign * v
        t0 = self.get_clock().now()
        self.get_logger().info(
            f'drive {dist:+.3f}m @ {v:.2f}m/s (sim {sim_dur:.2f}s)')
        while (self.get_clock().now() - t0) < Duration(seconds=sim_dur):
            if self._work_stopped():
                break
            if not self._drive_command(twist):
                return False
            time.sleep(0.02)
        self.cmd_vel_pub.publish(Twist())
        time.sleep(float(self.cfg['base']['settle_sec']))

    CORR_X = -0.2

    def _drive_to(self, wx, wy, wyaw=0.0, eps=0.03):
        '闭环导航：每段 legs 先原地转向对准朝向→直线行驶，到位后回正 wyaw。'
        self._inspection_station = None
        if not self.drive_enabled:
            return True
        cx, cy = self._cur_base_xyz()
        if abs(wy - cy) > 0.05:
            legs = [(self.CORR_X, cy), (self.CORR_X, wy), (wx, wy)]
        else:
            legs = [(wx, wy)]
        for lx, ly in legs:
            if not self._drive_leg(lx, ly, eps=eps):
                return False

        for attempt in range(3):
            if not self._rotate_to(wyaw, eps=0.08):
                return False
            try:
                ts = self._lookup('world', self.cfg['base']['base_footprint'])
            except TransformException:
                self.cmd_vel_pub.publish(Twist())
                self.get_logger().error('station arrival: final pose unavailable')
                return False
            p, q = ts.transform.translation, ts.transform.rotation
            distance = math.hypot(wx - p.x, wy - p.y)
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                             1 - 2 * (q.y * q.y + q.z * q.z))
            heading_error = abs(_wrap(wyaw - yaw))
            self.get_logger().info(
                f'station_arrival target=({wx:.3f},{wy:.3f},{wyaw:.3f}) '
                f'actual=({p.x:.3f},{p.y:.3f},{yaw:.3f}) '
                f'position_error_m={distance:.4f} yaw_error_rad={heading_error:.4f} '
                f'attempt={attempt + 1}')
            if distance <= eps and heading_error <= 0.08:
                self.cmd_vel_pub.publish(Twist())
                self._inspection_station = (wx, wy, wyaw, eps)
                if getattr(self, 'world_frame_planning', False):
                    return self._confirm_inspection_station()
                return True
            if attempt == 2:
                break

            sx = wx - 0.5 * math.cos(wyaw)
            sy = wy - 0.5 * math.sin(wyaw)
            if (not self._drive_leg(sx, sy, eps=eps)
                    or not self._drive_leg(wx, wy, eps=eps)):
                return False
        self.cmd_vel_pub.publish(Twist())
        self.get_logger().error('station arrival: terminal pose did not converge')
        return False

    def _drive_leg(self, wx, wy, eps=0.04, *, progress=None):
        """单段：phase1 原地转向对向 (wx,wy) → phase2 直线行驶（小角度修正）。
        转向纯 angular.z（0.6 rad/s 命令，实测 ~0.3 实际），避免弧漂移。"""
        max_v, max_w = 0.15, 0.6
        bf = self.cfg['base']['base_footprint']
        best_heading = float('inf')
        turn_stall = 0

        for _ in range(4000):
            if self._work_stopped():
                self.cmd_vel_pub.publish(Twist())
                return False
            try:
                ts = self._lookup('world', bf)
            except TransformException:
                self.cmd_vel_pub.publish(Twist())
                if progress is not None:
                    self.get_logger().error('drive_leg: base transform unavailable')
                    return False
                time.sleep(0.1)
                continue
            bx = ts.transform.translation.x
            by = ts.transform.translation.y

            if abs(bx) > 10.0 or abs(by) > 10.0:
                self.cmd_vel_pub.publish(Twist())
                self.get_logger().error(
                    f'drive_leg phase1: base at ({bx:.2f},{by:.2f}) outside '
                    f'greenhouse bounds; aborting (physics fling)')
                return False
            q = ts.transform.rotation
            cur_yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                                 1 - 2 * (q.y * q.y + q.z * q.z))
            dx, dy = wx - bx, wy - by
            ang = _wrap(math.atan2(dy, dx) - cur_yaw)
            if progress is not None:
                try:
                    progress.observe(ts, math.hypot(dx, dy), ang, time.monotonic(), turning=True)
                except ValueError as exc:
                    self.cmd_vel_pub.publish(Twist())
                    self.get_logger().error(f'drive_leg: {exc}')
                    return False
            if math.hypot(dx, dy) < eps:
                self.cmd_vel_pub.publish(Twist())
                return True
            if abs(ang) < 0.15:
                break
            if abs(ang) < best_heading - 0.02:
                best_heading, turn_stall = abs(ang), 0
            else:
                turn_stall += 1
            if turn_stall >= 500:
                self.cmd_vel_pub.publish(Twist())
                self.get_logger().error('drive_leg phase1: heading stalled')
                return False
            t = Twist()
            t.angular.z = max(-max_w, min(max_w, ang * 2.0))
            if not self._drive_command(t):
                return False
            time.sleep(0.02)
        else:
            self.cmd_vel_pub.publish(Twist())
            self.get_logger().error('drive_leg phase1: heading did not converge')
            return False

        best_dist = float('inf')
        stall = 0
        it = 0
        best_heading = float('inf')
        turn_stall = 0
        for _ in range(8000):
            if self._work_stopped():
                self.cmd_vel_pub.publish(Twist())
                return False
            try:
                ts = self._lookup('world', bf)
            except TransformException:
                self.cmd_vel_pub.publish(Twist())
                if progress is not None:
                    self.get_logger().error('drive_leg: base transform unavailable')
                    return False
                time.sleep(0.1)
                continue
            bx = ts.transform.translation.x
            by = ts.transform.translation.y

            if abs(bx) > 10.0 or abs(by) > 10.0:
                self.cmd_vel_pub.publish(Twist())
                self.get_logger().error(
                    f'drive_leg: base at ({bx:.2f},{by:.2f}) outside '
                    f'greenhouse bounds (|x|,|y|<=10); aborting (physics '
                    f'fling / odom divergence)')
                return False

            if (it % 40) == 0 and self._base_tipped():
                self.cmd_vel_pub.publish(Twist())
                return False
            q = ts.transform.rotation
            cur_yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                                 1 - 2 * (q.y * q.y + q.z * q.z))
            dx, dy = wx - bx, wy - by
            dist = math.hypot(dx, dy)
            head = math.atan2(dy, dx)
            herr = _wrap(head - cur_yaw)
            fresh = True
            if progress is not None:
                try:
                    fresh = progress.observe(ts, dist, herr, time.monotonic())
                except ValueError as exc:
                    self.cmd_vel_pub.publish(Twist())
                    self.get_logger().error(f'drive_leg: {exc}')
                    return False
            if dist < eps:
                self.cmd_vel_pub.publish(Twist())
                return True
            if dist < best_dist - 0.02:
                best_dist = dist
                stall = 0
            elif fresh:

                stall += 1
            it += 1
            if dist > best_dist + 0.4:
                self.cmd_vel_pub.publish(Twist())
                self.get_logger().error('drive_leg: diverged during heading correction')
                return False
            if abs(herr) > 0.35:
                if abs(herr) < best_heading - 0.02:
                    best_heading, turn_stall = abs(herr), 0
                else:
                    turn_stall += 1
                if turn_stall >= 500:
                    self.cmd_vel_pub.publish(Twist())
                    self.get_logger().error('drive_leg phase2: heading stalled')
                    return False
                t = Twist()
                t.angular.z = max(-max_w, min(max_w, herr * 2.0))
                if not self._drive_command(t):
                    return False
                stall = 0
                time.sleep(0.02)
                continue
            best_heading, turn_stall = float('inf'), 0
            if stall > 150:
                self.cmd_vel_pub.publish(Twist())
                self.get_logger().warn(
                    f'drive_leg STALLED at dist {dist:.2f} '
                    f'({bx:.2f},{by:.2f}); abort')
                return False
            t = Twist()
            t.linear.x = min(max_v, dist * 0.5)
            t.angular.z = max(-0.35, min(0.35, herr * 1.5))
            if not self._drive_command(t):
                return False
            if it % 500 == 0:
                self.get_logger().info(
                    f'drive_leg {it}: at ({bx:.2f},{by:.2f}) yaw {cur_yaw:.2f} '
                    f'dist {dist:.2f} head {head:.2f}')
            time.sleep(0.02)
        self.cmd_vel_pub.publish(Twist())
        self.get_logger().error(
            f'drive_leg: 8000-iter cap exhausted at ({bx:.2f},{by:.2f})')
        return False

    def _rotate_to(self, yaw, eps=0.08):
        """原地转向到绝对朝向 yaw。"""
        max_w = 0.6
        bf = self.cfg['base']['base_footprint']
        best_heading = float('inf')
        turn_stall = 0
        for _ in range(4000):
            if self._work_stopped():
                self.cmd_vel_pub.publish(Twist())
                return False
            try:
                ts = self._lookup('world', bf)
            except TransformException:
                self.cmd_vel_pub.publish(Twist())
                time.sleep(0.1)
                continue
            q = ts.transform.rotation
            cur_yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                                 1 - 2 * (q.y * q.y + q.z * q.z))
            err = _wrap(yaw - cur_yaw)
            if abs(err) < eps:
                self.cmd_vel_pub.publish(Twist())
                return True
            if abs(err) < best_heading - 0.02:
                best_heading, turn_stall = abs(err), 0
            else:
                turn_stall += 1
            if turn_stall >= 500:
                self.cmd_vel_pub.publish(Twist())
                self.get_logger().error('rotate_to: heading stalled')
                return False
            t = Twist()
            t.angular.z = max(-max_w, min(max_w, err * 2.0))
            if not self._drive_command(t):
                return False
            time.sleep(0.02)
        self.cmd_vel_pub.publish(Twist())
        self.get_logger().error('rotate_to: heading did not converge')
        return False

    def _update_base_and_scene(self):
        """挪车后刷新：螺旋 az0 用的 world->base_link 变换 + 植株球障碍。"""
        if getattr(self, 'scene_sync_enabled', False):
            return self._sync_scene_coordinates()
        self.T_world_base = tf_to_matrix(self._lookup('world', 'base_link'))
        self._apply_obstacles()
        return True

    def _sync_scene_coordinates(self):
        """Commit an aiming transform only after complete scene readback succeeds."""
        future = None
        try:
            if not self.scene_sync_cli.service_is_ready():
                raise RuntimeError('synchronization service unavailable')
            deadline = time.monotonic() + 3.0
            self._settle_timed_out_plan(deadline)
            while not self._motion_trigger(self.motion_stopped_cli):
                if time.monotonic() >= deadline:
                    raise RuntimeError('motion not confirmed physically stopped')
                time.sleep(.05)
            if not getattr(self,'world_frame_planning',False):
                stability = self._wait_stable_scene_base()
                self.get_logger().info('SCENE_BASE_STABILITY ' + json.dumps(stability))
                if not stability['ready']:
                    raise RuntimeError(stability['reason'])
            snapshot = self._lookup('world', 'base_link', timeout=.1)
            candidate = tf_to_matrix(snapshot)
            request = SyncCollisionWorld.Request()
            request.world_from_base = snapshot
            request.expected_generation = self._scene_generation

            ground_center = (candidate[0,3],candidate[1,3],-.025)
            if getattr(self,'world_frame_planning',False):
                if not hasattr(self,'_world_ground_center'):
                    self._world_ground_center = ground_center
                ground_center = self._world_ground_center
            objects = [self._cyl_obj('soil_ground', .05, 4.,ground_center)]
            for plant in self.cfg['plants']:
                objects.append(self._sph_obj(f'plant_{plant["id"]}', plant['radius'],
                                            (plant['x'], plant['y'], plant['z'])))
            for box in self.cfg.get('scene_boxes', []):
                objects.append(self._box_obj('scene_box_' + str(box['id']),
                    (box['sx'], box['sy'], box['sz']), (box['x'], box['y'], box['z'])))
            for obj in objects:
                obj.header.frame_id = 'world'
                obj.pose.orientation.w = 1.
            request.proxies = objects
            stamp = snapshot.header.stamp
            snapshot_ns = stamp.sec*1_000_000_000 + stamp.nanosec
            self.get_logger().info('SCENE_SYNC_REQUEST ' + json.dumps(dict(
                generation=self._scene_generation, snapshot_ns=snapshot_ns,
                sim_ns=self.get_clock().now().nanoseconds)))
            future = self.scene_sync_cli.call_async(request)
            deadline = time.monotonic() + 30.
            while not future.done() and time.monotonic() < deadline:
                time.sleep(.01)
            if not future.done():
                self.scene_sync_cli.remove_pending_request(future)
                future.cancel()
                raise RuntimeError('synchronization timeout; scene state uncertain')
            response = future.result()
            if not response or not response.success or response.generation <= self._scene_generation:
                raise RuntimeError(response.message if response else 'empty synchronization response')
            if getattr(self,'world_frame_planning',False):
                if response.planning_frame != 'world':
                    raise RuntimeError('world planning mode not active on backend')
                confirmed, confirmation = self._confirm_world_snapshot(response.world_from_base)
                candidate = tf_to_matrix(confirmed)
                self.get_logger().info('WORLD_SNAPSHOT_CONFIRMED ' + json.dumps(confirmation))
            else:
                latest = tf_to_matrix(self._lookup('world', 'base_link', timeout=.1))
                if (np.linalg.norm(latest[:3, 3] - candidate[:3, 3]) > 1e-4 or
                        np.linalg.norm(latest[:3, :3] - candidate[:3, :3]) > 1e-4):
                    raise RuntimeError('base moved during scene readback; cache not committed')
            self.T_world_base = candidate
            self._scene_generation = int(response.generation)
            self.get_logger().info('SCENE_COORDINATES_COMMITTED ' + json.dumps(dict(
                generation=self._scene_generation, object_count=response.object_count,
                elapsed_s=response.elapsed_s, world_from_base=candidate.tolist(),
                sim_s=self._sim_t() if hasattr(self,'_sim_t') else None,
                planning_frame=getattr(response,'planning_frame',None),
                moved_objects=getattr(response,'moved_objects',None))))
            return True
        except Exception as error:
            invalidate = getattr(self, 'scene_invalidate_cli', None)
            if invalidate is not None and invalidate.service_is_ready():
                invalidate.call_async(Trigger.Request())
            self._halt_motion('scene_coordinate_sync: ' + str(error))
            return False

    def _wait_stable_scene_base(self):
        def read():
            if self._work_stopped() or self._check_experiment_deadline():
                raise RuntimeError('terminated during base stability wait')
            if getattr(self, '_inspection_station', None) is not None:
                self.cmd_vel_pub.publish(Twist())
                if not self._station_pose_ok():
                    raise RuntimeError('station left while waiting for rest')
            try:
                snapshot = self._lookup('world', 'base_link', timeout=.05)
                stamp = snapshot.header.stamp
                return stamp.sec*1_000_000_000+stamp.nanosec, tf_to_matrix(snapshot)
            except TransformException:
                return None
        return wait_base_stable(read)

    def _world_tf_matrix(self, snapshot):
        """Validate a complete dynamic TF before replacing a world-mode cache."""
        if snapshot.header.frame_id != 'world' or snapshot.child_frame_id != 'base_link':
            raise TransformException('world/base transform frame invalid')
        stamp = snapshot.header.stamp
        q = snapshot.transform.rotation
        norm_squared = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w
        if (stamp.sec*1_000_000_000+stamp.nanosec <= 0 or
                not np.isfinite(norm_squared) or abs(norm_squared-1.) > 1e-6):
            raise TransformException('world/base transform stamp or quaternion invalid')
        matrix = tf_to_matrix(snapshot)
        if not np.isfinite(matrix).all():
            raise TransformException('world/base transform geometry invalid')
        return matrix

    def _confirm_world_snapshot(self, snapshot):
        """Compare the same TF instant; a floating base need not remain fixed."""
        stamp = snapshot.header.stamp
        server_ns = stamp.sec*1_000_000_000 + stamp.nanosec
        server_matrix = self._world_tf_matrix(snapshot)
        started = previous = time.monotonic()
        while True:
            if self._check_experiment_deadline():
                raise RuntimeError('experiment terminal during world snapshot confirmation')
            before = time.monotonic()
            if before < previous or before-started >= 3.:
                raise RuntimeError('same-time world snapshot confirmation timed out')
            try:
                same = self._lookup('world','base_link',timeout=.05,stamp_ns=server_ns)
                latest = self._lookup('world','base_link',timeout=.05)
            except TransformException:
                time.sleep(.01)
                previous = before
                continue
            same_stamp, latest_stamp = same.header.stamp, latest.header.stamp
            same_ns = same_stamp.sec*1_000_000_000 + same_stamp.nanosec
            latest_ns = latest_stamp.sec*1_000_000_000 + latest_stamp.nanosec
            same_matrix = self._world_tf_matrix(same)
            self._world_tf_matrix(latest)
            if same_ns != server_ns:
                raise RuntimeError('invalid same-time world snapshot')
            delta = float(np.linalg.norm(same_matrix[:3,3]-server_matrix[:3,3]))
            angle = float(np.linalg.norm(same_matrix[:3,:3]-server_matrix[:3,:3]))
            if delta > 1e-4 or angle > 1e-4:
                raise RuntimeError('same-time server/client TF snapshot geometry mismatch')
            now_ns = self.tf_receiver.node.get_clock().now().nanoseconds
            age = (now_ns-latest_ns)*1e-9
            after = time.monotonic()
            if after < before or after-started >= 3.:
                raise RuntimeError('same-time world snapshot confirmation timed out')
            if latest_ns >= server_ns and -.01 <= age <= .1:
                return latest, dict(server_stamp_ns=server_ns,latest_stamp_ns=latest_ns,
                    latest_age_s=age,same_time_translation_m=delta,same_time_rotation=angle,
                    commit_source='client_latest_tf')
            previous = after
            time.sleep(.01)

    def _base_for_conversion(self):
        if getattr(self,'world_frame_planning',False):
            if self._scene_generation <= 0:
                raise TransformException('world planning scene has not been verified')
            started = previous = time.monotonic()
            samples, last_age = 0, None
            while True:
                if self._check_experiment_deadline():
                    raise TransformException('experiment terminal during world/base conversion')
                before = time.monotonic()
                if before < previous or before-started >= 3.:
                    raise TransformException('world/base conversion freshness timeout; age='+str(last_age))
                try:
                    snapshot = self._lookup('world','base_link',timeout=.05)
                except TransformException:
                    previous = before
                    time.sleep(.01)
                    continue
                candidate = self._world_tf_matrix(snapshot)
                stamp = snapshot.header.stamp
                last_age = (self.tf_receiver.node.get_clock().now().nanoseconds -
                            (stamp.sec*1_000_000_000+stamp.nanosec))*1e-9
                samples += 1
                after = time.monotonic()
                if after < before or after-started >= 3.:
                    raise TransformException('world/base conversion freshness timeout; age='+str(last_age))
                if -.01 <= last_age <= .1:
                    self.T_world_base = candidate
                    if samples > 1:
                        self.get_logger().info('WORLD_CONVERSION_TF_READY ' + json.dumps(dict(
                            samples=samples,wait_s=after-started,age_s=last_age)))
                    break
                previous = after
                time.sleep(.01)
        return self.T_world_base

    def _apply_obstacles(self):
        if getattr(self, 'scene_sync_enabled', False):
            return self._sync_scene_coordinates()
        if not self.scene_cli.service_is_ready():
            self.get_logger().warn('/apply_planning_scene not ready; skip obstacles')
            return
        try:
            T_base_world = np.linalg.inv(self.T_world_base)
        except Exception:
            return
        scene = PlanningScene()
        scene.is_diff = True
        world = PlanningSceneWorld()

        base_z_world = self.T_world_base[2, 3]
        ground = self._cyl_obj(
            'soil_ground', 0.05, 4.0,
            (0.0, 0.0, -base_z_world - 0.025))
        world.collision_objects.append(ground)

        for p in self.cfg['plants']:
            wp = np.array([p['x'], p['y'], p['z'], 1.0])
            bp = T_base_world @ wp
            obj = self._sph_obj(
                f'plant_{p["id"]}', p['radius'],
                (bp[0], bp[1], bp[2]))
            world.collision_objects.append(obj)

        for b in self.cfg.get('scene_boxes', []):
            wp = np.array([b['x'], b['y'], b['z'], 1.0])
            bp = T_base_world @ wp
            wobj = self._box_obj(
                'scene_box_' + str(b['id']),
                (b['sx'], b['sy'], b['sz']),
                (bp[0], bp[1], bp[2]))
            world.collision_objects.append(wobj)
        scene.world = world
        req = ApplyPlanningScene.Request()
        req.scene = scene
        self.scene_cli.call_async(req)
        self.get_logger().info(
            f'applied {len(self.cfg["plants"])} plant + ground obstacles '
            f'(base_link frame)')

    @staticmethod
    def _cyl_obj(name, height, radius, xyz):
        obj = CollisionObject()
        obj.id = name
        obj.header.frame_id = 'base_link'
        obj.operation = CollisionObject.ADD
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.CYLINDER
        prim.dimensions = [float(height), float(radius)]
        obj.primitives.append(prim)
        pose = Pose()
        pose.position.x = float(xyz[0])
        pose.position.y = float(xyz[1])
        pose.position.z = float(xyz[2])
        pose.orientation.w = 1.0
        obj.primitive_poses.append(pose)
        return obj

    @staticmethod
    def _sph_obj(name, radius, xyz):
        """半球体碰撞：SPHERE 球心放在地面高度，下半球埋入地面/地面障碍，
        等效于地面上半径=radius 的半球（匹配巡视覆盖用的半球模型）。"""
        obj = CollisionObject()
        obj.id = name
        obj.header.frame_id = 'base_link'
        obj.operation = CollisionObject.ADD
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.SPHERE
        prim.dimensions = [float(radius)]
        obj.primitives.append(prim)
        pose = Pose()
        pose.position.x = float(xyz[0])
        pose.position.y = float(xyz[1])
        pose.position.z = float(xyz[2])
        pose.orientation.w = 1.0
        obj.primitive_poses.append(pose)
        return obj

    @staticmethod
    def _box_obj(name, size, xyz):

        obj = CollisionObject()
        obj.id = name
        obj.header.frame_id = 'base_link'
        obj.operation = CollisionObject.ADD
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.BOX
        prim.dimensions = [float(v) for v in size]
        obj.primitives.append(prim)
        pose = Pose()
        pose.position.x = float(xyz[0])
        pose.position.y = float(xyz[1])
        pose.position.z = float(xyz[2])
        pose.orientation.w = 1.0
        obj.primitive_poses.append(pose)
        return obj

    def _settle_timed_out_plan(self, deadline):
        future = getattr(self, '_timed_out_plan_future', None)
        if future is None:
            return
        start = time.monotonic()
        while not future.done() and time.monotonic() < deadline:
            if self._check_experiment_deadline():
                raise RuntimeError('experiment terminal while awaiting planning response')
            time.sleep(.01)
        if not future.done() or future.cancelled():
            raise RuntimeError('previous planning response remains unconfirmed')
        future.result()
        self._timed_out_plan_future = None
        self._late_plan_discarded = True
        self.get_logger().info('LATE_PLAN_RESPONSE_DISCARDED ' + json.dumps(dict(
            wait_wall_s=time.monotonic()-start, sim_ns=self.get_clock().now().nanoseconds)))

    def _motion_trigger(self, client, timeout=2.0):
        if not client.wait_for_service(timeout_sec=timeout):
            return False
        future = client.call_async(Trigger.Request())
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(.01)
        return bool(future.done() and future.result() and future.result().success)

    def _call_plan(self, target_pose, plan_timeout=120.0, *, planner='', server_plan_timeout=0.):
        if self._work_stopped():
            return False, 'experiment terminal'
        if getattr(self, '_timed_out_plan_future', None) is not None:
            return False, 'previous planning response unconfirmed'
        req = PlanToPose.Request()
        req.target_pose = [float(v) for v in target_pose]
        req.planner = planner
        req.plan_timeout_sec = server_plan_timeout
        if not self.plan_cli.wait_for_service(timeout_sec=2.0):
            return False, 'plan_to_pose not ready'
        fut = self.plan_cli.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < plan_timeout:
            if self._work_stopped():
                break
            time.sleep(0.05)
        if not fut.done():
            self._timed_out_plan_future = fut
            return False, 'plan timeout'
        r = fut.result()
        if r.success:
            self._late_plan_discarded = False
        return r.success, r.message

    def _call_execute(self):
        if self._work_stopped():
            return False, 'experiment terminal'
        if (getattr(self, '_timed_out_plan_future', None) is not None or
                getattr(self, '_late_plan_discarded', False)):
            return False, 'timed-out plan cannot authorize execution'
        if not self.exec_cli.wait_for_service(timeout_sec=2.0):
            return False, 'execute_plan not ready'
        if self._work_stopped() or self._execute_unconfirmed is not None:
            return False, 'execution not authorized'
        if not self._station_pose_ok():
            self._halt_motion('station unconfirmed at trajectory dispatch')
            return (False, 'station unconfirmed')
        self._inspection_started_ns = self.get_clock().now().nanoseconds
        fut = self.exec_cli.call_async(Trigger.Request())
        deadline = time.monotonic() + 120.0
        while not fut.done() and time.monotonic() < deadline and not self._work_stopped():
            time.sleep(0.05)
        if not fut.done() or self._work_stopped() or time.monotonic() >= deadline:
            self._execute_unconfirmed = fut
            self._halt_motion('execution result unconfirmed')
            return False, 'execute timeout or terminal'
        try:
            response = fut.result()
            if response is None or not response.success:
                self._halt_motion('execution did not succeed')
                return False, 'execution failed'
            return True, response.message
        except Exception:
            self._execute_unconfirmed = fut
            self._halt_motion('execution response error')
            raise

    def _call_plan_ext(self, target_pose, planner='', plan_timeout_sec=0.0,
                       plan_timeout=120.0, local_correction=False, deadline_wall=None):
        'plan_to_pose 扩展版：返回 (ok, msg, wall_s, ttraj_s, n_wp)。'
        if self._work_stopped():
            return False, 'experiment terminal', -1., -1., -1
        started = time.monotonic()
        log = getattr(self, '_aim_log', None)
        session = getattr(self, 'experiment', None)

        def result(ok, message, wall_s=-1., duration=-1., waypoints=-1):
            if (session is not None and not session.terminal and
                    log is not None and log.get('attempt_id') is not None):
                try:
                    session.record_event(
                        'planning_result', target_id=log['pid'],
                        attempt_id=log['attempt_id'], planner=planner or None,
                        local_correction=local_correction, success=ok,
                        message=message, planner_budget_s=plan_timeout_sec,
                        client_wait_budget_s=plan_timeout,
                        client_elapsed_wall_s=time.monotonic()-started,
                        service_wall_s=wall_s if wall_s >= 0 else None,
                        returned_trajectory_sim_s=duration if duration > 0 else None,
                        waypoints=waypoints if waypoints >= 0 else None)
                except (OSError, ValueError) as error:
                    self.get_logger().warn(f'planning diagnostic write failed: {error}')
            return ok, message, wall_s, duration, waypoints

        if getattr(self, '_timed_out_plan_future', None) is not None:
            return result(False, 'previous planning response unconfirmed')
        req = PlanToPose.Request()
        req.target_pose = [float(v) for v in target_pose]
        req.planner = planner
        req.plan_timeout_sec = float(plan_timeout_sec)
        client = self.local_correction_cli if local_correction else self.plan_cli
        service_wait = 2.0 if deadline_wall is None else min(2.0, deadline_wall-time.monotonic())
        if service_wait <= 0:
            return result(False, 'planning deadline before dispatch')
        if not client.wait_for_service(timeout_sec=service_wait):
            return result(False, 'planning service not ready')
        if deadline_wall is not None:
            remaining = deadline_wall-time.monotonic()
            if remaining <= 0:
                return result(False, 'planning deadline before dispatch')
            req.plan_timeout_sec = min(req.plan_timeout_sec, remaining)
        fut = client.call_async(req)
        t0 = time.time()
        while (not fut.done() and time.time()-t0 < plan_timeout
               and (deadline_wall is None or time.monotonic() < deadline_wall)):
            if self._work_stopped():
                break
            time.sleep(0.01)
        if not fut.done():
            self._timed_out_plan_future = fut
            return result(False, 'plan timeout')
        r = fut.result()
        if r.success:
            self._late_plan_discarded = False
        wall_s = time.time() - t0
        return result(r.success, r.message, wall_s, r.ttraj_s, r.n_waypoints)

    def _call_execute_ext(self, exec_timeout=120.0):
        'execute_plan 扩展版：返回 (ok, msg, wall_s)。msg 在 abort 后会是'
        if self._work_stopped():
            return False, 'experiment terminal', -1.
        started = time.monotonic()

        def result(ok, message, wall_s):
            log = getattr(self, '_aim_log', None)
            if log is not None:
                log.update(execution_success=ok, execution_message=message,
                           execution_service_wall_s=wall_s if wall_s >= 0 else None)
            session = getattr(self, 'experiment', None)
            if session is not None and not session.terminal:
                try:
                    session.record_event('execution_result',
                        target_id=log.get('pid') if log is not None else None,
                        attempt_id=log.get('attempt_id') if log is not None else None,
                        success=ok, message=message,
                        client_elapsed_wall_s=time.monotonic()-started,
                        service_wall_s=wall_s if wall_s >= 0 else None)
                except (OSError, ValueError) as error:
                    self.get_logger().warn(f'execution diagnostic write failed: {error}')
            return ok, message, wall_s

        if (getattr(self, '_timed_out_plan_future', None) is not None or
                getattr(self, '_late_plan_discarded', False)):
            return result(False, 'timed-out plan cannot authorize execution', -1.0)
        if not self.exec_cli.wait_for_service(timeout_sec=2.0):
            return result(False, 'execute_plan not ready', -1.0)
        fut = self.exec_cli.call_async(Trigger.Request())
        t0 = time.time()
        while not fut.done() and time.time() - t0 < exec_timeout:
            if self._work_stopped():
                break
            time.sleep(0.01)
        if not fut.done():
            return result(False, 'execute timeout', -1.0)
        r = fut.result()
        return result(r.success, r.message, time.time() - t0)

    def _call_abort(self):
        """fire-and-forget 中断当前执行（监控线程用，不阻塞等待）。"""
        if not self.abort_cli.wait_for_service(timeout_sec=0.5):
            return False
        fut = self.abort_cli.call_async(Trigger.Request())
        return fut is not None

    def _sim_t(self):
        """当前 ROS sim 秒（监控/预测时序统一用 sim 时钟）。"""
        return self.get_clock().now().nanoseconds * 1e-9

    def _call_cartesian(self, waypoint_poses):
        '调用笛卡尔空间轨迹规划（tool0 位姿 waypoints，base_link 系）。'
        if self._work_stopped():
            return False, 0., 'experiment terminal'
        if getattr(self, '_timed_out_plan_future', None) is not None:
            return False, 0.0, 'previous planning response unconfirmed'
        if not self.cartesian_cli.wait_for_service(timeout_sec=2.0):
            return False, 0.0, 'plan_cartesian_path not ready'
        req = PlanCartesianPath.Request()
        req.waypoints = list(waypoint_poses)
        req.eef_step = float(self.inspect.get('cartesian_eef_step', 0.01))
        req.avoid_collisions = True
        fut = self.cartesian_cli.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 120.0:
            if self._work_stopped():
                break
            time.sleep(0.05)
        if not fut.done():
            self._timed_out_plan_future = fut
            return False, 0.0, 'cartesian plan timeout'
        r = fut.result()
        if r.success:
            self._late_plan_discarded = False
        return r.success, r.fraction, r.message

    def _plan_joint_space(self, waypoint_poses):
        '逐 waypoint 多尝试 IK（顺序种子），返回可解的关节解前缀。'
        if self._work_stopped():
            return []
        if not self.ik_cli.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn('joint-space: /compute_ik not ready')
            return []
        if self.arm_joints is None:
            self.get_logger().warn('joint-space: no /joint_states yet')
            return []
        sols = []
        seed = list(self.arm_joints)
        timeout_sec = float(self.inspect.get('ik_timeout', 1.0))
        for p in waypoint_poses:
            req = GetPositionIK.Request()
            req.ik_request.group_name = 'ur_manipulator'
            req.ik_request.avoid_collisions = True
            req.ik_request.timeout.sec = max(1, int(timeout_sec))
            ps = PoseStamped()
            ps.header.frame_id = 'base_link'
            ps.header.stamp = self.get_clock().now().to_msg()
            ps.pose = p
            req.ik_request.pose_stamped = ps
            req.ik_request.robot_state.joint_state.name = ARM_JOINTS
            req.ik_request.robot_state.is_diff = bool(getattr(self,'world_frame_planning',False))
            req.ik_request.robot_state.joint_state.position = seed
            if not self.ik_cli.wait_for_service(timeout_sec=2.0):
                break
            fut = self.ik_cli.call_async(req)
            t0 = time.time()
            while not fut.done() and time.time() - t0 < 10.0:
                if self._work_stopped():
                    break
                time.sleep(0.02)
            if not fut.done():
                break
            res = fut.result()
            err = res.error_code.val if res.error_code else -1
            if err != MoveItErrorCodes.SUCCESS:
                break
            d = dict(zip(res.solution.joint_state.name,
                         res.solution.joint_state.position))
            q = [d[k] for k in ARM_JOINTS]
            if not self._config_valid(q):
                break
            sols.append((q, p))
            seed = q
        return sols

    def _config_valid(self, q, timeout_sec=2.0):
        '用 /check_state_validity 判定关节位形 q 是否与场景无碰撞。'
        if self._work_stopped():
            return False
        self._last_state_validity_diagnostic = dict(confirmed=False, valid=None, reason='service_unavailable', contacts=[])
        if not self.valid_cli.wait_for_service(timeout_sec=timeout_sec):
            self.get_logger().warn('state validity unavailable; rejecting unverified configuration')
            return False
        req = GetStateValidity.Request()
        req.group_name = 'ur_manipulator'
        req.robot_state.joint_state.name = ARM_JOINTS
        req.robot_state.joint_state.position = q
        req.robot_state.joint_state.velocity = [0.0] * len(ARM_JOINTS)
        req.robot_state.is_diff = bool(getattr(self,'world_frame_planning',False))
        fut = self.valid_cli.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 5.0:
            if self._work_stopped():
                break
            time.sleep(0.02)
        if not fut.done():
            self._last_state_validity_diagnostic['reason'] = 'response_timeout'
            self.get_logger().warn('state validity timeout; rejecting unverified configuration')
            return False
        result = fut.result()
        self._last_state_validity_diagnostic = dict(
            confirmed=result is not None, valid=bool(result.valid) if result is not None else None,
            reason='confirmed' if result is not None else 'empty_response',
            contacts=[dict(body1=c.contact_body_1, body2=c.contact_body_2, depth_m=c.depth)
                      for c in getattr(result, 'contacts', [])])
        return bool(result is not None and result.valid)

    def _path_safe(self, qs):
        '路径级碰撞验证：把相邻关节解间的直线路径逐采样查'
        prev = self._fresh_arm()
        if prev is None:
            self._halt_motion('inspection path has no confirmed starting joint state')
            return []
        safe = []
        for qp in qs:
            q = qp[0]
            dj = max(abs(a - b) for a, b in zip(q, prev))
            n = min(40, max(8, int(dj / 0.25))) if dj > 1e-6 else 1
            ok = True
            for k in range(1, n + 1):
                w = k / float(n)
                qi = [a + (b - a) * w for a, b in zip(prev, q)]
                if not self._config_valid(qi):
                    ok = False
                    break
            if not ok:
                self.get_logger().warn(
                    f'spiral wp {self.view_idx}: joint-space segment dj={dj:.2f} '
                    f'collides at {n} sample(s); truncate chunk to '
                    f'{len(safe)} safe waypoint(s)')
                break
            safe.append(qp)
            prev = q
        return safe

    def _reachability_sweep(self):
        '本株一次性可达性预扫：从当前臂位形顺序 IK 逐视点标记可解性。'
        current = self._fresh_arm()
        if current is None:
            self._halt_motion('inspection sweep missing fresh arm state')
            return [None] * len(self.views)
        mask = []
        reasons = {}
        seed = list(current)
        timeout_sec = float(self.inspect.get('ik_timeout', 1.0))
        def record(data):
            self.get_logger().info('REACHABILITY_VIEW ' + json.dumps(data, sort_keys=True))
        for view_index, v in enumerate(self.views):
            if self._work_stopped():
                return mask + [None] * (len(self.views)-len(mask))
            started = time.monotonic()
            p = self._view_to_wrist_pose(v)
            diagnostic = dict(view_index=view_index, seed=list(seed), frame_id='base_link',
                position=[p.position.x, p.position.y, p.position.z],
                orientation_xyzw=[p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w],
                avoid_collisions=True, ik_error_val=None, state_validity=None)
            req = GetPositionIK.Request()
            req.ik_request.group_name = 'ur_manipulator'
            req.ik_request.avoid_collisions = True
            req.ik_request.timeout.sec = max(1, int(timeout_sec))
            ps = PoseStamped()
            ps.header.frame_id = 'base_link'
            ps.header.stamp = self.get_clock().now().to_msg()
            ps.pose = p
            req.ik_request.pose_stamped = ps
            req.ik_request.robot_state.joint_state.name = ARM_JOINTS
            req.ik_request.robot_state.is_diff = bool(getattr(self,'world_frame_planning',False))
            req.ik_request.robot_state.joint_state.position = seed
            if not self.ik_cli.wait_for_service(timeout_sec=2.0):
                record(dict(diagnostic, reason='ik_service_unavailable',
                            policy='remaining_unverified', wall_s=time.monotonic()-started))
                return mask + [None] * (len(self.views)-len(mask))
            fut = self.ik_cli.call_async(req)
            t0 = time.time()
            while not fut.done() and time.time() - t0 < 10.0:
                if self._work_stopped():
                    break
                time.sleep(0.02)
            if not fut.done():
                mask.append(None)
                reasons['service_timeout'] = reasons.get('service_timeout', 0)+1
                record(dict(diagnostic, accepted=None, reason='ik_response_timeout', wall_s=time.monotonic()-started))
                continue
            try:
                res = fut.result()
            except Exception as exc:
                record(dict(diagnostic, accepted=None, reason='ik_response_error', detail=str(exc)))
                mask.append(None)
                continue
            err = res.error_code.val if res is not None and res.error_code else -1
            diagnostic['ik_error_val'] = err if res is not None else None
            diagnostic['ik_response_confirmed'] = res is not None
            if err == MoveItErrorCodes.SUCCESS:
                d = dict(zip(res.solution.joint_state.name,
                             res.solution.joint_state.position))
                if not all(k in d and math.isfinite(d[k]) for k in ARM_JOINTS):
                    record(dict(diagnostic, accepted=None, reason='invalid_ik_state'))
                    mask.append(None)
                    continue
                q = [d[k] for k in ARM_JOINTS]
                if self._config_valid(q):
                    seed = q
                    mask.append(True)
                else:

                    mask.append(False if self._last_state_validity_diagnostic.get('confirmed') else None)
                    reasons['invalid_state'] = reasons.get('invalid_state', 0)+1
                diagnostic['state_validity'] = dict(self._last_state_validity_diagnostic)
            else:
                mask.append(False if err == MoveItErrorCodes.NO_IK_SOLUTION else None)
                key = 'ik_error_' + str(err)
                reasons[key] = reasons.get(key, 0)+1
            record(dict(diagnostic, accepted=mask[-1], wall_s=time.monotonic()-started))
        self.get_logger().info('REACHABILITY_SUMMARY ' + json.dumps(
            dict(total=len(mask), reachable=mask.count(True), unverified=mask.count(None), rejected=reasons,
                 avoid_collisions=True), sort_keys=True))
        return mask

    def _execute_joint_space(self, sols, max_dt=2.0):
        """通过统一运动服务发送关节轨迹，保持原有路径及分段时长。

        max_dt: 单点时长偏好上限；关节位移所需的限速时长优先。
        不通过缩短大位移轨迹来满足该偏好上限。
        """
        if self._work_stopped():
            return False
        if not sols:
            return False
        start_q = self._fresh_arm()
        if start_q is None:
            self._halt_motion('joint feedback lost before trajectory preparation')
            return False
        msg = JointTrajectory()
        msg.joint_names = ARM_JOINTS
        start = JointTrajectoryPoint()
        start.positions = list(start_q)
        start.time_from_start = Duration(seconds=0.).to_msg()
        msg.points.append(start)
        acc = 0.0

        VMAX = 0.25
        for i, (q, _p) in enumerate(sols):
            if i == 0:
                prev = start_q
                seg_max_dt = 8.0
            else:
                prev = sols[i - 1][0]
                seg_max_dt = max_dt
            dj = max(abs(a - b) for a, b in zip(q, prev))

            dt = max(min(seg_max_dt, max(1.0, dj / VMAX)), dj / VMAX)
            acc += dt
            pt = JointTrajectoryPoint()
            pt.positions = q
            pt.time_from_start = Duration(seconds=acc).to_msg()
            msg.points.append(pt)
        if not self.joint_start_cli.wait_for_service(timeout_sec=2.0):
            return False
        request = StartJointTrajectory.Request()
        request.trajectory = msg
        if self._work_stopped():
            return False
        if not self._station_pose_ok():
            self._halt_motion('station unconfirmed at trajectory dispatch')
            return False
        self._inspection_started_ns = self.get_clock().now().nanoseconds
        if self._work_stopped() or self._fresh_arm() is None:
            self._halt_motion('trajectory no longer authorized after service wait')
            return False
        if sols[0][1] is not None:
            self._inspection_feedback.begin(sols, self._inspection_started_ns, .03)
        future = self.joint_start_cli.call_async(request)
        deadline = time.monotonic() + 4.0
        while not future.done() and time.monotonic() < deadline:
            if self._work_stopped():
                break
            time.sleep(.01)
        if not (future.done() and future.result() and future.result().success):
            self._halt_motion('joint_trajectory_not_accepted_or_unconfirmed')
            return False
        self._joint_duration_s = acc
        return True

    def _joint_wait_limits(self, timeout):
        duration = max(0.0, getattr(self, '_joint_duration_s', 0.0))
        return max(timeout, duration + 5.0), max(timeout, 5.0 * (duration + 5.0))

    def _halt_motion(self, reason):
        self.state = 'error'
        self.get_logger().error(f'MOTION SAFETY HALT: {reason}; no further trajectory')
        self.cmd_vel_pub.publish(Twist())
        self._call_abort()
        session = getattr(self, 'experiment', None)
        if session is not None and not session.terminal:
            try:
                session.record_event('motion_safety_halt_detail', detail=reason)
            except (OSError, ValueError) as error:
                self.get_logger().warn(f'motion halt diagnostic write failed: {error}')
        self._finish_experiment_runtime_error('motion_safety_halt')

    def _wait_joints_target(self, q, tol=0.03, timeout=40.0):
        """等待 /joint_states 到达目标关节位形（联合轨迹执行完成后）。"""
        t0, s0 = time.monotonic(), self._sim_t()
        sim_limit, wall_limit = self._joint_wait_limits(timeout)
        err = 1e9
        while (time.monotonic() - t0 < wall_limit
               and 0 <= self._sim_t() - s0 < sim_limit):
            if self._work_stopped():
                return False, err
            current = self._fresh_arm()
            if current is not None and len(current) == len(q) == 6 and all(
                    math.isfinite(v) for v in (*current, *q)):
                err = max(abs(a - b) for a, b in zip(current, q))
                if err < tol and self._motion_trigger(self.motion_stopped_cli):
                    latest = self._fresh_arm()
                    if (not self._work_stopped() and latest is not None
                            and len(latest) == 6 and all(math.isfinite(v) for v in latest)
                            and 0 <= self._sim_t() - s0 < sim_limit
                            and time.monotonic() - t0 < wall_limit
                            and max(abs(a-b) for a,b in zip(latest,q)) < tol):
                        self._joint_duration_s = 0.0
                        return True, err
            if (int(time.monotonic() - t0) % 2) == 0 and self._base_tipped():
                self.cmd_vel_pub.publish(Twist())
                return False, 1e9
            time.sleep(0.05)
        return False, err if self.arm_joints is not None else 1e9

    def _call_fire(self, on):
        if on and self._work_stopped():
            return False
        if not self.fire_cli.wait_for_service(timeout_sec=2.0):
            return False
        req = Fire.Request()
        req.on = on
        fut = self.fire_cli.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 10.0:
            time.sleep(0.05)
        return fut.done() and fut.result().success

    def _move_arm_to_pose(self, target_pose, plan_timeout=120.0):
        """规划并执行到 base_link 系下的 [x,y,z,r,p,y]，返回 (ok, msg)。"""
        ok, msg = self._call_plan(target_pose, plan_timeout=plan_timeout)
        if not ok:
            return False, msg
        ok, msg = self._call_execute()
        return ok, msg

    def _relocate_arm_to_pose(self, target_pose, plan_timeout):
        policy = getattr(self, 'relocation_request', None)
        if policy is None:
            return self._move_arm_to_pose(target_pose, plan_timeout=plan_timeout)
        self.get_logger().info('PATROL_RELOCATE_REQUEST ' + json.dumps(policy, sort_keys=True))
        ok, message = self._call_plan(
            target_pose, plan_timeout=policy['client_timeout_s'],
            planner=policy['planner'], server_plan_timeout=policy['server_timeout_s'])
        if not ok:
            return False, message
        return self._call_execute()

    def _go_ready(self):
        '机械臂回 ready 位姿（复位，避免卡在远伸奇异位形）。阻塞等待。'
        if getattr(self, 'scene_sync_enabled', False) and not self._sync_scene_coordinates():
            return False, 'scene coordinate synchronization failed'
        if self.arm_joints is None:
            return False, 'no arm state; cannot fold safely'
        use_probe = False
        if getattr(self, '_cad88', False) is True:
            from .cad88_passive import south_return, ready_without_command
            use_probe = south_return(self)
        if use_probe:

            probe_start = time.monotonic()
            ready_now = ready_without_command(self, tol=0.08)
            self.get_logger().info(
                f'return_preflight ready={ready_now} elapsed_s={time.monotonic()-probe_start:.6f}')
            if ready_now is None:
                return False, 'station return state or physical stop unconfirmed'
        else:
            ready_now = self._wait_arm_ready(tol=0.08, timeout=1.0)
        if ready_now:
            self.get_logger().info('go_ready: already ready')
            return True, 'already ready'
        sample = self._fresh_arm()
        if sample is None or self._work_stopped():
            return False, 'no current arm state'
        cur = list(sample)
        if not self._config_valid(cur):
            self.get_logger().error(
                'go_ready: current arm config IN COLLISION (likely jammed '
                'against chassis/ground); refusing joint-space fold to avoid '
                'shoving the base')
            return False, 'arm jammed; manual recovery needed'
        path = self._ready_staged_path(cur)
        use_rrt = path is None and bool(self.inspect.get('ready_return_rrt_enabled', False))
        if path is None and not use_rrt:
            self.get_logger().warn('go_ready: no collision-free staged path to ready; leaving arm in place')
            return False, 'no safe ready path'
        if use_rrt:
            if getattr(self, '_timed_out_plan_future', None) is not None:
                return False, 'previous planning response unconfirmed'
            if not self.ready_return_cli.wait_for_service(timeout_sec=1.0):
                return False, 'ready return planning service unavailable'
            future=self.ready_return_cli.call_async(Trigger.Request())
            deadline=time.monotonic()+10.0
            while not future.done() and time.monotonic()<deadline:
                if self._work_stopped():
                    break
                time.sleep(.01)
            if not future.done():
                self._timed_out_plan_future=future
                return False, 'ready return planning response unconfirmed'
            try:
                reply=future.result()
            except Exception as exc:
                return False, 'ready planning response error: '+str(exc)
            if reply is None:return False, 'empty ready planning response'
            self.get_logger().info('READY_RETURN_RESPONSE '+reply.message)
            if not reply.success:return False, reply.message
            self._late_plan_discarded=False

        b0 = self._gz_base_xy()
        ok = self._call_execute()[0] if use_rrt else self._execute_joint_space([(q, None) for q in path], max_dt=6.0)
        if ok:
            if self._wait_arm_ready(timeout=60.0):
                b1 = self._gz_base_xy()
                if b0 is not None and b1 is not None:
                    disp = math.hypot(b1[0] - b0[0], b1[1] - b0[1])
                    if disp > 1.0:
                        self.get_logger().error(
                            f'go_ready: base displaced {disp:.2f}m during '
                            f'fold (physics fling); was at '
                            f'({b0[0]:.2f},{b0[1]:.2f}) now '
                            f'({b1[0]:.2f},{b1[1]:.2f}); halting before drive')
                        return False, f'base flung during fold ({disp:.1f}m)'
                method='RRTConnect checked return' if use_rrt else 'staged joint-space'
                self.get_logger().info('go_ready: ready ('+method+')')
                return True, 'ready ('+method+')'
            return False, 'staged ready timeout'
        return False, 'go_ready unavailable'

    @staticmethod
    def _norm_chain(wps):
        '把每条腿的终点关节归一化到相对前一点的短程（mod 2π）。'
        chain = [list(wps[0])]
        for w in wps[1:]:
            prev = chain[-1]
            nxt = [0.0] * len(w)
            for j in range(len(w)):
                d = w[j] - prev[j]
                while d > math.pi:
                    d -= 2.0 * math.pi
                while d < -math.pi:
                    d += 2.0 * math.pi
                nxt[j] = prev[j] + d

                if nxt[j] > 6.2:
                    nxt[j] -= 2.0 * math.pi
                elif nxt[j] < -6.2:
                    nxt[j] += 2.0 * math.pi
            chain.append(nxt)
        return chain

    def _ready_staged_path(self, cur):
        '从当前位形构建到 READY_UP 的安全分腿路径，逐腿采样验碰撞。'
        sl = cur[1]
        prefer_f0 = False
        if getattr(self, '_cad88', False) is True:
            from .cad88_passive import south_return
            prefer_f0 = south_return(self)
        target_sl = 4.7124 if not prefer_f0 and sl > 1.5707 else -1.5707
        up = [0.0, target_sl, 0.0, 0.0, -1.5707, 0.0]

        fold_keep = [
            [cur[0], sl, 0.0, cur[3], cur[4], cur[5]],
            [cur[0], sl, 0.0, 0.0, cur[4], cur[5]],
            [cur[0], sl, 0.0, 0.0, -1.5707, cur[5]],
        ]
        pan0_keep_sl = [0.0, sl, 0.0, 0.0, -1.5707, 0.0]
        up_pan_keep = [cur[0], target_sl, 0.0, 0.0, -1.5707, 0.0]
        raise_up_keep = [cur[0], target_sl, cur[2], cur[3], cur[4], cur[5]]
        pan0_keep_all = [0.0, sl, cur[2], cur[3], cur[4], cur[5]]
        fold_at_up = [cur[0], target_sl, 0.0, 0.0, -1.5707, 0.0]
        up_pan0_keep = [0.0, target_sl, cur[2], cur[3], cur[4], cur[5]]

        raise_elbow = [cur[0], target_sl, 0.0, cur[3], cur[4], cur[5]]
        fold_w1_up = [cur[0], target_sl, 0.0, 0.0, cur[4], cur[5]]
        fold_w3_up = [cur[0], target_sl, 0.0, 0.0, cur[4], 0.0]
        fold_w2_up = [cur[0], target_sl, 0.0, 0.0, -1.5707, 0.0]
        candidates = [
            [cur, raise_up_keep, raise_elbow, fold_w1_up, fold_w3_up,
             fold_w2_up, up],
            [cur, raise_up_keep, up_pan0_keep, up],
            [cur, raise_up_keep, fold_at_up, up],
            [cur, pan0_keep_all, up_pan0_keep, up],
            [cur, up],
            [cur] + fold_keep + [pan0_keep_sl, up],
            [cur] + fold_keep + [up_pan_keep, up],
        ]
        order_names = ['R', 'C', 'D', 'E', 'F0', 'A', 'B']
        if prefer_f0:

            idx = order_names.index('F0')
            order_names.insert(0, order_names.pop(idx))
            candidates.insert(0, candidates.pop(idx))
        n_samp = int(self.inspect.get('ready_staged_samples', 15))
        for name, wp in zip(order_names, candidates):
            chain = self._norm_chain(wp)
            ok = True
            first_fail = None
            for a, b in zip(chain[:-1], chain[1:]):
                for i in range(1, n_samp + 1):
                    f = i / float(n_samp)
                    q = [a[j] + (b[j] - a[j]) * f for j in range(len(a))]
                    if not self._config_valid(q):
                        ok = False
                        if first_fail is None:
                            first_fail = (a, b, i, q)
                        break
                if not ok:
                    break
            if ok:
                return chain
            self.get_logger().warn(
                f'ready staged order {name} failed first leg '
                f'{[round(v, 3) for v in first_fail[0]]} -> '
                f'{[round(v, 3) for v in first_fail[1]]} at sample '
                f'{first_fail[2]}: {[round(v, 3) for v in first_fail[3]]}')
        self.get_logger().warn(
            'ready staged path: all orders C/D/E/F0/A/B failed; arm left '
            'in place')
        return None

    def _wait_arm_ready(self, tol=0.05, timeout=60.0):
        '等待臂到 READY_UP 物理位形（臂朝天+工具折上，逐关节 mod 2π 比较）。'
        target = [0.0, -1.5707, 0.0, 0.0, -1.5707, 0.0]
        t0, s0 = time.monotonic(), self._sim_t()
        sim_limit, wall_limit = self._joint_wait_limits(timeout)
        while (time.monotonic() - t0 < wall_limit
               and 0 <= self._sim_t() - s0 < sim_limit):
            if self._work_stopped():
                return False
            def at_ready(values):
                return values is not None and len(values) == 6 and all(
                    math.isfinite(a) and abs(math.remainder(a-b, math.tau)) <= tol
                    for a,b in zip(values,target))
            if (at_ready(self._fresh_arm()) and self._motion_trigger(self.motion_stopped_cli)
                    and not self._work_stopped() and at_ready(self._fresh_arm())
                    and time.monotonic()-t0 < wall_limit and 0 <= self._sim_t()-s0 < sim_limit):
                self._joint_duration_s = 0.0
                return True
            if (int(time.monotonic() - t0) % 2) == 0 and self._base_tipped():
                self.cmd_vel_pub.publish(Twist())
                return False
            time.sleep(0.05)
        return False

    def _inspection_pose_confirmed(self, view):
        # The controller result can precede the settled joint and TF samples.
        deadline = time.monotonic() + 2.0
        while not self._work_stopped() and time.monotonic() < deadline:
            if self._inspection_sample_ok(view):
                return True
            time.sleep(.05)
        return False

    def _inspection_sample_ok(self, view):
        """Use the capture protocol's full camera pose, after confirmed execution."""
        if (self._work_stopped() or not self._motion_trigger(self.motion_stopped_cli)
                or not self._station_pose_ok()):
            return False
        try:
            snapshot = self._lookup('world', self.camera_frame)
            h = snapshot.header
            stamp = h.stamp.sec * 1_000_000_000 + h.stamp.nanosec
            now = self.get_clock().now().nanoseconds
            if (h.frame_id != 'world' or snapshot.child_frame_id != self.camera_frame
                    or stamp <= self._inspection_started_ns or not -.01 <= (now-stamp)*1e-9 <= .1):
                return False
            q = snapshot.transform.rotation
            norm = sum(x*x for x in (q.x,q.y,q.z,q.w))
            if not math.isfinite(norm) or abs(norm-1.) > 1e-6:
                return False
            actual = tf_to_matrix(snapshot)
            wanted = pose_to_matrix(*(view[k] for k in ('x','y','z','roll','pitch','yaw')))
            delta = float(np.linalg.norm(actual[:3,3]-wanted[:3,3]))
            angle = float(np.arccos(np.clip(
                (np.trace(actual[:3,:3].T @ wanted[:3,:3])-1.)/2., -1., 1.)))
            self.get_logger().info(f'inspection_pose index={self.view_idx} stamp_ns={stamp} '
                                   f'distance_m={delta:.7f} rotation_rad={angle:.7f}')
            return (not self._work_stopped() and math.isfinite(delta) and
                    math.isfinite(angle) and delta <= .01 and angle <= .03)
        except (TransformException, ValueError, TypeError, AttributeError) as exc:
            self.get_logger().warn(f'inspection pose unavailable: {exc}')
            return False

    def _approach_wp0(self, plant):
        """Only an explicit planning failure is recoverable at a different view."""
        view = self.views[self._approach_view_index]
        self._entry_plan_failed = False
        for attempt in range(3):
            if self._work_stopped() or self.state == 'error':
                return False, 'terminal'
            ok, msg = self._move_arm_to_pose(self._view_to_wrist(view))
            if ok:
                if self._inspection_pose_confirmed(view):
                    return True, msg
                self._halt_motion('entry camera pose or stop not confirmed')
                return False, 'entry unconfirmed'
            if (self._work_stopped() or self.state == 'error' or
                    msg.strip().lower() not in ('planning failed', 'planning_failed')):
                return False, msg
            self.get_logger().warn(f"plant {plant['id']} view {self._approach_view_index} "
                                   f"planning failed on attempt {attempt+1}: {msg}")
        self._entry_plan_failed = True
        return False, msg

    def _make_spiral(self, plant):
        '把植株半球表面数学建模为一条环绕上升的连续球面螺旋轨迹。'
        if self.inspect.get('coverage_route_enabled', False):
            from patrol.coverage_route import load_route
            views=load_route(self.inspect['coverage_route_file'],self.inspect['coverage_route_sha256'],plant['id'])
            self.get_logger().info(f'plant {plant["id"]}: independent coverage route, {len(views)} views; paths still require collision planning')
            return views
        R = float(self.inspect['working_distance'])
        r = float(plant['radius'])
        center = np.array([plant['x'], plant['y'], float(plant['center_z'])])
        el0 = math.radians(float(self.inspect.get('spiral_elev_start_deg', 52.0)))
        el1 = math.radians(float(self.inspect.get('spiral_elev_top_deg', 80.0)))
        n_turns = float(self.inspect.get('spiral_turns', 2.0))
        n_wp = max(4, int(self.inspect.get('spiral_waypoints', 60)))

        if (self.T_world_base is not None and
                self.inspect.get('spiral_az_from_base', True)):
            bp = self.T_world_base[:3, 3]
            az0 = math.atan2(bp[1] - center[1], bp[0] - center[0])
        else:
            az0 = math.radians(float(self.inspect.get('spiral_az_start_deg', 0.0)))
        if r > 0.0 and math.acos(max(-1.0, min(1.0, r / R))) \
                > math.radians(float(self.inspect['vfov_deg'])) / 2.0:
            self.get_logger().warn(
                f'working_distance {R} vs hemisphere radius {r}: '
                f'far surface may be self-occluded')
        views = []
        for k in range(n_wp):
            s = k / (n_wp - 1) if n_wp > 1 else 0.0
            el = el0 + (el1 - el0) * s
            az = az0 + 2.0 * math.pi * n_turns * s
            cam = center + R * np.array(
                [math.cos(el) * math.cos(az),
                 math.cos(el) * math.sin(az),
                 math.sin(el)])

            Rmat = self._look_at_x(cam, center)
            roll, pitch, yaw = matrix_to_rpy(Rmat)
            views.append({'x': cam[0], 'y': cam[1], 'z': cam[2],
                          'roll': roll, 'pitch': pitch, 'yaw': yaw})
        self.get_logger().info(
            f'plant {plant["id"]}: spiral R={R:.2f} el='
            f'{math.degrees(el0):.0f}->{math.degrees(el1):.0f}deg '
            f'turns={n_turns:.0f} wp={n_wp}')
        return views

    @staticmethod
    def _look_at_x(pos, target):
        """返回把 +x 轴对准 target、+z 近似朝上的旋转矩阵（列为 [x y z]）。"""
        x = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
        x = x / np.linalg.norm(x)
        up = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(x, up)) > 0.99:
            up = np.array([0.0, 1.0, 0.0])
        y = np.cross(up, x)
        y = y / np.linalg.norm(y)
        z = np.cross(x, y)
        return np.stack([x, y, z], axis=1)

    def _view_to_wrist(self, view):
        """视点（世界系相机位姿）-> base_link 系腕部目标 [x,y,z,r,p,y]。"""
        T_cam_world = pose_to_matrix(view['x'], view['y'], view['z'],
                                     view['roll'], view['pitch'], view['yaw'])
        T_base_world = np.linalg.inv(self._base_for_conversion()
            if getattr(self,'world_frame_planning',False) else self.T_world_base)
        T_cam_base = T_base_world @ T_cam_world

        T_tool0_cam = self.T_plan_tip @ self.T_tip_cam
        T_tool0 = T_cam_base @ np.linalg.inv(T_tool0_cam)
        x, y, z = T_tool0[:3, 3]
        r, p, yaw = matrix_to_rpy(T_tool0[:3, :3])
        return [x, y, z, r, p, yaw]

    @staticmethod
    def _mat_to_quat(R):
        """旋转矩阵 -> geometry_msgs quaternion (x,y,z,w)。"""
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            return (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, \
                   (R[1, 0] - R[0, 1]) / s, s / 4.0
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        j = (i + 1) % 3
        k = (i + 2) % 3
        s = math.sqrt(R[i, i] - R[j, j] - R[k, k] + 1.0) * 2.0
        q = [0.0, 0.0, 0.0]
        q[i] = s / 4.0
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        return q[0], q[1], q[2], (R[k, j] - R[j, k]) / s

    def _view_to_wrist_pose(self, view):
        """视点（世界系相机位姿）-> base_link 系 tool0 geometry_msgs.Pose。"""
        T_cam_world = pose_to_matrix(view['x'], view['y'], view['z'],
                                     view['roll'], view['pitch'], view['yaw'])
        T_base_world = np.linalg.inv(self._base_for_conversion()
            if getattr(self,'world_frame_planning',False) else self.T_world_base)
        T_cam_base = T_base_world @ T_cam_world
        T_tool0_cam = self.T_plan_tip @ self.T_tip_cam
        T_tool0 = T_cam_base @ np.linalg.inv(T_tool0_cam)
        pose = Pose()
        pose.position.x = float(T_tool0[0, 3])
        pose.position.y = float(T_tool0[1, 3])
        pose.position.z = float(T_tool0[2, 3])
        qx, qy, qz, qw = self._mat_to_quat(T_tool0[:3, :3])
        pose.orientation.x = float(qx)
        pose.orientation.y = float(qy)
        pose.orientation.z = float(qz)
        pose.orientation.w = float(qw)
        return pose

    def _aim_pose(self, pid, target_pos=None, standoff=None, preserve_roll=False):
        '返回 base_link 系 tool0 目标：激光末端(tip)距目标 standoff(0.30)、+z'
        if target_pos is None:
            if pid not in self.active_pests:
                return None
            pest = np.array(self.active_pests[pid])
        else:
            pest = np.array(target_pos)

        try:
            T_tip_world = tf_to_matrix(self._lookup('world', self.tip_frame))
        except TransformException:
            return None
        cur_tip = T_tip_world[:3, 3]
        if standoff is None:
            standoff = float(self.laser_cfg['standoff'])
        else:
            standoff = float(standoff)

        d = pest - cur_tip
        if np.linalg.norm(d) < 1e-6:
            d = np.array([0.0, 0.0, 1.0])
        d = d / np.linalg.norm(d)

        tip_goal_pos = pest - standoff * d
        global_roll_enabled = (not preserve_roll and
                               getattr(self, 'global_roll_continuity_enabled', False) and
                               self.aim_mode == 'predict_replan')
        applied_global_roll = False
        if preserve_roll:

            try:
                R_tip = aligned_rotation(T_tip_world[:3, :3], d)
            except ValueError:
                return None
        else:
            old_R_tip = z_axis_to_rotation(d)
            if global_roll_enabled:
                try:
                    R_tip = aligned_rotation(T_tip_world[:3, :3], d,
                        max_angle_rad=getattr(self, 'global_roll_max_axis_change_rad', .25))
                    applied_global_roll = True
                except ValueError:

                    R_tip = old_R_tip
            else:
                R_tip = old_R_tip
        diagnostics = getattr(self, '_roll_reference_diagnostics', None)
        if global_roll_enabled and diagnostics is not None and len(diagnostics) < diagnostics.maxlen:
            stamp_ns = self.get_clock().now().nanoseconds
            diagnostic = roll_reference_diagnostic(
                pid, stamp_ns, 'ros_clock', cur_tip, pest, T_tip_world[:3, :3],
                old_R_tip, R_tip, applied_global_roll, tip_goal_pos, tip_goal_pos)
            diagnostic['global_max_axis_change_rad'] = getattr(
                self, 'global_roll_max_axis_change_rad', .25)
            diagnostics.append(diagnostic)
            self.get_logger().info('ROLL_REFERENCE_DIAGNOSTIC ' +
                                   json.dumps(diagnostic, sort_keys=True))
        T_tip_goal_world = np.eye(4)
        T_tip_goal_world[:3, :3] = R_tip
        T_tip_goal_world[:3, 3] = tip_goal_pos

        T_tool0_goal_world = T_tip_goal_world @ np.linalg.inv(self.T_plan_tip)

        T_base_world = np.linalg.inv(self._base_for_conversion()
            if getattr(self,'world_frame_planning',False) else self.T_world_base)
        T_tool0_base = T_base_world @ T_tool0_goal_world
        x, y, z = T_tool0_base[:3, 3]
        r, p, yaw = matrix_to_rpy(T_tool0_base[:3, :3])
        return [x, y, z, r, p, yaw]

    def _init_experiment_session(self):
        """Enable formal fixed-scene accounting when config asks for it."""
        exp_cfg = self.cfg.get('experiment', {}) or {}
        if not bool(exp_cfg.get('enabled', False)):
            return
        ids = exp_cfg.get('initial_target_ids', [])
        out_dir = str(exp_cfg.get('output_dir', '') or '')
        events_path = str(exp_cfg.get('events_path', '') or '')
        summary_path = str(exp_cfg.get('summary_path', '') or '')
        if out_dir:
            events_path = events_path or os.path.join(out_dir, 'episode_events.jsonl')
            summary_path = summary_path or os.path.join(out_dir, 'episode_summary.json')
        timeout_s = exp_cfg.get('task_timeout_s', None)
        if timeout_s is not None:
            timeout_s = float(timeout_s)
        try:
            self.experiment = ExperimentSession(
                ids, events_path, summary_path, task_timeout_s=timeout_s,
                clock=ExperimentClock(monotonic=time.monotonic,
                                      sim_time=self._sim_t),
                require_patrol_complete=exp_cfg.get('require_patrol_complete', False),
                require_surface_coverage=exp_cfg.get('require_surface_coverage', False),
                kill_evaluation_protocol=self.cfg.get('evaluation', {}).get('kill_protocol', 'legacy_mesh_v1'),
                patrol_route_ids=[f'{ri}:{pi}'
                    for ri, row in enumerate(self.cfg.get('rows', self.cfg.get('stations', [])))
                    for pi, _ in enumerate(row.get('plant_ids', []))])
            self.experiment.start()
            self.get_logger().info(
                'formal experiment enabled: initial_target_ids='
                f'{sorted(self.experiment.initial_target_ids)}')
        except (ExperimentSessionError, FileExistsError, OSError, ValueError) as e:
            self._experiment_init_error = str(e)
            self.get_logger().error(f'formal experiment init failed: {e}')

    def _work_stopped(self):
        session = getattr(self, 'experiment', None)
        return (getattr(self, '_shutdown_requested', False) or
                (session is not None and session.terminal))

    def _experiment_terminal(self):
        return self.experiment is not None and self.experiment.terminal

    def _record_patrol_progress(self, indices=(), outcome='executed', traversed=False):
        session = getattr(self, 'experiment', None)
        if session is None or not session.require_patrol_complete or session.terminal:
            return False
        route_id = f'{self.row_idx}:{self.plant_idx}'
        if indices:
            session.record_patrol_views(route_id, indices, outcome)
        if traversed:
            session.end_patrol_route(route_id)
        if session.terminal:
            self.state = 'done'
            return True
        return False

    def _finish_experiment_runtime_error(self, reason):
        if self.experiment is not None and not self.experiment.terminal:
            try:
                self.experiment.runtime_error(reason)
            except OSError as e:
                self.get_logger().error(f'experiment summary write failed: {e}')

    def _check_experiment_deadline(self):
        if self.experiment is not None and self.experiment.check_timeout():
            self.get_logger().info('EXPERIMENT COMPLETE: timeout/task_time_budget')
            return True
        return False

    def _tick(self):
        self._check_experiment_deadline()
        if self._experiment_terminal():
            self.state = 'done'
            return
        if self.state == 'init':
            self._do_init()
        elif self.state == 'next_row':
            self._do_next_row()
        elif self.state == 'next_plant':
            self._do_next_plant()
        elif self.state == 'next_view':
            self._do_next_view()
        elif self.state == 'kill_queue':
            self._do_kill_queue()
        elif self.state == 'aim':
            self._do_aim()
        elif self.state == 'fire':
            self._do_fire()
        elif self.state == 'error':
            if not self._error_logged:
                self.get_logger().error(
                    'PATROL HALTED on error; arm/base left in place -- '
                    'manual intervention required before restart.')
                self._error_logged = True
                self.cmd_vel_pub.publish(Twist())
                self._finish_experiment_runtime_error('patrol_error_state')
        elif self.state == 'done':
            pass

    def _do_init(self):
        pending = [name for name in ('plan_cli', 'cartesian_cli', 'exec_cli',
                                    'scene_cli', 'ik_cli', 'valid_cli')
                   if not getattr(self, name).service_is_ready()]
        if getattr(self, 'scene_sync_enabled', False):
            pending.extend(name for name in ('scene_sync_cli', 'motion_stopped_cli')
                           if not getattr(self, name).service_is_ready())
        if pending:
            self.get_logger().info('waiting startup services: ' + ', '.join(pending))
            return

        self._dbg_n = getattr(self, '_dbg_n', 0) + 1
        self.get_logger().info(f'DBG do_init ENTER n={self._dbg_n}')
        try:
            self.get_logger().info('DBG do_init L1 world->base_link')
            initial_base = tf_to_matrix(self._lookup('world', 'base_link', timeout=0.0))
            if not getattr(self, 'scene_sync_enabled', False):
                self.T_world_base = initial_base
            self.get_logger().info('DBG do_init L1 OK; L2 plan->tip')
            self.T_plan_tip = tf_to_matrix(
                self._lookup(self.plan_frame, self.tip_frame, timeout=0.0))
            self.get_logger().info('DBG do_init L2 OK; L3 tip->cam')
            self.T_tip_cam = tf_to_matrix(
                self._lookup(self.tip_frame, self.camera_frame, timeout=0.0))
            self.get_logger().info('DBG do_init L3 OK')
        except TransformException as e:
            self.get_logger().info(f'waiting TF: {e}')
            return
        self.get_logger().info('DBG do_init applying obstacles')
        if getattr(self, 'scene_sync_enabled', False):
            if not self._sync_scene_coordinates():
                return
        else:
            self._apply_obstacles()
        self.get_logger().info('DBG do_init rows/state setup')

        if not getattr(self, 'scene_sync_enabled', False):
            self._apply_obstacles()

        if 'rows' in self.cfg:
            self.rows = self.cfg['rows']
        else:
            self.rows = [{'id': st['id'], 'y': st['y'], 'offset': 0.0,
                          'plant_ids': list(st['plant_ids'])}
                         for st in self.cfg.get('stations', [])]
        self.row_idx = 0
        self.state = 'next_row'
        self.get_logger().info('init done; starting patrol')

    def _do_next_row(self):
        if self.row_idx >= len(self.rows):

            session = self.experiment
            whole_plant = session is not None and session.require_patrol_complete
            executed_views = (sum(len(route['executed']) for route in
                                  session.patrol_coverage.values()) if whole_plant else 0)
            new_views = max(0, executed_views - getattr(self, '_pass_executed_views_start', 0))
            no_progress = self.pass_kills == 0 and (not whole_plant or new_views == 0)
            if self.respawn_detected or no_progress:
                reason = 'unexpected_respawn' if self.respawn_detected else 'no_progress_pass'
                if self.experiment is not None and not self.experiment.terminal:
                    if reason == 'unexpected_respawn':
                        self.experiment.runtime_error(reason)
                    else:
                        if (self.experiment.require_patrol_complete and
                                self.experiment.deleted_target_ids == self.experiment.initial_target_ids):
                            reason = 'patrol_coverage_incomplete'
                        self.experiment.exhausted(reason)
                self.get_logger().info(
                    f'PATROL STOPPED: {reason} '
                    f'(total_kills={self.total_kills}, '
                    f'passes={self.pass_idx}, last_pass_kills={self.pass_kills}, '
                    f'respawn={self.respawn_detected})')
                self.state = 'done'
                return
            max_passes = int(self.inspect.get('max_passes', 6))
            if self.pass_idx >= max_passes - 1:
                if self.experiment is not None and not self.experiment.terminal:
                    self.experiment.exhausted('max_passes_reached')
                self.get_logger().info(
                    f'PATROL STOPPED: max_passes reached ({max_passes}); '
                    f'stopping (total_kills={self.total_kills})')
                self.state = 'done'
                return
            self.get_logger().info(
                f'pass {self.pass_idx} done: killed {self.pass_kills}, '
                f'new_views={new_views}; rescanning unfinished targets/views')
            self.pass_idx += 1
            self.pass_kills = 0
            self._pass_executed_views_start = executed_views
            self.row_idx = 0

            self._aim_fail_streak.clear()
            self._aim_cooldown_until.clear()
            self.state = 'next_row'
            return
        row = self.rows[self.row_idx]

        rok, rmsg = self._go_ready()
        if not rok:
            self.get_logger().error(
                f'go_ready before row {row["id"]} FAILED: {rmsg}; arm left '
                f'out. Driving with arm out breaks odom under plant contact '
                f'-> #12 runaway. Halting patrol.')
            self.state = 'error'
            return

        transit = row.get('transit', []) if self.drive_enabled else []
        if transit:
            self.get_logger().info(
                f'-> transit {row["id"]}: {len(transit)} fixed waypoints')
            for wx, wy in transit:
                if not self._drive_leg(float(wx), float(wy)):
                    self.get_logger().error(
                        f'transit leg ({wx:.2f},{wy:.2f}) FAILED; halting '
                        f'patrol (position now unknown)')
                    self.state = 'error'
                    return

        self.plant_idx = 0
        self.state = 'next_plant'

    @staticmethod
    def _station_goal(plant, row):
        x = float(plant['x']) + float(row.get('x_offset', 0.0))
        y = float(row['y']) + float(row.get('offset', 0.0))
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError('station goal must be finite')
        return x, y

    def _workposition_row(self, row):
        key = (self.pass_idx, self.row_idx, self.plant_idx)
        if getattr(self, '_workposition_key', None) != key:
            self._workposition_key = key
            self._workposition_index = 0
            self._workposition_views = None
        alternatives = row.get('alternate_workpositions', [])
        if alternatives:
            if (self.inspect.get('spiral_az_from_base', True) or
                    not getattr(self.experiment, 'require_patrol_complete', False)):
                raise ValueError('alternate workpositions require fixed world views and full coverage accounting')
        if self._workposition_index == 0:
            return row
        selected = dict(row)
        for name in ('x_offset', 'offset', 'yaw'):
            if name in alternatives[self._workposition_index - 1]:
                selected[name] = alternatives[self._workposition_index - 1][name]
        return selected

    def _finish_plant_views(self):
        if self._record_patrol_progress(traversed=True):
            return
        row = self.rows[self.row_idx]
        session = getattr(self, 'experiment', None)
        route_id = f'{self.row_idx}:{self.plant_idx}'
        coverage = session.patrol_coverage.get(route_id) if session is not None else None
        alternatives = row.get('alternate_workpositions', [])
        index = getattr(self, '_workposition_index', 0)
        if (coverage and len(coverage['executed']) < coverage['candidate_count']
                and index < len(alternatives)):
            self._workposition_index = index + 1
            session.record_event('workposition_retry', route_id=route_id,
                workposition_index=self._workposition_index,
                remaining_indices=sorted(set(range(coverage['candidate_count'])) - coverage['executed']))
        else:
            self.plant_idx += 1
        self.state = 'next_plant'

    def _do_next_plant(self):
        row = self.rows[self.row_idx]
        if self.plant_idx >= len(row['plant_ids']):
            self.row_idx += 1
            self.state = 'next_row'
            return
        row = self._workposition_row(row)
        pid = row['plant_ids'][self.plant_idx]
        plant = next(p for p in self.cfg['plants'] if p['id'] == pid)
        scan_x, scan_y = self._station_goal(plant, row)

        rok, rmsg = self._go_ready()
        if not rok:
            self.get_logger().error(
                f'go_ready before plant {pid} FAILED: {rmsg}; arm left out. '
                f'Driving with arm out breaks odom under plant contact -> '
                f'#12 runaway. Halting patrol.')
            self.state = 'error'
            return

        dok = self._drive_to(scan_x, scan_y, self._pass_yaw(row))
        if not dok:
            self.get_logger().error(
                f'drive to plant {pid} ({scan_x:.2f},{scan_y:.2f}) FAILED; '
                f'robot not at target. Halting patrol (no spiral at wrong '
                f'location).')
            self.state = 'error'
            return
        if not self._update_base_and_scene():
            return
        if not self._station_pose_ok():
            self._halt_motion('station no longer confirmed after scene synchronization')
            return
        self.views = self._make_spiral(plant)
        self.views = select_diagnostic_views(
            self.views, self.inspect.get('diagnostic_view_limit'),
            self.inspect.get('diagnostic_view_start', 0),
            self.get_parameter('use_sim_time').value)
        if row.get('alternate_workpositions'):
            if self._workposition_views is None:
                self._workposition_views = [dict(v) for v in self.views]
            elif self.views != self._workposition_views:
                raise ValueError('world-fixed patrol views changed across workpositions')
        self.view_idx = 0
        self._approach_view_index = 0
        preset_reachability = False
        if self.experiment is not None and self.experiment.require_patrol_complete:
            self.experiment.begin_patrol_route(
                f'{self.row_idx}:{self.plant_idx}', len(self.views))
        whole = self.experiment is not None and self.experiment.require_patrol_complete
        route = self.experiment.patrol_coverage[f'{self.row_idx}:{self.plant_idx}'] if whole else None

        if self._workposition_index > 0:
            self._reach_mask = self._reachability_sweep()
            preset_reachability = True
        for i in range(len(self.views)):
            if self._work_stopped() or self.state == 'error':
                return
            if preset_reachability:
                if i in route['executed']:
                    continue
                if self._reach_mask[i] is None:
                    self.experiment.record_event('inspection_unverified', index=i,
                                                 reason='reachability_unknown')
                    continue
                if not self._reach_mask[i]:
                    self._record_patrol_progress([i], 'unreachable')
                    continue
            self._approach_view_index = self.view_idx = i
            aok, amsg = self._approach_wp0(plant)
            if aok:
                break
            if self._work_stopped() or self.state == 'error':
                return
            if not self._entry_plan_failed:
                self._halt_motion(f'entry {i} unconfirmed: {amsg}')
                return
            self._record_patrol_progress([i], 'failed')
            if not whole:
                self._finish_plant_views()
                return
            if not preset_reachability:
                self._reach_mask = self._reachability_sweep()
                preset_reachability = True
        else:
            if not self._work_stopped() and self.state != 'error':
                self._finish_plant_views()
            return
        if self._work_stopped():
            return
        self._inspection_arrived_index = self._approach_view_index
        self._mark_still(self.views[self._approach_view_index])

        self._reach_done_for_plant = preset_reachability
        if self._dwell_engage():
            return

        if not preset_reachability:
            self._reach_mask = self._reachability_sweep()
        self._reach_done_for_plant = True
        if self._work_stopped() or self.state == 'error':
            return
        n_reach = sum(1 for m in self._reach_mask if m)
        self.get_logger().info(
            f'row {row["id"]} plant {pid}: '
            f'{len(self.views)} spiral waypoints, {n_reach} reachable, '
            f'approached view {self._approach_view_index}')
        self.state = 'next_view'

    def _do_next_view(self):
        if getattr(self, 'scene_sync_enabled', False) and not self._sync_scene_coordinates():
            return
        self._prune_pests()

        if self._active_aimable_pids():
            self._build_kill_queue()
            self.state = 'kill_queue'
            return

        if not self._reach_done_for_plant:
            self._reach_mask = self._reachability_sweep()
            self._reach_done_for_plant = True
            n_reach = sum(1 for m in self._reach_mask if m)
            row = self.rows[self.row_idx]
            pid = row['plant_ids'][self.plant_idx]
            self.get_logger().info(
                f'row {row["id"]} plant {pid}: reachability deferred after '
                f'approach engage; {n_reach}/{len(self.views)} reachable')
        if self.view_idx >= len(self.views):
            self._finish_plant_views()
            return

        session = getattr(self, 'experiment', None)
        whole_plant = bool(session and session.require_patrol_complete)
        if whole_plant and session.terminal:
            return
        done = (session.patrol_coverage[f'{self.row_idx}:{self.plant_idx}']['executed']
                if whole_plant and getattr(self, '_workposition_index', 0) > 0 else set())

        def eligible(index):
            if index in done:
                return False
            result = self._reach_mask[index]
            if result is None:
                if whole_plant:
                    session.record_event('inspection_unverified', index=index,
                                         reason='reachability_unknown')
                return False
            if not result and whole_plant:
                self._record_patrol_progress([index], 'unreachable')
            return result

        while self.view_idx < len(self.views) and not eligible(self.view_idx):
            self.view_idx += 1
        if self.view_idx >= len(self.views):
            self._finish_plant_views()
            return
        seg_len = int(self.inspect.get('spiral_segment_len', 12))
        raw = self.views[self.view_idx:self.view_idx + seg_len]
        seg_indices = [i for i in range(self.view_idx, self.view_idx + len(raw)) if eligible(i)]
        seg = [self.views[i] for i in seg_indices]
        if not seg:
            self.view_idx += len(raw)
            self.state = 'next_view'
            return

        wps = [self._view_to_wrist_pose(v) for v in seg]
        sols = self._plan_joint_space(wps)
        if sols:

            sols = self._path_safe(sols)
            if not sols and self.state == 'error':
                return
        if sols:
            if self._execute_joint_space(sols):
                self.get_logger().info(
                    f'spiral views {seg_indices[:len(sols)]} '
                    f'joint-space ok ({len(sols)}/{len(seg)} wps)')
                _wok, _werr = self._wait_joints_target(
                    sols[-1][0], tol=0.03, timeout=40.0)
                if _wok and whole_plant:
                    _wok = self._inspection_pose_confirmed(seg[len(sols)-1])

                if not _wok:
                    if whole_plant:
                        self._record_patrol_progress(seg_indices[:len(sols)], 'failed')
                    self._halt_motion(f'spiral target not confirmed; error={_werr}')
                    return
                next_view_idx = (seg_indices[len(sols)-1] + 1 if whole_plant
                                 else self.view_idx + len(sols))
                if whole_plant:

                    hits = self._inspection_feedback.finish()
                    completed = seg_indices[:len(sols)]
                    confirmed = [i for j, i in enumerate(completed) if j in hits]
                    self._record_patrol_progress(confirmed)
                    session.record_event('inspection_path_feedback',
                        route_id=f'{self.row_idx}:{self.plant_idx}', submitted=completed,
                        source_stamp_ns={str(completed[j]): stamp for j, stamp in hits.items()},
                        unverified=[i for i in completed if i not in confirmed])
                else:
                    self._inspection_feedback.finish()
                gate = getattr(self, 'view_attempt_gate', None)
                advanced_for_gate = _wok and (whole_plant or
                                              (gate is not None and gate.enabled))
                if advanced_for_gate:
                    self.view_idx = next_view_idx
                if _wok:

                    self._inspection_arrived_index = seg_indices[len(sols)-1]
                    self._mark_still(seg[len(sols) - 1])

                    if self._dwell_engage():
                        return
                else:

                    time.sleep(float(self.inspect['settle_sec']))
                if not advanced_for_gate:
                    self.view_idx = next_view_idx
                self.state = 'next_view'
                return
            if self.state == 'error' or self._experiment_terminal():
                return
            self.get_logger().warn(
                f'spiral wp {self.view_idx}: joint-space publish failed; '
                f'fall through to RRT-relocate')

        target = self._view_to_wrist(seg[0])
        rt = float(self.inspect.get('rrt_fallback_timeout_sec', 20.0))
        rok, rmsg = self._relocate_arm_to_pose(target, plan_timeout=rt)
        if self.state == 'error' or self._experiment_terminal():
            return
        if not rok and rmsg.strip().lower() not in ('planning failed', 'planning_failed'):
            self._halt_motion(f'unconfirmed relocation: {rmsg}')
            return
        if rok:
            self.get_logger().info(
                f'spiral wp {self.view_idx}: joint-space empty; '
                f'RRT-relocate to segment head ok')

            if not self._inspection_pose_confirmed(seg[0]):
                self._halt_motion('relocation pose or stop unconfirmed')
                return
            self._inspection_arrived_index = seg_indices[0]
            self._mark_still(seg[0])
            if whole_plant:
                self._record_patrol_progress(seg_indices[:1])
                self.view_idx = seg_indices[0] + 1
            else:
                self.view_idx += 1
        else:
            self.get_logger().warn(
                f'spiral wp {self.view_idx}..{self.view_idx+len(seg)-1} '
                f'joint-space empty; RRT-relocate {rmsg}; skip segment')
            if whole_plant:
                self._record_patrol_progress(seg_indices, 'failed')
                self.view_idx += len(raw)
            else:
                self.view_idx += len(seg)
        self.state = 'next_view'

    def _on_aim_cooldown(self, pid):
        """pid 是否处 aim plan_fail 逃逸豁免（臂尚未降到解除视点）。
        虫已离 active 或 view_idx 达解除线 -> 清豁免、放行重排队（下降后重瞄）。"""
        if pid not in self.active_pests:
            self._aim_fail_streak.pop(pid, None)
            self._aim_cooldown_until.pop(pid, None)
            return False
        if self._aim_fail_streak.get(pid, 0) < self._aim_cooldown_streak:
            return False
        until = self._aim_cooldown_until.get(pid)
        if until is None:
            return False
        if self.view_idx >= until:
            self._aim_fail_streak.pop(pid, None)
            self._aim_cooldown_until.pop(pid, None)
            return False
        return True

    def _mark_still(self, inspection_view=None):
        """臂到达一个停驻巡检位：记录停驻位起点（决策锁确认的时间基准）。

        只应在臂真正停稳（一段运动的等待/到站判定通过后）调用；transit 期
        调用会让"停驻位起点"前移，失去闸的意义。"""
        self._stop_ros = self.get_clock().now()
        self._engage_deadline_mono = None
        gate = getattr(self, 'view_attempt_gate', None)
        if gate is not None and inspection_view is not None:
            key = tuple(float(inspection_view[name])
                        for name in ('x', 'y', 'z', 'roll', 'pitch', 'yaw'))
            if gate.advance(key):
                self.get_logger().info(
                    f'inspection_view_advanced view_idx={getattr(self, "_inspection_arrived_index", self.view_idx)} '
                    f'pose={key} cursor={self.view_idx}')

    def _dwell_engage(self):
        'settle/engage dwell 窗内逐次重查 engage（0.25s 节拍）。'
        settle = float(self.inspect['settle_sec'])
        dwell = max(settle, float(self.cfg.get('aim', {}).get(
            'engage_dwell_sec', 1.5)))
        if self.prediction_readiness_enabled:
            dwell = max(dwell, self.prediction_readiness_stop_wait_s)
        dl = time.monotonic() + dwell
        self._engage_deadline_mono = dl
        last_pending = None
        while True:
            self._prune_pests()
            if self._active_aimable_pids():
                self._build_kill_queue()
                self.state = 'kill_queue'
                return True
            now = time.monotonic()
            scheduling = (getattr(self, 'prediction_readiness_enabled', False) and
                          getattr(self, 'prediction_readiness_schedule_enabled', False))
            if scheduling:
                pending = self._active_aimable_pids(require_prediction_ready=False)
                if pending:
                    selected = prioritize_ready_pids(
                        pending, {pid: self._prediction_readiness_snapshot(
                            pid, now, epoch='queue')
                                  for pid in pending})
                    signature = tuple((pid, tuple(selected['blockers'][pid]))
                                      for pid in selected['pending'])
                    if signature != last_pending:
                        self.get_logger().info('PREDICTION_QUEUE_WAIT ' + json.dumps({
                            'pending_pids': selected['pending'],
                            'blockers': selected['blockers'],
                            'budget_remaining_s': max(0.0, dl - now),
                        }, sort_keys=True))
                        last_pending = signature
            if now >= dl:
                return False
            time.sleep(min(0.25, dl - now))

    def _seq_confirmed_lock(self, pid):
        '返回可作开火锚点的决策锁 np 数组，或 None。'
        t = self.last_real_obs_time.get(pid)
        base = self._seq_still_ros
        if t is None:
            self.lock_diagnostics[pid] = 'no_real_observation'
            return None
        if base is not None and t < base:
            self.lock_diagnostics[pid] = 'observation_before_stationary_epoch'
            return None
        if self.lock_gate_enabled:
            now = self.get_clock().now().nanoseconds * 1e-9
            if base is None:
                self.lock_diagnostics[pid] = 'no_stationary_epoch'
                return None
            point, reason = consistent_lock(
                self.lock_observations.get(pid, ()), now,
                base.nanoseconds * 1e-9,
                window_s=self.lock_gate['window_s'],
                min_samples=self.lock_gate['min_samples'],
                tolerance_m=self.lock_gate['tolerance_m'])
            self.get_logger().info(f'lock_consistency pest{pid}: {reason}')
            self.lock_diagnostics[pid] = reason
            return None if point is None else np.array(point)
        p = self.active_pests.get(pid)
        self.lock_diagnostics[pid] = (
            'accepted_legacy' if p is not None else 'no_cached_position')
        return None if p is None else np.array(p)

    def _decision_hold_eligible(self, pid):
        'decision-位 重获取资格。虫 active、有 real-obs 位 snapshot，且存在'
        if pid not in self.active_pests:
            return False
        if self.last_real_obs_pos.get(pid) is None:
            return False
        tried = self._dec_hold_tried_epoch.get(pid)
        if tried is None:
            return True
        t = self.last_real_obs_time.get(pid)
        return t is not None and t > tried

    def _decision_hold(self, pid, log):
        '移臂到正对虫 last_real_obs_pos 的成像 hold 位（standoff'
        ref = self.last_real_obs_pos.get(pid)
        if ref is None or pid not in self.active_pests:
            return 'stale', None
        log['decision_hold'] = True

        def _mark_tried():
            self._dec_hold_tried_epoch[pid] = self.get_clock().now()
        self.get_logger().info(
            f'pest{pid}: decision-位 hold attempt (standoff '
            f'{self.dec_hold_standoff:.3f}) toward last_real_obs '
            f'({ref[0]:.3f},{ref[1]:.3f},{ref[2]:.3f})')
        target = self._aim_pose(pid, ref, standoff=self.dec_hold_standoff)
        if target is None:
            _mark_tried()
            return 'no_aim', None
        ok, msg, wall_pre, ttraj0, _nwp = self._call_plan_ext(
            target, planner='', plan_timeout_sec=0.0)
        log['n_plan'] += 1
        if not ok:
            self.get_logger().warn(
                f'pest{pid}: decision-位 plan fail ({msg})')
            _mark_tried()
            return 'plan_fail', None
        log['ttraj0'] = ttraj0
        log['wall_pre'] = wall_pre
        t_e0 = self._sim_t()
        okE, msgE, _ew = self._call_execute_ext()
        log['exec_wall'] = self._sim_t() - t_e0
        log['n_exec'] += 1
        if not okE:
            self.get_logger().warn(
                f'pest{pid}: decision-位 exec fail ({msgE})')
            _mark_tried()
            return 'exec_fail', None

        self._mark_still()
        self._seq_still_ros = self._stop_ros
        dl = time.monotonic() + self.dec_hold_sec
        while True:
            self._prune_pests()
            lock = self._seq_confirmed_lock(pid)
            if lock is not None:
                _mark_tried()
                return 'ok', lock
            if pid not in self.active_pests:
                break
            if time.monotonic() >= dl:
                break
            time.sleep(0.25)
        log['hold_lock_reason'] = self.lock_diagnostics.get(pid, 'not_checked')
        log['hold_exit_reason'] = (
            'target_inactive' if pid not in self.active_pests else 'hold_budget_elapsed')
        self.get_logger().warn(
            f'pest{pid}: decision hold failed: {log["hold_exit_reason"]}; '
            f'last_lock_reason={log["hold_lock_reason"]}')
        _mark_tried()
        return 'stale', None

    def _prediction_readiness_snapshot(self, pid, now=None, epoch='aim'):
        """Return the shared readiness contract for an explicit stop epoch."""
        if now is None:
            now = time.monotonic()
        if epoch == 'queue':

            stop = self._stop_ros
        elif epoch == 'aim':

            stop = self._seq_still_ros
        else:
            raise ValueError(f'unknown prediction readiness epoch: {epoch}')
        stop_ns = stop.nanoseconds if stop is not None else None
        kf = self.kalman.get(pid)
        history = kf.hist if kf is not None else ()
        return readiness_snapshot(
            self.real_obs_frames.get(pid, ()), stop_ns, history, now,
            self.model_hist_s, self._age_s(self.last_real_obs_time.get(pid)),
            self.active_timeout, min_model_span_s=MODEL_MINSPAN_S)

    def _active_aimable_pids(self, require_prediction_ready=None):
        """active 且未被逃逸豁免的 pid（豁免中的不拦螺旋前进）。"""
        gate = getattr(self, 'view_attempt_gate', None)
        pids = [p for p in list(self.active_pests.keys())
                if not self._on_aim_cooldown(p)
                and (gate is None or gate.eligible(p))
                and (not getattr(self, 'fresh_stop_observation_enabled', False) or (
                    self._stop_ros is not None
                    and self.last_real_obs_pos.get(p) is not None
                    and (t := self.last_real_obs_time.get(p)) is not None
                    and t >= self._stop_ros
                    and self._age_s(t) <= self.active_timeout))]
        if require_prediction_ready is None:
            require_prediction_ready = (
                getattr(self, 'prediction_readiness_enabled', False) and
                getattr(self, 'prediction_readiness_schedule_enabled', False))
        if require_prediction_ready:
            now = time.monotonic()
            return [pid for pid in pids
                    if self._prediction_readiness_snapshot(
                        pid, now, epoch='queue')['ready']]
        return pids

    def _build_kill_queue(self):

        try:
            bx, by = self._cur_base_xyz()
        except TransformException:
            bx, by = 0.0, 0.0
        pids = self._active_aimable_pids()
        pids.sort(key=lambda p: (self.active_pests[p][0] - bx) ** 2 +
                                (self.active_pests[p][1] - by) ** 2)
        self.kill_queue = pids[:int(self.cfg['kill']['max_pests'])]

        if self._stop_ros is not None:
            self._seq_still_ros = self._stop_ros
        self.get_logger().info(f'kill queue (near->far): {self.kill_queue}')

    def _do_kill_queue(self):
        self._prune_pests()

        gate = getattr(self, 'view_attempt_gate', None)
        before = list(self.kill_queue)
        self.kill_queue = [p for p in self.kill_queue if p in self.active_pests
                           and (gate is None or gate.eligible(p))]
        dropped = sorted(set(before) - set(self.kill_queue))
        if dropped:
            self.get_logger().info('kill_queue_filter ' + json.dumps({
                'dropped': [{'pid': p, 'reason': 'inactive_after_prune'
                             if p not in self.active_pests else 'deferred_until_new_view'}
                            for p in dropped],
                'remaining': list(self.kill_queue), 'view_idx': self.view_idx,
            }, sort_keys=True))
        if not self.kill_queue:
            self.get_logger().info('kill queue empty; resume inspection')
            self.state = 'next_view'
            return
        scheduling = (getattr(self, 'prediction_readiness_enabled', False) and
                      getattr(self, 'prediction_readiness_schedule_enabled', False))
        if scheduling:
            deadline = self._engage_deadline_mono
            while True:
                if self._experiment_terminal():
                    self.state = 'done'
                    return
                now = time.monotonic()
                snapshots = {
                    pid: self._prediction_readiness_snapshot(
                        pid, now, epoch='queue') for pid in self.kill_queue}
                selected = prioritize_ready_pids(self.kill_queue, snapshots)
                if selected['ready']:

                    self.current_kill_pid = selected['ready'][0]
                    self.state = 'aim'
                    return
                remaining = (deadline - now) if deadline is not None else 0.0
                if deadline is None or remaining <= 0:
                    self.get_logger().info('PREDICTION_QUEUE_WAIT ' + json.dumps({
                        'phase': 'kill_queue_budget_elapsed',
                        'pending_pids': selected['pending'],
                        'blockers': selected['blockers'],
                        'budget_remaining_s': max(0.0, remaining),
                    }, sort_keys=True))
                    self.current_kill_pid = None
                    self.kill_queue = []
                    self.state = 'done' if self._experiment_terminal() else 'next_view'
                    return
                self.get_logger().info('PREDICTION_QUEUE_WAIT ' + json.dumps({
                    'phase': 'kill_queue_wait',
                    'pending_pids': selected['pending'],
                    'blockers': selected['blockers'],
                    'budget_remaining_s': remaining,
                }, sort_keys=True))
                time.sleep(min(0.1, remaining))
                self._prune_pests()
                self.kill_queue = [
                    pid for pid in self.kill_queue
                    if pid in self.active_pests and
                    (gate is None or gate.eligible(pid))]
                if not self.kill_queue:
                    self.get_logger().info('kill queue empty; resume inspection')
                    self.state = 'next_view'
                    return
        self.current_kill_pid = self.kill_queue[0]
        self.state = 'aim'

    def _do_aim(self):
        if getattr(self, 'scene_sync_enabled', False) and not self._sync_scene_coordinates():
            return
        pid = self.current_kill_pid

        anchor = self._seq_confirmed_lock(pid)
        if anchor is None:

            if (self.aim_mode == 'current' and self.dec_hold_enable
                    and self._decision_hold_eligible(pid)):
                log = self._new_aim_log(pid)
                self._aim_log = log
                kind, lock = self._decision_hold(pid, log)
                log['hold_outcome'] = kind
                if kind == 'ok':
                    log['hold_lock_reason'] = self.lock_diagnostics.get(pid)
                if kind == 'ok':
                    log['decision_hold'] = True
                    self.get_logger().info(
                        f'pest{pid}: decision-位 lock re-acquired at hold '
                        f'(standoff {self.dec_hold_standoff:.3f}); fire')

                    self._do_aim_current(pid, lock, log)
                    return

                self.get_logger().warn(
                    f'pest{pid}: decision-位 hold -> {kind}; drop')
                self._skip_pid(pid)
                self._end_aim(log, kind)
                return
            log = self._new_aim_log(pid)
            self._aim_log = log
            self.get_logger().warn(
                f'pest{pid}: aim lock NOT confirmed at decision stop '
                f'(transit/stale); drop')
            self._skip_pid(pid)
            self._end_aim(log, 'stale')
            return
        if self.aim_mode == 'current':
            self._do_aim_current(pid, anchor)
        else:
            self._do_aim_predict(pid)

    def _skip_pid(self, pid):
        """跳过当前虫并回 kill_queue（从队列移除该 pid）。"""
        self.kill_queue = [p for p in self.kill_queue if p != pid]
        self.current_kill_pid = None
        self.state = 'kill_queue'

    def _age_s(self, stamp):
        if stamp is None:
            return None
        return (self.get_clock().now() - stamp).nanoseconds * 1e-9

    def _stale_diag(self, pid):
        """Read-only snapshot explaining whether a target is observable now."""
        tf_age = self._age_s(self.active_pest_time.get(pid))
        real_age = self._age_s(self.last_real_obs_time.get(pid))
        base = self._seq_still_ros
        real_t = self.last_real_obs_time.get(pid)
        if pid not in self.active_pests:
            reason = 'not_active'
        elif real_t is None:
            reason = 'no_real_obs'
        elif base is not None and real_t < base:
            reason = 'real_obs_before_decision_stop'
        elif real_age is not None and real_age > self.active_timeout:
            reason = 'real_obs_old'
        else:
            reason = 'fresh_or_non_stale'
        return {
            'tf_age_s': tf_age,
            'real_obs_age_s': real_age,
            'stale_reason': reason,
            'active_pid_count': len(self.active_pests),
            'visible_pids': ','.join(str(x) for x in sorted(self.active_pests)),
        }

    def _stamp_aim_diag(self, log, prefix=''):
        if log is None:
            return
        pid = log.get('pid')
        if pid is None:
            return
        diag = self._stale_diag(pid)
        for key, value in diag.items():
            log[f'{prefix}{key}'] = value

    def _new_aim_log(self, pid):
        self._aim_attempt_n += 1
        log = {'pid': pid, 'mode': self.aim_mode,
               'attempt_id': self._aim_attempt_n, 'record_kind': 'attempt_outcome',
               't_aim_s': self._sim_t(), 'outcome': None, 'killed': None,
                'kalman_cold': False, 'reuse': None, 'real_plan_fail': False,
                'trigger': None, 'replan_count': 0,
                'geometry_uncertainty_record_only': getattr(
                    self, 'geometry_uncertainty_record_only', False),
                'lateral_sigma_m': getattr(self, 'lateral_sigma_m', None),
                'lateral_coverage_k': getattr(self, 'lateral_coverage_k', None),
                'arrival_consistency_enabled': getattr(self, 'arrival_consistency_enabled', False),
                'arrival_consistency_reason': None, 'arrival_consistency_calls': 0,
                'arrival_consistency_corrections': 0, 'arrival_clock_wall_per_sim': None,
                'arrival_target_shift_m': None, 'ttraj_exec': None,
                'n_plan': 0, 'n_exec': 0,
                'initial_plan_retry_enabled': self.initial_plan_retry_enabled,
                'initial_plan_retry_calls': 0,
                'predict_plan_retry_enabled': getattr(self, 'predict_plan_retry_enabled', False),
                'predict_plan_retry_calls': 0, 'predict_plan_final_message': None,
                'prediction_readiness_enabled': self.prediction_readiness_enabled,
                'prediction_readiness_schedule_enabled': getattr(
                    self, 'prediction_readiness_schedule_enabled', False),
                'prediction_readiness_stop_wait_s': self.prediction_readiness_stop_wait_s,
                'prediction_gate_ready': None, 'prediction_gate_reason': None,
                'prediction_gate_real_frames': None,
                'prediction_gate_model_window': None,
                'prediction_gate_model_span_s': None,
                'prediction_gate_wait_s': None,
                'prefire_recheck_enabled': self.prefire_recheck_enabled,
                'prefire_recheck_reason': None,
                'prefire_recheck_count': None,
                'prefire_recheck_wait_s': None,
                'prefire_recheck_lateral_m': None,
                'prefire_recheck_limit_m': None,
                'prefire_observation_only_enabled': self.prefire_observation_only_enabled,
                'prefire_visual_refine_enabled': self.prefire_visual_refine_enabled,
                'local_servo_tracking_enabled': getattr(self, 'local_servo_tracking_enabled', False),
                'local_servo_gain': getattr(self, 'local_servo_gain', None),
                'local_servo_fire_cap_m': getattr(self, 'local_servo_fire_cap_m', None),
                'local_servo_reason': None, 'local_servo_samples': 0,
                'local_servo_prefire_s': None, 'local_servo_fire_lateral_m': None,
                'prefire_visual_refine_local_enabled': getattr(
                    self, 'prefire_visual_refine_local_enabled', False),
                'prefire_visual_refine_reason': None,
                'prefire_visual_refine_target': None,
                'prefire_visual_refine_original_target': None,
                'prefire_visual_refine_offset_m': None,
                'prefire_visual_refine_max_offset_m': self.prefire_visual_refine_max_offset_m,
                'prefire_visual_refine_spread_m': None,
                'prefire_visual_refine_plan_calls': 0,
                'prefire_visual_refine_post_reason': None,
                'prefire_visual_refine_post_lateral_m': None,
                'prefire_visual_refine_fire_stop_reason': None,
                'prefire_observation_reason': None,
                'prefire_observation_count': None,
                'prefire_observation_wait_s': None,
                'prefire_observation_newest_age_s': None,
                'prefire_source_topic_messages': None,
                'prefire_source_pid_frames': None,
                'prefire_source_postarrival_frames': None,
                'prefire_source_newest_stamp_ns': None,
                'prefire_arrival_ns': None,
                'prefire_now_ns': None,
                'anchor': None, 'v': None, 'p_pred': None,
                'p_meas_dec': None, 'p_meas_arr': None,
                'arr_refined': False,
                'pest_gz_arr': None, 'tip_arr': None,
                'd_tip_pest': None, 'inside_hit': None, 'd_pred_meas': None,
                'tplan_e': None, 'texec_e': None, 'ttotal_e': None,
                'ttraj0': None, 'wall_pre': None, 'wall_real': None,
                'exec_wall': None, 't_arrive_s': None,

                'gz_read_dt_s': None, 't_arrive_epoch': None,
                't_fire_sim': None, 'fire_dur_s': None,
                'decision_hold': False,
                'initial_lock_reason': self.lock_diagnostics.get(pid, 'not_checked'),
                'hold_lock_reason': None, 'hold_exit_reason': None,
                'hold_outcome': None,
                'tf_age_s': None, 'real_obs_age_s': None,
                'stale_reason': None, 'active_pid_count': None,
                'visible_pids': None,
                'end_tf_age_s': None, 'end_real_obs_age_s': None,
                'end_stale_reason': None, 'end_active_pid_count': None,
                'end_visible_pids': None}
        self._stamp_aim_diag(log)
        return log

    def _publish_fire_target(self, pid, anchor):
        """#140 决策锁贯穿：把 aim 决策冻结的世界系携带锚点（log['p_pred']）下发
        laser_kill 作判杀参考位。pid=-1 = 清空（fire OFF）。"""
        m = PestFireTarget()
        m.id = int(pid)
        if anchor is not None:
            m.px, m.py, m.pz = (float(anchor[0]), float(anchor[1]),
                                float(anchor[2]))
        self.fire_target_pub.publish(m)

    def _open_fire(self, pid):
        log = self._aim_log
        with self._trial_lock:
            if log is not None and log.get('pid') == pid:
                log['t_fire_sim'] = self._sim_t()
                candidates = self._fired_trial_logs.setdefault(pid, [])
                if not any(log is item for item in candidates):
                    candidates.append(log)

        anchor = log.get('selected_plan_target') if log else None
        source = 'selected_plan_target'
        if anchor is None:
            anchor = log.get('p_pred') if log else None
            source = 'p_pred'
        if log is not None:
            log['fire_target_anchor_source'] = source
        self._publish_fire_target(pid, anchor)
        self.get_logger().info(f'pest{pid}: aimed at 0.30 standoff, opening laser')
        self.pending_killed = {pid}
        self._fire_start = self.get_clock().now()
        self.state = 'fire'
        opened = self._call_fire(True)
        if self._experiment_terminal():
            self.state = 'done'
            return
        if not opened and pid in self.pending_killed:
            self._publish_fire_target(-1, None)
            self._call_fire(False)
            self._end_aim(log, 'runtime_error', killed=False)
            self.pending_killed.discard(pid)
            self.state = 'error'
            self._finish_experiment_runtime_error('fire_service_failed')

    def _do_aim_current(self, pid, anchor=None, log=None):
        '基线直瞄：默认启发式规划器 + execute（行为同旧 _do_aim），'
        if log is None:
            log = self._new_aim_log(pid)
            self._aim_log = log
        if anchor is None:
            anchor = self._seq_confirmed_lock(pid)
        if anchor is None:
            self.get_logger().warn(f'pest{pid}: gone before aim; skip')
            self._skip_pid(pid)
            self._end_aim(log, 'lost')
            return
        target = self._aim_pose(pid, anchor)
        if target is None:
            self.get_logger().warn(f'pest{pid}: cannot compute aim; skip')
            self._skip_pid(pid)
            self._end_aim(log, 'no_aim')
            return
        log['p_meas_dec'] = anchor
        log['p_pred'] = anchor
        ok, msg, wall_pre, ttraj0, _nwp = self._call_plan_ext(
            target, planner='', plan_timeout_sec=0.0)
        log['n_plan'] = 1
        if not ok:
            self.get_logger().warn(f'pest{pid}: aim plan fail ({msg}); skip')
            self._skip_pid(pid)
            self._end_aim(log, 'plan_fail')
            return
        log['ttraj0'] = ttraj0
        log['wall_pre'] = wall_pre
        t_e0 = self._sim_t()
        okE, msgE, _ew = self._call_execute_ext()
        log['exec_wall'] = self._sim_t() - t_e0
        log['n_exec'] = 1
        if not okE:
            self.get_logger().warn(f'pest{pid}: aim exec fail ({msgE}); skip')
            self._skip_pid(pid)
            self._end_aim(log, 'exec_fail')
            return
        self._record_arrival(pid, log, anchor)
        if getattr(self, 'prefire_observation_only_enabled', False):
            if getattr(self, 'prefire_visual_refine_enabled', False):
                if self._visual_refine_before_fire(
                        pid, log, self.get_clock().now().nanoseconds):
                    self._open_fire(pid)
                return
            check = self._wait_prefire_observation(
                pid, self.get_clock().now().nanoseconds)
            self._log_prefire_observation(log, pid, check)
            if not check['ready']:
                self._skip_pid(pid)
                self._end_aim(log, 'stale')
                return
            self._open_fire(pid)
            return
        if self.prefire_recheck_enabled:
            arrival_ns = self.get_clock().now().nanoseconds
            check = self._wait_prefire_recheck(pid, arrival_ns)
            log.update(prefire_recheck_reason=check['reason'],
                       prefire_recheck_count=check['count'],
                       prefire_recheck_wait_s=check['wait_s'],
                       prefire_recheck_lateral_m=check.get('lateral_m'),
                       prefire_recheck_limit_m=check.get('lateral_limit_m'))
            self.get_logger().info('PREFIRE_RECHECK ' + json.dumps(
                dict(pid=pid, **check), sort_keys=True))
            if prefire_action(check, False, 0, 0) != 'fire':
                self._skip_pid(pid)
                self._end_aim(log, 'prefire_veto' if check['ready'] else 'stale')
                return
        self._open_fire(pid)

    def _wait_prediction_readiness(self, pid):
        start = time.monotonic()
        deadline = self._engage_deadline_mono
        stop = self._seq_still_ros
        while True:
            self._prune_pests()
            now = time.monotonic()
            snapshot = self._prediction_readiness_snapshot(pid, now, epoch='aim')
            ready = snapshot['ready']
            if ready:
                reason = 'ready'
            elif self._experiment_terminal():
                reason = 'experiment_terminal'
            elif (pid not in self.active_pests and
                  self.prediction_readiness_stop_wait_s <= 0):
                reason = 'target_inactive'
            elif stop is None or deadline is None:
                reason = 'no_dwell_budget'
            elif now >= deadline:
                reason = 'engage_dwell_elapsed'
            else:
                time.sleep(min(0.1, deadline - now))
                continue
            return dict(ready=ready, reason=reason,
                        blockers=snapshot['blockers'],
                        real_frames=snapshot['real_frames'],
                        model_samples=snapshot['model_samples'],
                        model_window_count=snapshot['model_window_count'],
                        model_window_span_s=snapshot['model_window_span_s'],
                        wait_s=time.monotonic() - start)

    def _wait_prefire_recheck(self, pid, arrival_ns):
        start = time.monotonic()
        deadline = start + self.prefire_recheck_wait_s
        result = dict(ready=False, allow=False,
                      reason='insufficient_fresh_observations', count=0)
        while not self._experiment_terminal():
            now_ns = self.get_clock().now().nanoseconds
            observations = self.prefire_observations.get(pid, ())
            recent_count = sum(
                arrival_ns < stamp <= now_ns and
                now_ns - stamp <= int(self.tf_stale_s * 1_000_000_000)
                for stamp, _ in observations)
            if recent_count >= self.reobserve_consecutive:
                try:
                    tip_tf = self._lookup('world', self.tip_frame, timeout=0.05)
                    stamp = tip_tf.header.stamp
                    tip_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
                    tip_age_s = (now_ns - tip_ns) * 1e-9
                    if not 0 <= tip_age_s <= self.tf_stale_s:
                        result = dict(ready=False, allow=False,
                                      reason='stale_tip_tf', count=recent_count)
                    else:
                        tip_matrix = tf_to_matrix(tip_tf)
                        result = prefire_decision(
                            observations, arrival_ns, now_ns,
                            tip_matrix[:3, 3], tip_matrix[:3, 2],
                            self.target_width_m, self.lateral_sigma_m,
                            self.lateral_coverage_k, self.depth_min_m,
                            self.depth_max_m, self.reobserve_consecutive,
                            self.tf_stale_s)
                except TransformException:
                    result = dict(ready=False, allow=False,
                                  reason='missing_tip_tf', count=recent_count)
            else:
                result = dict(ready=False, allow=False,
                              reason='insufficient_fresh_observations',
                              count=recent_count)
            if result['ready'] or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        return dict(result, wait_s=time.monotonic() - start)

    def _wait_prefire_observation(self, pid, arrival_ns, deadline=None):
        start = time.monotonic()
        if deadline is None:
            deadline = start + self.prefire_observation_wait_s
        while True:
            now_ns = self.get_clock().now().nanoseconds
            if getattr(self, 'local_servo_tracking_enabled', False):
                observed = source_target(
                    tuple(self.prefire_source_positions.get(pid, ())), arrival_ns, now_ns,
                    self.reobserve_consecutive, self.tf_stale_s)
                if getattr(self, '_d1', None) is not None:
                    self._d1.emit('source_gate', lambda: dict(gate_site='prefire_wait', target=pid, source_stamp=(observed.get('source_stamps_ns') or [None])[-1], sim_ns=now_ns, arrival_ns=arrival_ns, result=dict(observed), generation=getattr(self,'_scene_generation',None), attempt=getattr(self,'_aim_attempt_n',None), command_state=getattr(self,'state',None)))
                result = dict(ready=observed['ready'], reason=observed['reason'],
                              count=observed['count'],
                              newest_source_age_s=observed.get('newest_age_s'),
                              source_stamps_ns=observed.get('source_stamps_ns', []))
                if observed['ready'] and observed['spread_m'] > self.target_width_m:
                    result.update(ready=False, reason='inconsistent_source_positions',
                                  spread_m=observed['spread_m'])
            else:
                result = observation_readiness(
                    tuple(self.prefire_source_frames.get(pid, ())), arrival_ns, now_ns,
                    self.reobserve_consecutive, self.tf_stale_s)
            if self._experiment_terminal():
                result.update(ready=False, reason='experiment_terminal')
            if result['ready'] or result['reason'] == 'experiment_terminal' or time.monotonic() >= deadline:
                frames = tuple(self.prefire_source_frames.get(pid, ()))
                return dict(result, wait_s=time.monotonic() - start,
                            source_topic_messages=self.source_obs_received_total,
                            source_pid_frames=len(frames),
                            source_postarrival_frames=sum(
                                arrival_ns < stamp <= now_ns for stamp in frames),
                            source_newest_stamp_ns=max(frames) if frames else None,
                            arrival_ns=arrival_ns, now_ns=now_ns)
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    def _log_prefire_observation(self, log, pid, check):
        log.update(prefire_observation_reason=check['reason'],
                   prefire_observation_count=check['count'],
                   prefire_observation_wait_s=check['wait_s'],
                   prefire_observation_newest_age_s=check['newest_source_age_s'],
                   prefire_source_topic_messages=check['source_topic_messages'],
                   prefire_source_pid_frames=check['source_pid_frames'],
                   prefire_source_postarrival_frames=check['source_postarrival_frames'],
                   prefire_source_newest_stamp_ns=check['source_newest_stamp_ns'],
                   prefire_arrival_ns=check['arrival_ns'],
                   prefire_now_ns=check['now_ns'])
        self.get_logger().info('PREFIRE_OBSERVATION ' + json.dumps(
            dict(pid=pid, **check), sort_keys=True))

    def _servo_track_and_fire(self, pid, log, arrival_ns):
        owned = started = False
        start_requested = False
        opened_wall = None
        begin = time.monotonic()
        handoff_begin = begin
        first_sample_logged = False
        last_record = 0.

        def record_phase(phase, phase_begin, **details):
            self.get_logger().info('LOCAL_SERVO_PHASE ' + json.dumps(dict(
                pid=pid, phase=phase, arrival_ns=arrival_ns,
                sim_ns=self.get_clock().now().nanoseconds,
                system_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
                wall_s=time.monotonic()-phase_begin,
                handoff_wall_s=time.monotonic()-handoff_begin, **details), sort_keys=True))

        def publish(linear=(0., 0., 0.), angular=(0., 0., 0.)):
            command = TwistStamped()
            command.header.stamp = self.get_clock().now().to_msg()
            command.header.frame_id = 'base_link'
            command.twist.linear.x, command.twist.linear.y, command.twist.linear.z = map(float, linear)
            command.twist.angular.x, command.twist.angular.y, command.twist.angular.z = map(float, angular)
            self.local_twist_pub.publish(command)

        def veto(reason):
            log['local_servo_reason'] = reason
            log['prefire_visual_refine_reason'] = 'local_servo_' + reason
            self.get_logger().warn(f'pest{pid}: local Servo veto: {reason}')
            self._publish_fire_target(-1, None)
            if not self._call_fire(False):
                self._halt_motion('local tracking fire-off unconfirmed')
                return
            self.pending_killed.discard(pid)
            self._skip_pid(pid)
            self._end_aim(log, 'prefire_veto', killed=False)

        try:
            start_requested = True
            started = self._motion_trigger(self.local_tracking_clients['local_servo/start_servo'], 15.)
            record_phase('start_servo', handoff_begin, success=started)
            if not started:
                veto('servo_start_failed')
                return
            begin = time.monotonic()
            deadline = begin + self.prefire_observation_wait_s
            initial = self._wait_prefire_observation(pid, arrival_ns, deadline=deadline)
            record_phase('source_wait', begin, ready=initial['ready'], reason=initial.get('reason'))
            self._log_prefire_observation(log, pid, initial)
            if not initial['ready']:
                veto(initial['reason'])
                return
            acquire_begin = time.monotonic()
            acquire_end = min(deadline, acquire_begin + 3.)
            while not owned and time.monotonic() < acquire_end:
                owned = self._motion_trigger(self.local_tracking_clients['acquire_local_control'])
                if not owned:
                    time.sleep(.05)
            record_phase('acquire_local_control', acquire_begin, success=owned)
            if not owned:
                veto('local_acquisition_failed')
                return
            while rclpy.ok():
                if opened_wall is not None and pid not in self.pending_killed:
                    self._do_fire()
                    return
                if self._experiment_terminal():
                    self.state = 'done'
                    return
                if opened_wall is None and time.monotonic() >= deadline:
                    veto(log.get('local_servo_wait_reason', 'correction_deadline'))
                    return
                if not self._motion_trigger(self.local_tracking_clients['local_control_active'], .15):
                    veto('local_control_unconfirmed')
                    return
                if opened_wall is not None:
                    self._do_fire()
                    if self.state != 'fire':
                        return
                    if time.monotonic()-opened_wall > 5.*float(self.cfg['kill']['wait_killed_timeout'])+5.:
                        veto('fire_wall_deadline')
                        return
                try:
                    tip_tf = self._lookup('world', self.tip_frame, timeout=.02)
                    stamp = tip_tf.header.stamp
                    tip_ns = stamp.sec*1_000_000_000+stamp.nanosec
                    now_ns = self.get_clock().now().nanoseconds
                    causal_query = tip_ns > now_ns
                    if causal_query:
                        tip_tf = self._lookup('world', self.tip_frame, timeout=.02, stamp_ns=now_ns)
                        stamp = tip_tf.header.stamp
                        tip_ns = stamp.sec*1_000_000_000+stamp.nanosec
                    if not 0 <= (now_ns-tip_ns)*1e-9 <= self.tf_stale_s:
                        raise ValueError('stale_tip_tf')
                    tip = tf_to_matrix(tip_tf)
                    tool = tf_to_matrix(self._lookup('world', 'tool0', timeout=.02, stamp_ns=tip_ns))
                    base = tf_to_matrix(self._lookup('world', 'base_link', timeout=.02, stamp_ns=tip_ns))
                    now_ns = self.get_clock().now().nanoseconds
                    if not 0 <= (now_ns-tip_ns)*1e-9 <= self.tf_stale_s:
                        raise ValueError('stale_tip_tf')
                    sample = tracking_sample(
                        tuple(self.prefire_source_positions.get(pid, ())), arrival_ns, now_ns,
                        tip, tool[:3, 3], width=self.target_width_m,
                        sigma=self.lateral_sigma_m, k=self.lateral_coverage_k,
                        cap=self.lateral_replan_cap_m, fresh_s=self.tf_stale_s,
                        count=self.reobserve_consecutive, depth_min=self.depth_min_m,
                        depth_max=self.depth_max_m, standoff=float(self.laser_cfg['standoff']),
                        record_only=self.geometry_uncertainty_record_only,
                        capture=self.prefire_visual_refine_max_offset_m, gain=self.local_servo_gain,
                        fire_cap=getattr(self, 'local_servo_fire_cap_m', None))
                    if getattr(self, '_d1', None) is not None:
                        self._d1.emit('source_gate', lambda: dict(gate_site='servo_tracking', target=pid, source_stamp=(sample.get('source_stamps_ns') or [None])[-1], sim_ns=now_ns, arrival_ns=arrival_ns, result=dict(sample), generation=getattr(self,'_scene_generation',None), attempt=getattr(self,'_aim_attempt_n',None), command_state=getattr(self,'state',None)))
                except (TransformException, ValueError) as error:
                    veto('geometry_' + str(error))
                    return
                if not first_sample_logged:
                    record_phase('first_geometry', handoff_begin,
                                 valid=sample['valid'], reason=sample.get('reason'))
                    first_sample_logged = True
                if not sample['valid']:
                    if opened_wall is None and sample['reason'] in (
                            'insufficient_fresh_source_positions', 'inconsistent_source_positions'):

                        publish()
                        log['local_servo_wait_reason'] = sample['reason']
                        if time.monotonic()-last_record >= .1:
                            self.get_logger().info('LOCAL_SERVO_WAIT ' + json.dumps(
                                dict(pid=pid, sim_ns=now_ns, **sample), sort_keys=True))
                            last_record = time.monotonic()
                        time.sleep(min(.02, max(0., deadline-time.monotonic())))
                        continue
                    self.get_logger().warn('LOCAL_SERVO_VETO ' + json.dumps(
                        dict(pid=pid, sim_ns=now_ns, tip_stamp_ns=tip_ns, **sample),
                        sort_keys=True, allow_nan=False))
                    veto(sample['reason'])
                    return
                log.pop('local_servo_wait_reason', None)
                log['local_servo_samples'] += 1
                if time.monotonic()-last_record >= .1:
                    self.get_logger().info('LOCAL_SERVO_TRACK ' + json.dumps(
                        dict(pid=pid, sim_ns=now_ns, tip_stamp_ns=tip_ns,
                             tip_query='at_local_clock' if causal_query else 'latest',
                             firing=opened_wall is not None, **sample), sort_keys=True))
                    last_record = time.monotonic()
                if opened_wall is not None and not sample['aligned']:
                    diagnostic = dict(sample)
                    diagnostic.update(pid=pid, arrival_ns=arrival_ns, sim_ns=now_ns,
                                      tip_stamp_ns=tip_ns, firing=True,
                                      reason='fire_geometry_left_envelope',
                                      sample_reason=sample.get('reason'),
                                      tip_world=tip.tolist(),
                                      decision_monotonic_ns=time.monotonic_ns())
                    self.get_logger().warn('LOCAL_SERVO_VETO ' + json.dumps(
                        diagnostic, sort_keys=True, allow_nan=False))
                    veto('fire_geometry_left_envelope')
                    return
                rotation = base[:3, :3].T
                publish(rotation @ np.asarray(sample['linear']), rotation @ np.asarray(sample['angular']))
                if opened_wall is None and sample['aligned']:
                    log['local_servo_prefire_s'] = time.monotonic()-begin
                    log['local_servo_fire_lateral_m'] = sample['lateral_m']
                    log['local_servo_reason'] = 'three_source_frames_aligned'
                    log['prefire_visual_refine_reason'] = 'local_servo_aligned'
                    log['selected_plan_target'] = np.asarray(sample['position'])
                    self.get_logger().info('LOCAL_SERVO_FIRE_ADMISSION ' + json.dumps(
                        dict(pid=pid, sim_ns=now_ns, tip_stamp_ns=tip_ns,
                             **sample), sort_keys=True))
                    self._open_fire(pid)
                    if self.state != 'fire':
                        return
                    opened_wall = time.monotonic()
                time.sleep(.02)
        finally:
            publish()
            self._publish_fire_target(-1, None)
            off = self._call_fire(False)
            stopped = (not start_requested or self._motion_trigger(
                self.local_tracking_clients['local_servo/stop_servo'], 15.))
            if owned:
                self._motion_trigger(self.local_tracking_clients['release_local_control'])
            stop_end = time.monotonic()+4.
            idle = not owned
            while not idle and time.monotonic() < stop_end:
                idle = self._motion_trigger(self.motion_idle_cli)
                if not idle:
                    time.sleep(.05)
            if not (off and stopped and idle):
                self._halt_motion('local tracking shutdown unconfirmed')

    def _visual_refine_before_fire(self, pid, log, first_arrival_ns):
        if getattr(self, 'local_servo_tracking_enabled', False):
            self._servo_track_and_fire(pid, log, first_arrival_ns)
            return False

        def veto(reason, outcome='stale'):
            log['prefire_visual_refine_reason'] = reason
            self.get_logger().warn(f'pest{pid}: visual refine veto: {reason}')
            self._skip_pid(pid)
            self._end_aim(log, outcome)
            return False

        check = self._wait_prefire_observation(pid, first_arrival_ns)
        self._log_prefire_observation(log, pid, check)
        if not check['ready']:
            return veto('precorrection_' + check['reason'])
        now_ns = self.get_clock().now().nanoseconds
        observed = source_target(
            tuple(self.prefire_source_positions.get(pid, ())), first_arrival_ns, now_ns,
            self.reobserve_consecutive, self.tf_stale_s)
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('source_gate', lambda: dict(gate_site='precorrection', target=pid, source_stamp=(observed.get('source_stamps_ns') or [None])[-1], sim_ns=now_ns, arrival_ns=first_arrival_ns, result=dict(observed), generation=getattr(self,'_scene_generation',None), attempt=getattr(self,'_aim_attempt_n',None), command_state=getattr(self,'state',None)))
        if not observed['ready']:
            return veto('precorrection_' + observed['reason'])
        target = np.array(observed['position'])
        log['prefire_visual_refine_target'] = target
        log['prefire_visual_refine_spread_m'] = observed['spread_m']
        if observed['spread_m'] > self.target_width_m:
            return veto('precorrection_inconsistent_positions')
        previous = np.asarray(log.get('selected_plan_target', log.get('p_pred')),
                              dtype=float)
        if previous.shape != (3,) or not np.isfinite(previous).all():
            return veto('missing_original_aim_target')
        log['prefire_visual_refine_original_target'] = previous.copy()
        offset_m = float(np.linalg.norm(target - previous))
        log['prefire_visual_refine_offset_m'] = offset_m
        if offset_m > self.prefire_visual_refine_max_offset_m:
            return veto('correction_exceeds_short_range', 'prefire_veto')
        local = getattr(self, 'prefire_visual_refine_local_enabled', False)
        pose = (self._aim_pose(pid, target, preserve_roll=True) if local
                else self._aim_pose(pid, target))
        if pose is None:
            return veto('correction_pose_unavailable', 'no_aim')
        if local:
            response = self._call_plan_ext(
                pose, plan_timeout_sec=self.aim_plan_budget,
                plan_timeout=self.aim_plan_wait, local_correction=True)
            calls = 1
        elif self.predict_plan_retry_enabled:
            response, calls = plan_with_retry(
                lambda budget, wait: self._call_plan_ext(
                    pose, planner=self.aim_planner,
                    plan_timeout_sec=budget, plan_timeout=wait),
                self.aim_plan_budget, self.aim_plan_wait)
        else:
            response = self._call_plan_ext(
                pose, planner=self.aim_planner,
                plan_timeout_sec=self.aim_plan_budget,
                plan_timeout=self.aim_plan_wait)
            calls = 1
        log['prefire_visual_refine_plan_calls'] = calls
        log['n_plan'] += calls
        ok, msg, plan_wall, trajectory_s, waypoints = response
        log['prefire_visual_refine_plan_wall_s'] = plan_wall
        log['prefire_visual_refine_trajectory_s'] = trajectory_s
        log['prefire_visual_refine_waypoints'] = waypoints
        if not ok:
            return veto('correction_plan_' + str(msg), 'plan_fail')
        if local and (not math.isfinite(trajectory_s) or not 0 < trajectory_s <= 2.):
            return veto('correction_trajectory_budget', 'prefire_veto')
        self._arm_monitor(pid, {
            'p_ref': target, 'v_ref': np.zeros(3), 't_ref': self._sim_t(),
            'p_target': target, 'ttraj_exec': trajectory_s,
            'send_abort': self.aim_mode == 'predict_replan'})
        execute_start_sim = self._sim_t()
        ok, msg, execute_wall = self._call_execute_ext(
            exec_timeout=max(30.0, trajectory_s + 20.0))
        log['prefire_visual_refine_execute_wall_s'] = execute_wall
        log['prefire_visual_refine_execute_sim_s'] = self._sim_t() - execute_start_sim
        log['n_exec'] += 1
        monitor = self._disarm_monitor()
        if monitor and monitor.get('trigger') and log['trigger'] is None:
            log['trigger'] = monitor['trigger']
        if not ok:
            if (monitor and monitor.get('abort_sent') and
                    msg == 'execution aborted by /abort_execution'):
                return veto('correction_aborted_for_reobserve', 'prefire_veto')
            return veto('correction_execute_' + str(msg), 'exec_fail')
        log['selected_plan_target'] = target
        log['p_pred'] = target
        self._record_arrival(pid, log, target)
        second_arrival_ns = self.get_clock().now().nanoseconds
        post = self._wait_prefire_observation(pid, second_arrival_ns)
        log['prefire_visual_refine_post_reason'] = post['reason']
        if not post['ready']:
            return veto('postcorrection_' + post['reason'])
        now_ns = self.get_clock().now().nanoseconds
        try:
            tip_tf = self._lookup('world', self.tip_frame, timeout=0.05,
                                  stamp_ns=now_ns)
            now_ns = self.get_clock().now().nanoseconds
            stamp = tip_tf.header.stamp
            tip_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
            if not 0 <= (now_ns - tip_ns) * 1e-9 <= self.tf_stale_s:
                return veto('postcorrection_stale_tip_tf')
            tip_matrix = tf_to_matrix(tip_tf)
        except TransformException:
            return veto('postcorrection_missing_tip_tf')
        observed = source_target(
            tuple(self.prefire_source_positions.get(pid, ())), second_arrival_ns,
            now_ns, self.reobserve_consecutive, self.tf_stale_s)
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('source_gate', lambda: dict(gate_site='postcorrection', target=pid, source_stamp=(observed.get('source_stamps_ns') or [None])[-1], sim_ns=now_ns, arrival_ns=second_arrival_ns, result=dict(observed), generation=getattr(self,'_scene_generation',None), attempt=getattr(self,'_aim_attempt_n',None), command_state=getattr(self,'state',None)))
        if not observed['ready']:
            return veto('postcorrection_' + observed['reason'])
        if observed['spread_m'] > self.target_width_m:
            return veto('postcorrection_inconsistent_positions')
        point_gate = reuse_decision(
            tip_matrix[:3, 3], tip_matrix[:3, 2], observed['position'],
            self.target_width_m, 0.0, 0.0,
            self.depth_min_m, self.depth_max_m)
        log['prefire_visual_refine_post_lateral_m'] = point_gate.get('lateral_m')
        if not point_gate['allow']:
            return veto('postcorrection_point_' + point_gate['reason'],
                        'prefire_veto')
        log['prefire_visual_refine_reason'] = 'point_estimate_aligned'
        return True

    def _sample_arrival_clock(self):
        self.arrival_clock_rate.observe(
            self.tf_receiver.node.get_clock().now().nanoseconds, time.monotonic())

    def _arrival_forecast(self, pid, trajectory_sim_s, planning_lead_s):
        now = time.monotonic()
        rate = self.arrival_clock_rate.snapshot(now)
        if not rate['ready']:
            return dict(ready=False, reason='clock_' + rate['reason'])
        candidate = getattr(self, 'tcp_hcr_state', None)
        if candidate is not None:
            if pid not in self.active_pests:
                return dict(ready=False, reason='target_unavailable')
            now_ns = self.tf_receiver.node.get_clock().now().nanoseconds
            try:
                arrival_ns = estimated_arrival_ns(
                    now_ns, trajectory_sim_s, planning_lead_s, self.texec_c_s,
                    rate['wall_per_sim'])
            except ValueError:
                return dict(ready=False, reason='invalid_arrival_timing')
            forecast = candidate.forecast(pid, now_ns, arrival_ns, rate['epoch'])
            if forecast['ready']:
                horizon = (arrival_ns - now_ns) * 1e-9 * rate['wall_per_sim']
                forecast.update(
                    horizon_wall_s=horizon, expected_finish_wall_s=now+horizon,
                    clock_rate=rate, model_kind='source_cv',
                    uncertainty_radius_m=self.lateral_coverage_k
                    * forecast['predicted_position_sigma_max_m'],
                    risk_limit_m=self.tcp_hcr_risk_limit)
            return forecast
        kf = self.kalman.get(pid)
        if pid not in self.active_pests or kf is None or kf.p is None:
            return dict(ready=False, reason='visual_model_unavailable')
        horizon = (planning_lead_s + trajectory_sim_s * rate['wall_per_sim'] +
                   self.texec_c_s + self.sense_delay_s)
        predicted = kf.predict_model(horizon, now, hist_s=self.model_hist_s,
                                    ho_s=self.model_ho_s, eps=self.model_eps)
        if predicted is None or not np.isfinite(predicted).all():
            return dict(ready=False, reason='prediction_model_unavailable')
        return dict(ready=True, target=np.asarray(predicted).tolist(), epoch=rate['epoch'],
                    clock_rate=rate, horizon_wall_s=horizon, now_wall_s=now,
                    expected_finish_wall_s=now+horizon, model_kind=kf.last_kinds)

    def _turned_aim_pose(self, pose, pid, turn_rad):
        if pose is None:
            return None
        try:
            shoulder = tf_to_matrix(self._lookup('base_link', 'shoulder_link', timeout=.05))[:3, 3]
            transformed, diagnostic = shoulderward_pose(
                pose_to_matrix(*pose), self.T_plan_tip, shoulder,
                float(self.laser_cfg['standoff']), turn_rad)
        except (TransformException, ValueError) as error:
            self.get_logger().warn(f'pest{pid}: alternative aim unavailable: {error}')
            return None
        self.get_logger().info('AIM_DIRECTION_RETRY ' + json.dumps(dict(pid=pid, **diagnostic)))
        return [*map(float, transformed[:3, 3]), *map(float, matrix_to_rpy(transformed[:3, :3]))]

    def _call_initial_aim_direction_retry(self, pid, pose):
        selected = pose
        invocations = 0
        self._prediction_aim_turn_rad = 0.

        def call(budget, wait):
            nonlocal selected, invocations
            deadline = time.monotonic() + wait
            if invocations:
                selected = self._turned_aim_pose(pose, pid, math.pi/12)
                self._prediction_aim_turn_rad = math.pi/12
            invocations += 1
            if selected is None:
                return False, 'no aim', -1., -1., -1
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False, 'retry budget exhausted', -1., -1., -1
            return self._call_plan_ext(selected, planner=self.aim_planner,
                plan_timeout_sec=min(budget, remaining), plan_timeout=remaining,
                deadline_wall=deadline)

        response, calls = plan_with_retry(call, self.aim_plan_budget, self.aim_plan_wait)
        return response, calls, selected

    def _arrival_plan_call(self, pid, target, budget, wait):
        deadline = (time.monotonic() + wait
                    if (getattr(self, 'tcp_hcr_state', None) is not None or
                        getattr(self, 'aim_direction_retry_enabled', False)) else None)
        pose = self._aim_pose(pid, target)
        turn = getattr(self, '_prediction_aim_turn_rad', 0.)
        if getattr(self, 'aim_direction_retry_enabled', False) and turn:
            pose = self._turned_aim_pose(pose, pid, turn)
        if pose is None:
            return False, 'no aim', -1., -1., -1
        options = dict(planner=self.aim_planner, plan_timeout_sec=budget, plan_timeout=wait)
        if deadline is not None:
            options['deadline_wall'] = deadline
        return self._call_plan_ext(pose, **options)

    def _do_aim_predict(self, pid):
        '预测瞄准（predict / predict_replan 共用，按 aim_mode 区分监控是否中断）。'
        replan = self.aim_mode == 'predict_replan'
        time_consistent = getattr(self, 'tcp_hcr_state', None) is not None
        log = self._new_aim_log(pid)
        self._aim_log = log
        if self.prediction_readiness_enabled:
            readiness = self._wait_prediction_readiness(pid)
            log.update(prediction_gate_ready=readiness['ready'],
                       prediction_gate_reason=readiness['reason'],
                       prediction_gate_real_frames=readiness['real_frames'],
                       prediction_gate_model_window=readiness['model_window_count'],
                       prediction_gate_model_span_s=readiness['model_window_span_s'],
                       prediction_gate_wait_s=readiness['wait_s'])
            self.get_logger().info('PREDICTION_READINESS ' + json.dumps(
                dict(pid=pid, **readiness)))
            if not readiness['ready']:
                log['model_history_count'] = readiness['model_samples']
                log['model_history_reason'] = 'readiness_' + readiness['reason']
                if readiness['reason'] == 'experiment_terminal':
                    self._end_aim(log, 'timeout')
                    self.state = 'done'
                else:
                    self._skip_pid(pid)
                    self._end_aim(log, 'stale')
                return
        kf = self.kalman.get(pid)
        if pid not in self.active_pests:
            self.get_logger().warn(f'pest{pid}: gone before aim; skip')
            self._skip_pid(pid)
            self._end_aim(log, 'lost')
            return
        if kf is None or kf.p is None:
            if time_consistent:
                self._skip_pid(pid)
                self._end_aim(log, 'stale')
                return

            self.get_logger().warn(f'pest{pid}: kalman cold; direct-aim fallback')
            log['kalman_cold'] = True
            self._do_aim_current(pid, None, log)
            return

        def _best_pos(pid):
            """Control uses visual estimates; Gazebo truth is for arrival diagnostics."""
            m = self.active_pests.get(pid)
            if m is not None:
                return np.asarray(m)
            return None

        def _plan_target(target, allow_fallback):
            '规划到 target（世界系虫位），只 plan 不动臂；成功时 last_plan_'
            tp = self._aim_pose(pid, target)
            if tp is None:
                self._skip_pid(pid)
                self._end_aim(log, 'no_aim')
                return False, -1.0
            if self.predict_plan_retry_enabled:
                response, calls = plan_with_retry(
                    lambda budget, wait: self._call_plan_ext(
                        tp, planner=self.aim_planner, plan_timeout_sec=budget,
                        plan_timeout=wait), self.aim_plan_budget, self.aim_plan_wait)
                ok, msg, _w, tt, _n = response
                log['predict_plan_retry_calls'] = (
                    log.get('predict_plan_retry_calls', 0) + calls)
                if msg != 'planning failed' and not ok:
                    allow_fallback = False
            else:
                ok, msg, _w, tt, _n = self._call_plan_ext(
                    tp, planner=self.aim_planner,
                    plan_timeout_sec=self.aim_plan_budget,
                    plan_timeout=self.aim_plan_wait)
                calls = 1
            log['n_plan'] += calls
            log['predict_plan_retry_enabled'] = self.predict_plan_retry_enabled
            log['predict_plan_final_message'] = msg
            if not ok:
                if not allow_fallback:
                    self.get_logger().warn(f'pest{pid}: plan fail ({msg}); skip')
                    self._skip_pid(pid)
                    self._end_aim(log, 'plan_fail')
                    return False, -1.0
                self.get_logger().warn(
                    f'pest{pid}: real-plan fail ({msg}); exec preplan fallback')
                log['real_plan_fail'] = True
                return True, -1.0
            return True, tt

        attempt = 0
        while True:
            if attempt > 0 and getattr(self, 'scene_sync_enabled', False) and not self._sync_scene_coordinates():
                self._end_aim(log, 'runtime_error')
                self.state = 'error'
                return

            self._prune_pests()
            p_m = _best_pos(pid)
            if p_m is None:
                self.get_logger().warn(f'pest{pid}: gone during aim; skip')
                self._skip_pid(pid)
                self._end_aim(log, 'lost')
                return
            log['p_meas_dec'] = p_m

            final = replan and attempt >= self.replan_max
            if time_consistent and final:
                log['arrival_consistency_reason'] = 'source_prediction_replan_budget_exhausted'
                self._skip_pid(pid)
                self._end_aim(log, 'arrival_veto')
                return
            if getattr(self, 'arrival_consistency_enabled', False) and final:
                log['arrival_consistency_reason'] = 'final_direct_not_predicted'
                log['arrival_clock_wall_per_sim'] = None
                log['arrival_target_shift_m'] = None
                log['model_kind'] = 'final_visual_direct'

            self._prediction_aim_turn_rad = 0.
            preplan_pose = self._aim_pose(pid, p_m)
            cached_tip_pose = None
            if self.reuse_guard_enabled and preplan_pose is not None:
                cached_tip_pose = (self.T_world_base @
                    pose_to_matrix(*preplan_pose) @ self.T_plan_tip)
            if getattr(self, 'aim_direction_retry_enabled', False):
                preplan_start = time.monotonic()
                response, calls, preplan_pose = self._call_initial_aim_direction_retry(pid, preplan_pose)
                ok0, msg0, _last_wall, ttraj0, _n0 = response
                wall0 = time.monotonic() - preplan_start
                cached_tip_pose = (self.T_world_base @ pose_to_matrix(*preplan_pose) @ self.T_plan_tip
                                   if preplan_pose is not None else None)
            elif self.initial_plan_retry_enabled:
                preplan_start = time.monotonic()
                response, calls = plan_with_retry(
                    lambda budget, wait: self._call_plan_ext(
                        preplan_pose, planner=self.aim_planner,
                        plan_timeout_sec=budget, plan_timeout=wait),
                    self.aim_plan_budget, self.aim_plan_wait)
                ok0, msg0, _last_wall, ttraj0, _n0 = response
                wall0 = time.monotonic() - preplan_start
            else:
                ok0, msg0, wall0, ttraj0, _n0 = self._call_plan_ext(
                    preplan_pose, planner=self.aim_planner,
                    plan_timeout_sec=self.aim_plan_budget,
                    plan_timeout=self.aim_plan_wait)
                calls = 1
            log['initial_plan_retry_calls'] += calls
            log['n_plan'] += calls
            if not ok0:
                self.get_logger().warn(f'pest{pid}: preplan fail ({msg0}); skip')
                self._skip_pid(pid)
                self._end_aim(log, 'plan_fail')
                return
            self.tplan_est.add(wall0)
            tplan_e = self.tplan_est.estimate()
            texec_e = (ttraj0 + self.texec_c_s) if ttraj0 > 0.0 else float('nan')
            arrival_rate = None
            if getattr(self, 'arrival_consistency_enabled', False) and not final:
                arrival_rate = self.arrival_clock_rate.snapshot(time.monotonic())
                if not arrival_rate['ready']:
                    log['arrival_consistency_reason'] = 'clock_' + arrival_rate['reason']
                    self._skip_pid(pid)
                    self._end_aim(log, 'arrival_veto')
                    return
                texec_e = ttraj0 * arrival_rate['wall_per_sim'] + self.texec_c_s
                log['arrival_clock_wall_per_sim'] = arrival_rate['wall_per_sim']
            ttotal_e = tplan_e + texec_e + (0. if time_consistent else self.sense_delay_s)
            log['ttraj0'] = ttraj0
            log['wall_pre'] = wall0
            log['tplan_e'] = tplan_e
            log['texec_e'] = texec_e
            log['ttotal_e'] = ttotal_e

            current_kf = self.kalman.get(pid)
            log['model_state_refreshed'] = current_kf is not kf
            if current_kf is None or current_kf.p is None:
                log['kalman_cold'] = True
                log['model_history_reason'] = 'current_state_missing'
                log['model_kind'] = 'cold_direct_fallback'
                if getattr(self, 'tcp_hcr_state', None) is not None:
                    log['model_kind'] = 'source_state_unavailable'
                    self._skip_pid(pid)
                    self._end_aim(log, 'stale')
                    return
                self._do_aim_current(pid, None, log)
                return
            kf = current_kf
            p_ref = np.array(kf.p)
            v_ref = np.array(kf.v)
            t_ref = self._sim_t()
            if time_consistent:
                initial = self._arrival_forecast(pid, ttraj0, tplan_e)
                self.get_logger().info('TCP_HCR_INITIAL_FORECAST ' + json.dumps(
                    dict(pid=pid, attempt_id=log['attempt_id'], **initial),
                    sort_keys=True, allow_nan=False))
                if not initial['ready'] or initial['epoch'] != arrival_rate['epoch']:
                    log['arrival_consistency_reason'] = (
                        'clock_epoch_changed' if initial['ready'] else initial['reason'])
                    self._skip_pid(pid)
                    self._end_aim(log, 'arrival_veto')
                    return
                p_pred = np.asarray(initial['target'])
                p_ref = np.asarray(initial['decision_position_m'])
                v_ref = np.asarray(initial['velocity_m_per_sim_s'])
                t_ref = initial['decision_stamp_ns'] * 1e-9
                log['model_kind'] = initial['model_kind']
            elif final:
                p_now = _best_pos(pid)
                p_pred = p_now if p_now is not None else np.array(p_m)
            else:

                p_pred = None
                model_now = time.monotonic()
                log.update(prediction_history(kf.hist, model_now, self.model_hist_s,
                                              kf.p is not None, self.aim_model_predict))
                log['model_state_current'] = self.kalman.get(pid) is kf
                if self.aim_model_predict:
                    p_pred = kf.predict_model(
                        ttotal_e, model_now, hist_s=self.model_hist_s,
                        ho_s=self.model_ho_s, eps=self.model_eps)
                    log['model_kind'] = kf.last_kinds
                if p_pred is None:

                    p_pred = np.array(p_ref)
                    log['model_kind'] = 'hold_fallback'
                if p_pred is None:
                    p_pred = _best_pos(pid)
                    if p_pred is None:
                        self._skip_pid(pid)
                        self._end_aim(log, 'lost')
                        return
            log['anchor'] = p_ref
            log['v'] = v_ref
            log['p_pred'] = p_pred

            reuse_ok = np.linalg.norm(p_pred - p_ref) < self.reuse_eps_m
            log['cached_plan_target'] = np.array(p_m, copy=True)
            log['reuse_guard_enabled'] = self.reuse_guard_enabled
            if self.reuse_guard_enabled:
                guard = reuse_decision(
                    None if cached_tip_pose is None else cached_tip_pose[:3, 3],
                    None if cached_tip_pose is None else cached_tip_pose[:3, 2],
                    p_pred, self.target_width_m, self.lateral_sigma_m,
                    self.lateral_coverage_k, self.depth_min_m, self.depth_max_m)
                log['reuse_guard_reason'] = guard['reason']
                for key in ('lateral_m', 'axial_m', 'lateral_limit_m'):
                    log['reuse_guard_' + key] = guard.get(key)
                reuse_ok = reuse_ok and guard['allow']
            log['selected_plan_target'] = np.array(p_m, copy=True)
            if getattr(self, 'arrival_consistency_enabled', False) and not final:
                outcome = consistent_plan(
                    lambda target, budget, wait: self._arrival_plan_call(pid, target, budget, wait),
                    lambda duration, lead: self._arrival_forecast(pid, duration, lead),
                    p_pred, budget_s=self.aim_plan_budget, wait_s=self.aim_plan_wait,
                    planning_lead_s=tplan_e, tolerance_m=self.lateral_replan_cap_m,
                    clock_epoch=arrival_rate['epoch'])
                log['n_plan'] += outcome['calls']
                log['predict_plan_retry_calls'] = log.get('predict_plan_retry_calls', 0) + outcome['calls']
                log['predict_plan_retry_enabled'] = True
                log['predict_plan_final_message'] = outcome.get('message', outcome['reason'])
                log['arrival_consistency_calls'] += outcome['calls']
                log['arrival_consistency_corrections'] += outcome['corrections']
                log['arrival_consistency_reason'] = outcome['reason']
                if outcome['checks']:
                    log['arrival_target_shift_m'] = outcome['checks'][-1]['shift_m']
                self.get_logger().info('ARRIVAL_CONSISTENCY ' + json.dumps(
                    dict(pid=pid, attempt_id=log.get('attempt_id'), **outcome),
                    sort_keys=True, allow_nan=False))
                if not outcome['ready']:
                    self._skip_pid(pid)
                    self._end_aim(log, 'plan_fail' if outcome['reason']=='planning_failed' else 'arrival_veto')
                    return
                log['reuse'] = False
                ttraj_exec = outcome['trajectory_sim_s']
                p_pred = np.asarray(outcome['planned_target'])
                log['p_pred'] = p_pred
                log['selected_plan_target'] = np.array(p_pred, copy=True)
            elif reuse_ok:
                log['reuse'] = True
                ttraj_exec = ttraj0
            else:
                log['reuse'] = False
                ok1, tt1 = _plan_target(p_pred,
                    allow_fallback=not self.reuse_guard_enabled)
                if not ok1:
                    return
                ttraj_exec = tt1 if tt1 > 0.0 else ttraj0
                if tt1 >= 0.0:
                    log['selected_plan_target'] = np.array(p_pred, copy=True)

            self._arm_monitor(pid, {
                'p_ref': p_ref, 'v_ref': v_ref, 't_ref': t_ref,
                'p_target': log['selected_plan_target'],
                'ttraj_exec': ttraj_exec,
                'send_abort': replan and attempt < self.replan_max})
            t_e0 = self._sim_t()
            okE, msgE, _ew = self._call_execute_ext(
                exec_timeout=max(30.0, ttotal_e + 20.0))
            log['exec_wall'] = self._sim_t() - t_e0
            log['n_exec'] += 1
            mon = self._disarm_monitor()
            trig = mon.get('trigger') if mon else None
            if trig is not None and log['trigger'] is None:
                log['trigger'] = trig
            if okE:
                if getattr(self, 'prefire_observation_only_enabled', False):
                    self._record_arrival(pid, log, log['selected_plan_target'])
                    if getattr(self, 'prefire_visual_refine_enabled', False):
                        if self._visual_refine_before_fire(
                                pid, log, self.get_clock().now().nanoseconds):
                            self._open_fire(pid)
                        return
                    check = self._wait_prefire_observation(
                        pid, self.get_clock().now().nanoseconds)
                    self._log_prefire_observation(log, pid, check)
                    if not check['ready']:
                        self._skip_pid(pid)
                        self._end_aim(log, 'stale')
                        return
                    self._open_fire(pid)
                    return
                if self.prefire_recheck_enabled:
                    self._record_arrival(pid, log, log['selected_plan_target'])
                    arrival_ns = self.get_clock().now().nanoseconds
                    check = self._wait_prefire_recheck(pid, arrival_ns)
                    log.update(prefire_recheck_reason=check['reason'],
                               prefire_recheck_count=check['count'],
                               prefire_recheck_wait_s=check['wait_s'],
                               prefire_recheck_lateral_m=check.get('lateral_m'),
                               prefire_recheck_limit_m=check.get('lateral_limit_m'))
                    self.get_logger().info('PREFIRE_RECHECK ' + json.dumps(
                        dict(pid=pid, **check), sort_keys=True))
                    action = prefire_action(
                        check, replan, attempt, self.replan_max)
                    if action == 'fire':
                        self._open_fire(pid)
                        return
                    if action == 'replan':
                        attempt += 1
                        log['replan_count'] = attempt
                        continue
                    self._skip_pid(pid)
                    self._end_aim(log, 'prefire_veto' if check['ready'] else 'stale')
                    return
                break
            aborted = bool(mon and mon.get('abort_sent') and
                           msgE == 'execution aborted by /abort_execution')
            if aborted and replan and attempt < self.replan_max:
                attempt += 1
                log['replan_count'] = attempt
                self.get_logger().info(
                    f'pest{pid}: replan {attempt}/{self.replan_max} '
                    f'trigger={trig} exec_wall={log["exec_wall"]:.1f}s')
                continue

            self.get_logger().warn(f'pest{pid}: exec fail ({msgE}); skip')
            self._skip_pid(pid)
            self._end_aim(log, 'exec_fail')
            return

        self._record_arrival(pid, log, log['selected_plan_target'])
        self._open_fire(pid)

    def _arm_monitor(self, pid, rec):
        'armed 执行期监控（独立 callback group 定时，阻塞 execute 时仍并发）。'
        log = getattr(self, '_aim_log', None)
        if log is not None:
            log['ttraj_exec'] = float(rec['ttraj_exec'])
        self.monitor = {
            'pid': pid,
            'p_ref': np.array(rec['p_ref']),
            'v_ref': np.array(rec['v_ref']),
            't_ref': rec['t_ref'],
            'p_target': np.array(rec['p_target']),
            'exec_start': self._sim_t(),
            'nominal': float(rec['ttraj_exec']) + self.texec_c_s,
            'budget': float(rec['ttraj_exec']) + self.texec_c_s +
                      self.budget_margin_s,
            'send_abort': rec.get('send_abort',
                                  self.aim_mode == 'predict_replan'),
            'trigger': None,
            'abort_sent': False,
            'violation_count': 0,
            'last_obs_ns': None,
            'diagnostics': dict.fromkeys((
                'ticks', 'missing_observation', 'stale_observation',
                'duplicate_observation', 'outside_window', 'invalid_geometry',
                'evaluated', 'violations', 'cooldown_blocked'), 0),
        }

    def _disarm_monitor(self):
        m = self.monitor
        self.monitor = {}
        if m:
            self.get_logger().info('monitor_summary ' + json.dumps({
                'pid': m['pid'], 'trigger': m['trigger'],
                'abort_sent': m['abort_sent'], 'send_abort': m['send_abort'],
                'exec_start_sim_s': m['exec_start'],
                'exec_end_sim_s': self._sim_t(),
                'nominal_s': m['nominal'], 'counts': dict(m['diagnostics']),
                'lateral_replan_cap_m': getattr(self, 'lateral_replan_cap_m', None),
                'geometry_uncertainty_record_only': getattr(
                    self, 'geometry_uncertainty_record_only', False),
                'last_geometry': m.get('last_geometry'),
                'geometry_samples': m.get('geometry_samples', []),
            }, sort_keys=True))
        return m

    def _monitor_tick(self):
        mon = self.monitor
        if not mon or mon['trigger'] is not None or mon['abort_sent']:
            return
        pid = mon['pid']
        diag = mon['diagnostics']
        diag['ticks'] += 1
        t = self._sim_t()

        if t - mon['exec_start'] > mon['budget']:
            mon['trigger'] = 'budget'
        else:

            now = self.get_clock().now()
            pt = self.last_real_obs_time.get(pid)
            fresh = (pt is not None and
                     0.0 <= (now - pt).nanoseconds * 1e-9 <= self.tf_stale_s)
            p_m = self.active_pests.get(pid) if fresh else None
            if pt is None or (fresh and p_m is None):
                diag['missing_observation'] += 1
            elif not fresh:
                diag['stale_observation'] += 1
            if p_m is not None:
                obs_ns = pt.nanoseconds
                if mon['last_obs_ns'] == obs_ns:
                    diag['duplicate_observation'] += 1
                    return
                mon['last_obs_ns'] = obs_ns

                remaining = max(0.0, mon['nominal'] - (t - mon['exec_start']))
                tip = (self._aim_pose_gt_tip()
                       if remaining <= max(0.0, self.reobserve_window_s)
                       else None)
                result = geometry_decision(
                    t - mon['exec_start'], mon['nominal'],
                    self.reobserve_window_s, tip, p_m,
                    mon['p_target'], self.target_width_m,
                    self.lateral_sigma_m, self.lateral_coverage_k,
                    self.depth_min_m, self.depth_max_m,
                    getattr(self, 'lateral_replan_cap_m', None),
                    uncertainty_record_only=getattr(
                        self, 'geometry_uncertainty_record_only', False))
                mon['last_geometry'] = result
                if not result.get('evaluate'):
                    key = ('outside_window' if result.get('remaining_s', 0.0)
                           > max(0.0, self.reobserve_window_s)
                           else 'invalid_geometry')
                    diag[key] += 1
                    return
                diag['evaluated'] += 1
                samples = mon.setdefault('geometry_samples', [])
                samples.append(dict(
                    system_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
                    sim_s=t, observation_receipt_ns=obs_ns,
                    observation_time_basis='pest_seen_receipt',
                    observation_world_m=[float(v) for v in p_m],
                    tip_world_m=[float(v) for v in tip] if tip is not None else None,
                    planned_arrival_target_world_m=[float(v) for v in mon['p_target']],
                    geometry=dict(result)))
                del samples[:-32]
                if result.get('trigger'):
                    diag['violations'] += 1
                mon['violation_count'] = (
                    mon['violation_count'] + 1
                    if result.get('trigger') else 0)
                cooldown_ok = (
                    t - self._last_reobserve_sim >= self.reobserve_cooldown_s)
                if (mon['violation_count'] >= self.reobserve_consecutive
                        and not cooldown_ok):
                    diag['cooldown_blocked'] += 1
                if (mon['violation_count'] >= self.reobserve_consecutive and
                        cooldown_ok):
                    reason = result.get('reason') or 'unknown'
                    mon['trigger'] = f'geometry_{reason}'
                    self._last_reobserve_sim = t
                    self.get_logger().info(
                        f'pest{pid}: geometry gate reason={reason} '
                        f'lateral={result["lateral_m"]:.3f}m '
                        f'limit={result["lateral_limit_m"]:.3f}m '
                        f'axial={result["axial_m"]:.3f}m '
                        f'with {result["remaining_s"]:.2f}s remaining')
        if mon['trigger'] is not None and mon['send_abort']:
            self.get_logger().info(
                f'pest{pid}: monitor trigger={mon["trigger"]}; aborting execution')
            self._call_abort()
            mon['abort_sent'] = True

    def _aim_pose_gt_tip(self):
        """当前激光末端世界系位置（TF）；无 TF 返回 None。"""
        try:
            return tf_to_matrix(self._lookup('world', self.tip_frame))[:3, 3]
        except TransformException:
            return None

    def _get_pest_state(self, pid, timeout=1.0):
        """虫 gazebo 真值位（world）。/get_entity_state 直查（激光节点同款）。
        失败（服务未就绪/实体已删）返回 None。"""
        cli = getattr(self, 'state_cli', None)
        if cli is None:
            return None
        if not cli.wait_for_service(timeout_sec=0.25):
            return None
        req = GetEntityState.Request()
        req.name = f'{self.pest_prefix}{pid}'
        req.reference_frame = 'world'
        fut = cli.call_async(req)
        wall_t0 = time.time()
        deadline = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < deadline:
            time.sleep(0.005)

        self._gz_dt = time.time() - wall_t0
        if not fut.done():
            cli.remove_pending_request(fut)
            fut.cancel()
            return None
        try:
            r = fut.result()
        except Exception:
            return None
        if r is None or not r.success:
            return None
        p = r.state.pose.position
        return np.array([p.x, p.y, p.z])

    def _record_arrival(self, pid, log, anchor=None):
        'execute 到位后记录：tip 世界位/姿态、虫 gazebo 真值、到达口径与'
        log['scene_generation'] = getattr(self,'_scene_generation',0)
        cached = getattr(self,'T_world_base',None)
        log['scene_world_from_base_json'] = json.dumps(cached.tolist()) if cached is not None else None
        tipM = None
        log['arrival_tf_valid'] = False
        try:
            tip_tf = self._lookup('world', self.tip_frame)
            stamp = tip_tf.header.stamp
            log.update(arrival_tf_timing(self.tf_receiver.node.get_clock().now().nanoseconds,
                       stamp.sec * 1000000000 + stamp.nanosec))
            if log['arrival_tf_valid']:
                tipM = tf_to_matrix(tip_tf)
            else:
                self.get_logger().warn('ARRIVAL_TF_INVALID age_s=' +
                                       str(log['arrival_tf_age_s']))
        except TransformException:
            pass
        tip = tipM[:3, 3] if tipM is not None else None
        gz = self._get_pest_state(pid)
        if tip is not None:
            log['tip_arr'] = tip
        if gz is not None:
            log['pest_gz_arr'] = gz

        log['gz_read_dt_s'] = self._gz_dt
        p_m = self.active_pests.get(pid)
        p_live = np.asarray(p_m) if p_m is not None else None

        arr_lock = anchor if anchor is not None else p_live
        refined = False
        if p_live is not None and anchor is not None:
            self.get_logger().info(
                f'pest{pid}: fire-位 obs d_anchor='
                f'{np.linalg.norm(p_live - anchor):.3f}m (refine 停用)')
        if arr_lock is not None:
            log['p_meas_arr'] = np.asarray(arr_lock)
            log['arr_refined'] = refined
            self.get_logger().info(
                f'pest{pid}: arr_lock=({arr_lock[0]:.3f},{arr_lock[1]:.3f},'
                f'{arr_lock[2]:.3f}) refined={refined}')
            if gz is not None:
                log['arr_3d_err'] = float(np.linalg.norm(arr_lock - gz))
        if tip is not None and gz is not None:
            log['d_tip_pest'] = float(np.linalg.norm(tip - gz))
            br = float(self.laser_cfg.get('beam_radius', 0.025))
            brc = float(self.laser_cfg.get('beam_reach', 0.40))
            if tipM is not None:

                b = tipM[:3, :3] @ np.array([0.0, 0.0, 1.0])
                v = gz - tip
                axial = float(np.dot(v, b))
                latv = v - axial * b
                log['beam_axial'] = axial
                log['beam_lateral'] = float(np.linalg.norm(latv))
                if arr_lock is not None:
                    components = arrival_components(tip, b, arr_lock, gz)
                    for key, value in components.items():
                        log[key] = np.asarray(value) if isinstance(value, tuple) else value
                log['inside_hit'] = bool(
                    0.0 < axial <= brc and
                    float(np.linalg.norm(latv)) <= br)
            else:
                log['inside_hit'] = False
        pp = log.get('p_pred')
        if pp is not None and arr_lock is not None:
            log['d_pred_meas'] = float(np.linalg.norm(
                np.asarray(arr_lock) - np.asarray(pp)))
        log['t_arrive_s'] = self._sim_t()

        log['t_arrive_epoch'] = time.time()

    def _end_aim(self, log, outcome, killed=None):
        with self._trial_lock:
            self._end_aim_once(log, outcome, killed)

    def _end_aim_once(self, log, outcome, killed=None):
        """aim op 终结收口：落 outcome/killed/fire_dur，写 CSV 行。"""
        if log is None or log.get('_ended', False):
            return
        log['_ended'] = True
        log['outcome'] = outcome
        self._stamp_aim_diag(log, prefix='end_')

        _pid = log.get('pid')
        gate = getattr(self, 'view_attempt_gate', None)
        if (_pid is not None and outcome != 'killed' and gate is not None
                and gate.failed(_pid)):
            self.get_logger().info(
                f'view_attempt_deferred pid={_pid} outcome={outcome} '
                f'view_idx={self.view_idx}')
        if _pid is not None:
            if outcome == 'plan_fail':
                _n = self._aim_fail_streak.get(_pid, 0) + 1
                self._aim_fail_streak[_pid] = _n
                if (_n >= self._aim_cooldown_streak
                        and _pid not in self._aim_cooldown_until):
                    _until = self.view_idx + self._aim_cooldown_wps
                    self._aim_cooldown_until[_pid] = _until
                    self.get_logger().warn(
                        f'pest{_pid}: aim plan_fail x{_n} -> cooldown; '
                        f'retry after spiral wp {_until} (descend to re-frame)')
            else:
                self._aim_fail_streak.pop(_pid, None)
                self._aim_cooldown_until.pop(_pid, None)
        if killed is not None:
            log['killed'] = bool(killed)
            if log.get('t_fire_sim') is not None:
                log['fire_dur_s'] = self._sim_t() - log['t_fire_sim']
        self._append_trial_row(log)
        if self._aim_log is log:
            self._aim_log = None
        if outcome == 'exec_fail':
            self._halt_motion('aim execution failed; controller state requires inspection')

    TRIAL_FIELDS = [
        'mode', 'speed_tag', 'trial', 'pid', 'outcome', 'killed',
        'execution_success', 'execution_message', 'execution_service_wall_s',
        'attempt_id', 'record_kind', 'prior_outcome', 'confirmation_association',
        'confirmation_candidate_count', 'confirmed_delete_sim_s',
        'kalman_cold', 'trigger', 'replan_count', 'reuse', 'real_plan_fail',
        'geometry_uncertainty_record_only',
        'lateral_sigma_m', 'lateral_coverage_k',
        'reuse_guard_enabled', 'reuse_guard_reason', 'reuse_guard_lateral_m',
        'predict_plan_retry_enabled', 'predict_plan_retry_calls',
        'predict_plan_final_message',
        'initial_plan_retry_enabled', 'initial_plan_retry_calls',
        'prediction_readiness_enabled', 'prediction_gate_ready',
        'prediction_gate_reason', 'prediction_gate_real_frames',
        'prediction_gate_model_window', 'prediction_gate_model_span_s',
        'prediction_gate_wait_s',
        'prefire_recheck_enabled', 'prefire_recheck_reason',
        'prefire_recheck_count', 'prefire_recheck_wait_s',
        'prefire_recheck_lateral_m', 'prefire_recheck_limit_m',
        'prefire_observation_only_enabled', 'prefire_observation_reason',
        'prefire_visual_refine_enabled', 'prefire_visual_refine_reason',
        'local_servo_tracking_enabled', 'local_servo_gain', 'local_servo_fire_cap_m', 'local_servo_reason',
        'fire_target_anchor_source',
        'local_servo_samples', 'local_servo_prefire_s', 'local_servo_fire_lateral_m',
        'prefire_visual_refine_local_enabled',
        'prefire_visual_refine_plan_wall_s', 'prefire_visual_refine_trajectory_s',
        'prefire_visual_refine_execute_wall_s', 'prefire_visual_refine_execute_sim_s',
        'prefire_visual_refine_waypoints',
        'prefire_visual_refine_spread_m', 'prefire_visual_refine_plan_calls',
        'prefire_visual_refine_offset_m', 'prefire_visual_refine_max_offset_m',
        'prefire_visual_refine_original_target_x',
        'prefire_visual_refine_original_target_y',
        'prefire_visual_refine_original_target_z',
        'prefire_visual_refine_post_reason',
        'prefire_visual_refine_post_lateral_m',
        'prefire_visual_refine_fire_stop_reason',
        'prefire_visual_refine_target_x', 'prefire_visual_refine_target_y',
        'prefire_visual_refine_target_z',
        'prefire_observation_count', 'prefire_observation_wait_s',
        'prefire_observation_newest_age_s',
        'prefire_source_topic_messages', 'prefire_source_pid_frames',
        'prefire_source_postarrival_frames', 'prefire_source_newest_stamp_ns',
        'prefire_arrival_ns', 'prefire_now_ns',
        'reuse_guard_axial_m', 'reuse_guard_lateral_limit_m',
        'cached_plan_target_x', 'cached_plan_target_y', 'cached_plan_target_z',
        'selected_plan_target_x', 'selected_plan_target_y', 'selected_plan_target_z',
        'scene_generation','scene_world_from_base_json',
        'p_meas_dec_x', 'p_meas_dec_y', 'p_meas_dec_z',
        'anchor_x', 'anchor_y', 'anchor_z',
        'v_x', 'v_y', 'v_z',
        'p_pred_x', 'p_pred_y', 'p_pred_z',
        'p_meas_arr_x', 'p_meas_arr_y', 'p_meas_arr_z', 'arr_refined',
        'pest_gz_arr_x', 'pest_gz_arr_y', 'pest_gz_arr_z',
        'tip_arr_x', 'tip_arr_y', 'tip_arr_z',
        'arrival_clock_s', 'arrival_tf_stamp_s', 'arrival_tf_age_s', 'arrival_tf_valid',
        'd_tip_pest', 'inside_hit', 'beam_axial', 'beam_lateral',
        'beam_anchor_axial', 'beam_anchor_lateral',
        'target_anchor_axial', 'target_anchor_lateral',
        'beam_target_lateral_reconstructed',
        'beam_anchor_lateral_vec_x', 'beam_anchor_lateral_vec_y', 'beam_anchor_lateral_vec_z',
        'target_anchor_lateral_vec_x', 'target_anchor_lateral_vec_y', 'target_anchor_lateral_vec_z',
        'beam_axis_arr_x', 'beam_axis_arr_y', 'beam_axis_arr_z',
        'arr_3d_err', 'd_pred_meas',
        'tplan_e', 'texec_e', 'ttotal_e', 'ttraj0', 'ttraj_exec',
        'arrival_consistency_enabled', 'arrival_consistency_reason', 'arrival_consistency_calls',
        'arrival_consistency_corrections', 'arrival_clock_wall_per_sim', 'arrival_target_shift_m',
        'wall_pre', 'wall_real', 'exec_wall',
        't_aim_s', 't_arrive_s', 'fire_dur_s',
        'gz_read_dt_s', 't_arrive_epoch',
        'n_plan', 'n_exec',
        'decision_hold', 'model_kind',
        'model_history_count', 'model_window_count', 'model_window_span_s',
        'model_last_sample_age_s', 'model_history_reason', 'model_state_current',
        'model_state_refreshed',
        'initial_lock_reason', 'hold_lock_reason', 'hold_exit_reason', 'hold_outcome',
        'tf_age_s', 'real_obs_age_s', 'stale_reason',
        'active_pid_count', 'visible_pids',
        'end_tf_age_s', 'end_real_obs_age_s', 'end_stale_reason',
        'end_active_pid_count', 'end_visible_pids',
    ]

    def _append_trial_row(self, log):
        if not log or not self.trial_csv:
            return
        self._trial_n += 1
        row = {'trial': self._trial_n, 'mode': self.aim_mode,
               'speed_tag': self.trial_tag}
        for k, v in log.items():
            if isinstance(v, np.ndarray):
                if v.size == 3:
                    for i, sfx in enumerate(('x', 'y', 'z')):
                        row[f'{k}_{sfx}'] = float(v[i])
            elif isinstance(v, (list, tuple)):
                pass
            else:
                row[k] = v
        f = self.trial_csv
        d = os.path.dirname(f)
        if d and not os.path.isdir(d):
            try:
                os.makedirs(d)
            except OSError:
                pass
        try:
            new_file = (not os.path.exists(f) or os.path.getsize(f) == 0)
            with open(f, 'a', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=self.TRIAL_FIELDS,
                                   extrasaction='ignore')
                if new_file:
                    w.writeheader()
                w.writerow(row)
        except OSError as e:
            self.get_logger().warn(f'trial csv write fail: {e}')

    def _do_fire(self):
        pid = self.current_kill_pid
        log = self._aim_log
        elapsed = (self.get_clock().now() - self._fire_start).nanoseconds * 1e-9
        killed = pid not in self.pending_killed
        if killed:
            self.get_logger().info(f'pest{pid}: killed, closing laser')
            self._publish_fire_target(-1, None)
            self._call_fire(False)
            self._end_aim(self._aim_log, 'killed', killed=True)
            self.kill_queue = [p for p in self.kill_queue if p != pid]
            self.current_kill_pid = None
            self.state = 'done' if self._experiment_terminal() else 'kill_queue'
            return
        if getattr(self, 'prefire_visual_refine_enabled', False):
            now_ns = self.get_clock().now().nanoseconds
            positions = tuple(self.prefire_source_positions.get(pid, ()))
            newest_ns = max((stamp for stamp, _ in positions if stamp <= now_ns),
                            default=None)
            age_ns = now_ns - newest_ns if newest_ns is not None else None
            if age_ns is None or not 0 <= age_ns * 1e-9 <= self.tf_stale_s:
                self._publish_fire_target(-1, None)
                self._call_fire(False)
                if log is not None:
                    log['prefire_visual_refine_fire_stop_reason'] = (
                        'source_observation_lost')
                self._end_aim(log, 'stale', killed=False)
                self.kill_queue = [p for p in self.kill_queue if p != pid]
                self.current_kill_pid = None
                self.state = 'done' if self._experiment_terminal() else 'kill_queue'
                return
        if elapsed > float(self.cfg['kill']['wait_killed_timeout']):
            self.get_logger().warn(f'pest{pid}: kill timeout, closing laser')
            self._publish_fire_target(-1, None)
            self._call_fire(False)
            self._end_aim(self._aim_log, 'timeout', killed=False)
            self.kill_queue = [p for p in self.kill_queue if p != pid]
            self.current_kill_pid = None
            self.state = 'done' if self._experiment_terminal() else 'kill_queue'
            return

def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = executor = None
    try:
        node = PatrolNode()
        executor = MultiThreadedExecutor(
            num_threads=5 if node.prefire_observation_only_enabled else 4)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        if node is not None and node.experiment is not None and not node.experiment.terminal:
            node.experiment.interrupted('patrol_interrupted')
    except Exception:
        if node is not None:
            node._finish_experiment_runtime_error('patrol_exception')
        raise
    finally:
        if node is not None:
            with node._drive_lock:
                node._shutdown_requested = True
                if rclpy.ok():
                    try:
                        node.cmd_vel_pub.publish(Twist())
                    except Exception as exc:

                        import sys
                        print(f'final zero velocity publication unconfirmed: {exc}', file=sys.stderr)
        try:
            if executor is not None:
                executor.shutdown()
                executor.remove_node(node)
            if node is not None:
                node.destroy_node()
        finally:
            rclpy.try_shutdown()

if __name__ == '__main__':
    main()
