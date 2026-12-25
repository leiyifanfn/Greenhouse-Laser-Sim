from .diagnostic_events import diagnostic_from_environment
import rclpy
from .ros_lifecycle import run_node
import json
import time
from pathlib import Path
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from std_msgs.msg import Float64
from cv_bridge import CvBridge
import cv2
import numpy as np
from ultralytics import YOLO
from .tracker import Tracker
from .depth_diagnostics import depth_distribution
from .detection_strategy import validate_primary_strategy, order_primary_hypotheses
from .input_provenance import input_timing
from .input_pairing import ExactInputPairer, validate_input_queue_depth, sensor_input_qos, validate_detection_period
from .visible_body_pixel import select_visible_pixel

class ObjDetect(Node):
    def __init__(self):
        super().__init__("obj_detect")
        self._d1 = diagnostic_from_environment("obj_detect")
        self.declare_parameter("model_path", str(Path(__file__).resolve().parent / "yolov11/models/best.pt"))

        self.declare_parameter("depth_topic", "/zed/zed_node/depth/depth_registered")
        self.declare_parameter("image_topic", "/zed/zed_node/rgb/image_rect_color")
        self.declare_parameter("cam_info_topic", "/zed/zed_node/rgb/camera_info")
        self.declare_parameter("view_image", True)
        self.declare_parameter("publish_result", True)

        self.declare_parameter("zoom_pass", False)
        self.declare_parameter("zoom_crop_px", 400)

        self.declare_parameter("zoom_adaptive", False)
        self.declare_parameter("zoom_target_px", 300.0)

        self.declare_parameter("roi_trim", 0.2)
        self.declare_parameter("roi_k_mad", 3.0)
        self.declare_parameter("publish_quality", False)
        self.declare_parameter("primary_strategy", "current")

        self.declare_parameter("kpt_conf_min", 0.5)

        self.declare_parameter("conf_min", 0.25)

        self.declare_parameter("imgsz", 800)

        self.declare_parameter("depth_parallax_x", 0.0)
        self.declare_parameter("input_pairing_enabled", False)
        self.declare_parameter("input_best_effort", False)
        self.declare_parameter("input_pairing_capacity", 4)
        self.declare_parameter("input_pairing_wait_s", 0.5)
        self.declare_parameter("input_pairing_policy", "oldest")
        self.declare_parameter("input_queue_depth", 10)

        self.declare_parameter("detection_callback_isolation", False)
        self.declare_parameter("detection_period_s", 0.1)
        self.detection_period_s = validate_detection_period(
            self.get_parameter("detection_period_s").value)
        self.input_queue_depth = validate_input_queue_depth(
            self.get_parameter("input_queue_depth").value)
        self.input_pairing_enabled = bool(self.get_parameter("input_pairing_enabled").value)
        self.input_best_effort = self.get_parameter("input_best_effort").value
        image_qos = sensor_input_qos(self.input_queue_depth, self.input_best_effort)
        self.detection_callback_isolation = bool(
            self.get_parameter("detection_callback_isolation").value)
        if self.detection_callback_isolation and not self.input_pairing_enabled:
            raise ValueError(
                'detection_callback_isolation requires input_pairing_enabled=True')
        self.input_pairer = ExactInputPairer(
            self.get_parameter("input_pairing_capacity").value,
            float(self.get_parameter("input_pairing_wait_s").value),
            policy=self.get_parameter("input_pairing_policy").value)

        model_path = self.get_parameter("model_path").value
        self.view_img = self.get_parameter("view_image").value
        self.publish_result = self.get_parameter("publish_result").value
        self.zoom_pass = self.get_parameter("zoom_pass").value
        self.zoom_crop_px = int(self.get_parameter("zoom_crop_px").value)
        self.zoom_adaptive = self.get_parameter("zoom_adaptive").value
        self.zoom_target_px = float(self.get_parameter("zoom_target_px").value)
        self.roi_trim = float(self.get_parameter("roi_trim").value)
        self.roi_k_mad = float(self.get_parameter("roi_k_mad").value)
        self.publish_quality = bool(self.get_parameter("publish_quality").value)
        self.primary_strategy = validate_primary_strategy(
            self.get_parameter("primary_strategy").value)
        self._warned_primary_unavailable = False
        self.kpt_conf_min = float(self.get_parameter("kpt_conf_min").value)
        self.depth_parallax_x = float(self.get_parameter("depth_parallax_x").value)
        self.conf_min = float(self.get_parameter("conf_min").value)
        self.imgsz = int(self.get_parameter("imgsz").value)

        self.model = YOLO(model_path)
        self._inference_device_logged = False
        self.names = self.model.names

        self.bridge = CvBridge()
        self.tracker = Tracker()

        self.depth_instrinsic_inv = np.eye(3)
        self.depth = None
        self.image = None

        self.image_stamp = None
        self.depth_stamp = None
        self._last_rgb_stamp = None

        self.fx = 672.2
        self.fy = 672.2
        self.cx = 960.0
        self.cy = 540.0

        self._detection_callback_group = (
            MutuallyExclusiveCallbackGroup()
            if self.detection_callback_isolation else None)

        self.create_subscription(Image, self.get_parameter("depth_topic").value, self.depth_callback, image_qos)
        self.create_subscription(Image, self.get_parameter("image_topic").value, self.image_callback, image_qos)
        self.create_subscription(
            CameraInfo, self.get_parameter("cam_info_topic").value,
            self.caminfo_callback, image_qos if self.input_best_effort else 10,
            callback_group=self._detection_callback_group)
        self.detection_pub = self.create_publisher(Detection2DArray, "/detection", 10)
        self.image_pub = self.create_publisher(Image, "/detect_track", 10)
        if self.publish_quality:

            self.qd_pub = self.create_publisher(Float64, "/target_qd", 10)
        self._frame_qd = None

        self.timer = self.create_timer(
            self.detection_period_s, self.timer_callback,
            callback_group=self._detection_callback_group)
        self.get_logger().info('input_pairing_config ' + json.dumps(dict(
            enabled=self.input_pairing_enabled, tolerance_ns=0,
            input_queue_depth=self.input_queue_depth,
            capacity=self.input_pairer.capacity, wait_wall_s=self.input_pairer.wait_s,
            policy=self.input_pairer.policy,
            detection_callback_isolation=self.detection_callback_isolation,
            detection_period_s=self.detection_period_s)))
        self.get_logger().info('sensor_input_transport ' + json.dumps(dict(
            reliability='best_effort' if self.input_best_effort else 'reliable',
            queue_depth=self.input_queue_depth)))
        self.get_logger().info(
            f"YOLOv11 ObjDetect Node Initialized (primary_strategy={self.primary_strategy}).")

    def caminfo_callback(self, msg):
        K = np.array(msg.k).reshape(3, 3)
        self.depth_instrinsic_inv = np.linalg.inv(K)
        self.fx = float(K[0, 0])
        self.fy = float(K[1, 1])
        self.cx = float(K[0, 2])
        self.cy = float(K[1, 2])

    def _register_depth(self, dep):
        '把 depth 帧深度配准到 color 帧，消除双目基线视差。'
        if self.depth_parallax_x == 0.0:

            return dep
        H, W = dep.shape
        fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy
        vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        dep_m = dep.astype(np.float32) * 1e-3
        valid = (dep_m > 0) & np.isfinite(dep_m)
        if not valid.any():
            return dep
        Xd = (uu - cx) / fx * dep_m
        Yd = (vv - cy) / fy * dep_m
        Xc = Xd - self.depth_parallax_x
        Zc = dep_m
        uc = Xc / Zc * fx + cx
        vc = Yd / Zc * fy + cy
        uci = np.clip(np.round(uc).astype(np.int32), 0, W - 1)
        vci = np.clip(np.round(vc).astype(np.int32), 0, H - 1)
        z_mm = (Zc * 1000.0).astype(np.float32)
        reg = np.full(dep.shape, np.inf, dtype=np.float32)

        np.minimum.at(reg, (vci[valid], uci[valid]), z_mm[valid])
        reg[~np.isfinite(reg)] = 0.0
        return reg.astype(np.uint16)

    def depth_callback(self, msg):
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('input_receive', lambda: dict(stream='depth', source_stamp=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec))
        self.depth = msg
        self.depth_stamp = msg.header.stamp
        if self.input_pairing_enabled:
            self.input_pairer.add('depth', self._message_stamp_ns(msg), msg, time.monotonic())

    def image_callback(self, msg):
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('input_receive', lambda: dict(stream='rgb', source_stamp=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec))
        self.image = msg
        self.image_stamp = msg.header.stamp
        if self.input_pairing_enabled:
            self.input_pairer.add('rgb', self._message_stamp_ns(msg), msg, time.monotonic())

    @staticmethod
    def _message_stamp_ns(msg):
        return msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec

    def _get_target_roi(self, x1i, y1i, x2i, y2i):
        '从 bbox 裁剪内部有效 ROI：去 α/β 边缘（bbox 边缘最易含叶片/背景/'
        w, h = x2i - x1i, y2i - y1i
        tx = int(round(self.roi_trim * w))
        ty = int(round(self.roi_trim * h))
        x1t, y1t = x1i + tx, y1i + ty
        x2t, y2t = x2i - tx, y2i - ty
        if x2t <= x1t or y2t <= y1t:
            return x1i, y1i, x2i, y2i
        return x1t, y1t, x2t, y2t

    def _extract_valid_depth(self, region):
        """区域内有效深度（>0 且有限）+ 深度质量 Q_d = N_valid/N_ROI。"""
        rmask = (region > 0) & np.isfinite(region)
        z_arr = region[rmask].astype(np.float64)
        qd = float(z_arr.size) / float(region.size) if region.size else 0.0
        return z_arr, qd

    def _robust_depth_estimation(self, z_arr):
        """MAD 异常值剔除后取中值：保留 |zi - median(Z)| < k*MAD，Z=median(valid)。
        MAD=0（平坦区域深度值相同）时用 1mm 下限防止把有效像素全删。"""
        med = np.median(z_arr)
        mad = np.median(np.abs(z_arr - med))
        thr = max(self.roi_k_mad * mad, 1.0)
        z_valid = z_arr[np.abs(z_arr - med) < thr]
        if z_valid.size == 0:
            z_valid = z_arr
        return float(np.median(z_valid))

    def _nearest_valid_depth(self, region, cx_r, cy_r):
        """bbox 内距 (cx_r,cy_r) 最近的像素深度；无有效深度返回 None（中心像素
        深度孔洞回退用）。"""
        rmask = (region > 0) & np.isfinite(region)
        if not rmask.any():
            return None
        vv, uu = np.nonzero(rmask)
        dist2 = (uu - cx_r) ** 2 + (vv - cy_r) ** 2
        i = int(np.argmin(dist2))
        return float(region[vv[i], uu[i]])

    def _centroid_of_valid(self, region, x0, y0):
        """有效深度像素质心（目标区域质心，M2 目标点）。返回全帧 (u,v) 或 None。"""
        rmask = (region > 0) & np.isfinite(region)
        if not rmask.any():
            return None
        vv, uu = np.nonzero(rmask)
        return float(np.mean(uu)) + x0, float(np.mean(vv)) + y0

    def _pixel_to_camera(self, u, v, z_mm):
        """针孔模型反投影：(u,v,Z) -> camera_color_optical_frame 3D 点 (m)。"""
        Z = float(z_mm) * 1e-3
        uv1 = np.array([float(u), float(v), 1.0])
        return self.depth_instrinsic_inv @ uv1 * Z

    def _extract_kpts(self, res):
        '单次推理结果 -> 每框单关键点 [N,3]=[kx_px, ky_px, vis]（原图像素，A4）。'
        kp = getattr(res, 'keypoints', None)
        if kp is None or kp.data is None or kp.data.numel() == 0:
            return None
        data = kp.data.detach().cpu().numpy()
        return data.reshape(data.shape[0], -1)[:, :3]

    def _hypothesis(self, cls_id, conf, xyz, suffix):
        obj = ObjectHypothesisWithPose()
        obj.hypothesis.class_id = self.names[int(cls_id)] + suffix
        obj.hypothesis.score = float(conf)
        obj.pose.pose.position.x = float(xyz[0])
        obj.pose.pose.position.y = float(xyz[1])
        obj.pose.pose.position.z = float(xyz[2])
        return obj

    def _build_detection(self, img0, dep, box, conf, cls_id, kpt=None, occ_only=False,
                         body_rgb=None):
        '一个检测框 -> Detection2D，含三层消融方法的 3D 假设（第三章 3.2/3.4）。'
        x1, y1, x2, y2 = box

        if occ_only:
            det = Detection2D()
            det.id = self.names[int(cls_id)]
            det.bbox.center.position.x = float((x1 + x2) / 2)
            det.bbox.center.position.y = float((y1 + y2) / 2)
            det.bbox.size_x = float(x2 - x1)
            det.bbox.size_y = float(y2 - y1)
            if self.view_img:
                cv2.rectangle(img0, (int(x1), int(y1)), (int(x2), int(y2)),
                              (0, 165, 255), 2)
            return det
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        x1i, y1i = max(0, int(x1)), max(0, int(y1))
        x2i, y2i = min(dep.shape[1], int(x2)), min(dep.shape[0], int(y2))
        if x2i <= x1i or y2i <= y1i:
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('depth_reject', lambda: dict(reason='empty_bbox', bbox=[float(v) for v in box], source_stamp=self._last_rgb_stamp.sec*1000000000+self._last_rgb_stamp.nanosec))
            return None
        region = dep[y1i:y2i, x1i:x2i]
        if not ((region > 0) & np.isfinite(region)).any():
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('depth_reject', lambda: dict(reason='no_valid_depth', bbox=[float(v) for v in box], source_stamp=self._last_rgb_stamp.sec*1000000000+self._last_rgb_stamp.nanosec))
            return None
        cx_c = int(np.clip(cx, x1i, x2i - 1))
        cy_c = int(np.clip(cy, y1i, y2i - 1))
        cx_r, cy_r = cx_c - x1i, cy_c - y1i

        rmask = (region > 0) & np.isfinite(region)
        ridx, cidx = np.unravel_index(
            np.argmin(np.where(rmask, region, np.inf)), region.shape)
        z_min = float(region[ridx, cidx])
        xyz_min = self._pixel_to_camera(float(x1i + cidx), float(y1i + ridx), z_min)

        z_center = float(dep[cy_c, cx_c])
        if not (z_center > 0 and np.isfinite(z_center)):
            z_center = self._nearest_valid_depth(region, cx_r, cy_r)

        z_mid = (z_min + z_center) / 2.0 if z_center is not None else z_min

        xyz_kp = None
        kx = ky = 0.0
        if kpt is not None:
            kx, ky, kvis = float(kpt[0]), float(kpt[1]), float(kpt[2])
            if kvis >= self.kpt_conf_min and np.isfinite(kx + ky):
                kx = float(np.clip(kx, 0, dep.shape[1] - 1))
                ky = float(np.clip(ky, 0, dep.shape[0] - 1))
                xyz_kp = self._pixel_to_camera(kx, ky, z_mid)

        x1t, y1t, x2t, y2t = self._get_target_roi(x1i, y1i, x2i, y2i)
        rtrim = dep[y1t:y2t, x1t:x2t]
        z_arr, qd = self._extract_valid_depth(rtrim)
        self._frame_qd = qd
        z_roi = self._robust_depth_estimation(z_arr) if z_arr.size else None
        depth_diag = depth_distribution(z_arr)

        xyz_base = (self._pixel_to_camera(float(cx_c), float(cy_c), z_center)
                    if z_center is not None else None)

        u_m1 = float(x1t + x2t) / 2.0
        v_m1 = float(y1t + y2t) / 2.0
        xyz_m1 = (self._pixel_to_camera(u_m1, v_m1, z_roi)
                  if z_roi is not None else None)

        cen = self._centroid_of_valid(rtrim, float(x1t), float(y1t))
        xyz_m2 = (self._pixel_to_camera(cen[0], cen[1], z_roi)
                  if (cen is not None and z_roi is not None) else None)

        xyz_m3 = (self._pixel_to_camera(float(x1i + cidx), float(y1i + ridx), z_roi)
                  if z_roi is not None else None)

        xyz_kpr = (self._pixel_to_camera(kx, ky, z_roi)
                   if xyz_kp is not None and z_roi is not None else None)

        xyz_kpz = xyz_kpm = None
        if xyz_kp is not None:
            kx_i, ky_i = int(round(kx)), int(round(ky))
            z_px = float(dep[ky_i, kx_i])
            if z_px > 0 and np.isfinite(z_px):
                xyz_kpz = self._pixel_to_camera(kx, ky, z_px)
            kk = dep[max(0, ky_i - 3):ky_i + 4, max(0, kx_i - 3):kx_i + 4]
            ka = kk[(kk > 0) & np.isfinite(kk)]
            if ka.size:
                xyz_kpm = self._pixel_to_camera(kx, ky, float(np.median(ka)))
        mid_u, mid_v = (kx, ky) if xyz_kp is not None else (float(cx_c), float(cy_c))
        xyz_mid = (self._pixel_to_camera(mid_u, mid_v, z_mid) if z_mid is not None else None)

        detection = Detection2D()
        detection.id = self.names[int(cls_id)]
        detection.bbox.center.position.x = float(cx)
        detection.bbox.center.position.y = float(cy)
        detection.bbox.size_x = float(x2 - x1)
        detection.bbox.size_y = float(y2 - y1)

        if xyz_kp is not None:
            detection.results.append(self._hypothesis(cls_id, conf, xyz_kp, "_kp"))
        detection.results.append(self._hypothesis(cls_id, conf, xyz_min, "_min"))
        if xyz_base is not None:
            detection.results.append(self._hypothesis(cls_id, conf, xyz_base, "_base"))
        if xyz_m1 is not None:
            detection.results.append(self._hypothesis(cls_id, conf, xyz_m1, "_m1"))
        if xyz_m2 is not None:
            detection.results.append(self._hypothesis(cls_id, conf, xyz_m2, "_m2"))
        if xyz_m3 is not None:
            detection.results.append(self._hypothesis(cls_id, conf, xyz_m3, "_m3"))

        if xyz_kpr is not None:
            detection.results.append(self._hypothesis(cls_id, conf, xyz_kpr, "_kpr"))
        if xyz_kpz is not None:
            detection.results.append(self._hypothesis(cls_id, conf, xyz_kpz, "_kpz"))
        if xyz_kpm is not None:
            detection.results.append(self._hypothesis(cls_id, conf, xyz_kpm, "_kpm"))
        if xyz_mid is not None:
            detection.results.append(self._hypothesis(cls_id, conf, xyz_mid, "_mid"))

        if depth_diag is not None:
            detection.results.append(self._hypothesis(
                cls_id, conf, tuple(depth_diag[key] * 1e-3
                                    for key in ('q10', 'q50', 'q90')), "_ds1"))
            detection.results.append(self._hypothesis(
                cls_id, conf, tuple(depth_diag[key] * 1e-3
                                    for key in ('q25', 'q75', 'mad')), "_ds2"))
            detection.results.append(self._hypothesis(
                cls_id, conf, (depth_diag['max_gap'] * 1e-3,
                               depth_diag['split_fraction'],
                               float(depth_diag['valid_count'])), "_ds3"))

        if kpt is not None:
            detection.results.append(self._hypothesis(cls_id, conf, (kx, ky, kvis), "_kpx"))
        if self.primary_strategy == 'visible_body_pixel':
            selection = select_visible_pixel(
                body_rgb if body_rgb is not None else img0, dep,
                dict(center=dict(position=dict(x=float(cx), y=float(cy))),
                     size_x=float(x2-x1), size_y=float(y2-y1)),
                (kx, ky) if xyz_kp is not None else None)
            if selection['ready']:
                xyz_vbp = self._pixel_to_camera(
                    *selection['pixel_uv'], selection['depth_mm'])
                detection.results.append(self._hypothesis(cls_id, conf, xyz_vbp, "_vbp"))
            self.get_logger().info('VISIBLE_BODY_PIXEL ' + json.dumps(dict(
                selection,
                rgb_stamp_ns=(self._last_rgb_stamp.sec*1000000000 + self._last_rgb_stamp.nanosec
                              if self._last_rgb_stamp is not None else None),
                depth_stamp_ns=(self._last_depth_stamp.sec*1000000000 + self._last_depth_stamp.nanosec
                                if self._last_depth_stamp is not None else None),
                bbox_center_px=[float(cx), float(cy)]), sort_keys=True))

        ordered = order_primary_hypotheses(detection.results, self.primary_strategy)
        if ordered is None:
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('depth_reject', lambda: dict(reason='primary_unavailable', strategy=self.primary_strategy, bbox=[float(v) for v in box], source_stamp=self._last_rgb_stamp.sec*1000000000+self._last_rgb_stamp.nanosec))
            if not self._warned_primary_unavailable:
                self.get_logger().warning(
                    f'{self.primary_strategy} unavailable; dropping detection without estimator fallback')
                self._warned_primary_unavailable = True
            return None
        detection.results = ordered
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('depth_selected', lambda: dict(source_stamp=self._last_rgb_stamp.sec*1000000000+self._last_rgb_stamp.nanosec, strategy=self.primary_strategy, bbox=[float(v) for v in box], primary_class=ordered[0].hypothesis.class_id, point=[float(ordered[0].pose.pose.position.x),float(ordered[0].pose.pose.position.y),float(ordered[0].pose.pose.position.z)]))

        if self.view_img:
            cv2.circle(img0, (cx, cy), 3, (0, 0, 255), -1)
            cv2.rectangle(img0, (int(x1t), int(y1t)), (int(x2t), int(y2t)),
                          (255, 0, 0), 1)
            if xyz_kp is not None:
                cv2.circle(img0, (int(round(kx)), int(round(ky))), 4, (0, 255, 255), -1)
        return detection

    @staticmethod
    def _stamp_s(st):
        """ros stamp → float 秒（诊断用）。"""
        return st.sec + st.nanosec * 1e-9

    def timer_callback(self):
        self._ticks = getattr(self, '_ticks', 0) + 1
        if self._ticks % 100 == 0:

            gap = 'n/a'
            if self.image_stamp is not None and self.depth_stamp is not None:
                gap = '%+.3fs' % (self._stamp_s(self.depth_stamp)
                                  - self._stamp_s(self.image_stamp))
            self.get_logger().info(
                'obj_detect hb tick=%d img=%s dep=%s dt_dep-rgb=%s' % (
                    self._ticks,
                    'Y' if self.image is not None else 'N',
                    'Y' if self.depth is not None else 'N',
                    gap))
        if self.depth is None or self.image is None:
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('pair_reject', lambda: dict(reason='missing_input', missing_rgb=self.image is None, missing_depth=self.depth is None))
            return

        if self.input_pairing_enabled:
            pair = self.input_pairer.pop(time.monotonic())
            if self._ticks % 10 == 0:
                self.get_logger().info('input_pairing ' + json.dumps(
                    self.input_pairer.snapshot(), sort_keys=True))
            if pair is None:
                if getattr(self, '_d1', None) is not None:
                    self._d1.emit('pair_reject', lambda: dict(reason='no_exact_pair', pairing_counts=dict(self.input_pairer.counts)))
                return
            rgb_input, depth_input = pair
        else:
            depth_input, rgb_input = self.depth, self.image
        st = rgb_input.header.stamp
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('pair_accept', lambda: dict(source_stamp=st.sec*1000000000+st.nanosec, depth_stamp=depth_input.header.stamp.sec*1000000000+depth_input.header.stamp.nanosec, paired=self.input_pairing_enabled))
        if st is not None and self._last_rgb_stamp is not None and \
                st.sec == self._last_rgb_stamp.sec and \
                st.nanosec == self._last_rgb_stamp.nanosec:
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('pair_reject', lambda: dict(reason='duplicate_rgb', source_stamp=st.sec*1000000000+st.nanosec))
            return
        self._last_rgb_stamp = st
        processing_start = time.monotonic()
        processing_start_sim_ns = self.get_clock().now().nanoseconds

        self._last_depth_stamp = depth_input.header.stamp
        dep = self.bridge.imgmsg_to_cv2(depth_input, desired_encoding='passthrough')
        img0 = self.bridge.imgmsg_to_cv2(rgb_input, desired_encoding='bgr8')
        body_rgb = img0.copy() if self.primary_strategy == 'visible_body_pixel' else None

        dep = self._register_depth(dep)
        self._frame_qd = None

        inference_start = time.monotonic()
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('inference_begin', lambda: dict(pass_name='full', source_stamp=st.sec*1000000000+st.nanosec, sim_ns=processing_start_sim_ns))
        try:
            results = self.model.predict(img0, conf=self.conf_min, imgsz=self.imgsz,
                                         verbose=False)
        except BaseException as d1_error:
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('inference_error', lambda: dict(pass_name='full', source_stamp=st.sec*1000000000+st.nanosec, error_type=type(d1_error).__name__))
            raise
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('inference_end', lambda: dict(pass_name='full', source_stamp=st.sec*1000000000+st.nanosec))
        full_inference_wall_s = time.monotonic() - inference_start
        if not self._inference_device_logged:
            self.get_logger().info(
                f'inference_device={next(self.model.model.parameters()).device}')
            self._inference_device_logged = True
        res = results[0]
        all_boxes = list(zip(res.boxes.xyxy.cpu().numpy(),
                             res.boxes.conf.cpu().numpy(),
                             res.boxes.cls.cpu().numpy()))

        kpts = self._extract_kpts(res)
        kpts_list = ([tuple(k) for k in kpts] if kpts is not None
                     else [None] * len(all_boxes))

        zoom_inference_wall_s = 0.0
        if self.zoom_pass and self.zoom_crop_px > 0:
            h, w = img0.shape[:2]
            c = self.zoom_crop_px
            if self.zoom_adaptive:

                r = min(h, w) // 6
                cy0, cx0 = h // 2, w // 2
                core = dep[cy0 - r:cy0 + r, cx0 - r:cx0 + r]
                valid = core[(core > 0) & np.isfinite(core)]
                if valid.size:
                    Z = float(np.min(valid)) * 1e-3
                    if Z > 0.05:
                        c = int(round(self.fx * 0.1 * 640.0 / self.zoom_target_px / Z))
                c = int(np.clip(c, 140, 520))
            zx0, zy0 = max(0, (w - c) // 2), max(0, (h - c) // 2)
            zx1, zy1 = min(w, zx0 + c), min(h, zy0 + c)
            crop = img0[zy0:zy1, zx0:zx1]
            zoom_inference_start = time.monotonic()
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('inference_begin', lambda: dict(pass_name='zoom', source_stamp=st.sec*1000000000+st.nanosec, sim_ns=processing_start_sim_ns))
            try:
                resz = self.model.predict(crop, conf=self.conf_min,
                                          imgsz=self.imgsz, verbose=False)[0]
            except BaseException as d1_error:
                if getattr(self, '_d1', None) is not None:
                    self._d1.emit('inference_error', lambda: dict(pass_name='zoom', source_stamp=st.sec*1000000000+st.nanosec, error_type=type(d1_error).__name__))
                raise
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('inference_end', lambda: dict(pass_name='zoom', source_stamp=st.sec*1000000000+st.nanosec))
            zoom_inference_wall_s = time.monotonic() - zoom_inference_start
            kpts_z = self._extract_kpts(resz)
            for j, ((bxx1, byy1, bxx2, byy2), conf, cls_id) in enumerate(zip(
                    resz.boxes.xyxy.cpu().numpy(),
                    resz.boxes.conf.cpu().numpy(),
                    resz.boxes.cls.cpu().numpy())):

                all_boxes.append(((bxx1 + zx0, byy1 + zy0, bxx2 + zx0, byy2 + zy0),
                                  conf, cls_id))
                if kpts_z is not None and j < len(kpts_z):
                    kx_z, ky_z, vis_z = kpts_z[j]
                    kpts_list.append((kx_z + zx0, ky_z + zy0, vis_z))
                else:
                    kpts_list.append(None)

        postprocess_start = time.monotonic()
        detections = [[int(x1), int(y1), int(x2), int(y2)]
                      for (x1, y1, x2, y2), _, _ in all_boxes]
        tracks = self.tracker.update(detections)

        detection_result = Detection2DArray()
        detections_list = []
        if getattr(self, '_d1', None) is not None:
            self._d1.emit('candidate_count', lambda: dict(source_stamp=st.sec*1000000000+st.nanosec, count=len(all_boxes)))

        for i, ((x1, y1, x2, y2), conf, cls_id) in enumerate(all_boxes):

            if getattr(self, '_d1', None) is not None:
                self._d1.emit('candidate', lambda: dict(source_stamp=st.sec*1000000000+st.nanosec, candidate_index=i, bbox=[float(x1),float(y1),float(x2),float(y2)], confidence=float(conf), class_id=int(cls_id)))
            occ_only = (int(cls_id) == 1)
            det = self._build_detection(img0, dep, (x1, y1, x2, y2), conf, cls_id,
                                        kpt=kpts_list[i] if i < len(kpts_list) else None,
                                        occ_only=occ_only, body_rgb=body_rgb)
            if det is not None:
                detections_list.append(det)

        if self.publish_quality and self._frame_qd is not None:
            m = Float64()
            m.data = float(self._frame_qd)
            self.qd_pub.publish(m)

        sorted_detections = sorted(detections_list, key=lambda det: det.bbox.center.position.x)
        detection_result.detections.extend(sorted_detections)

        sorted_tracks = sorted(tracks, key=lambda track: track['bbox'][0])

        for visual_idx, track in enumerate(sorted_tracks):
            x1, y1, x2, y2 = track['bbox']

            cv2.putText(img0, f"Rank {visual_idx+1}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            cv2.rectangle(img0, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if self.view_img:
            image_msg = self.bridge.cv2_to_imgmsg(img0, encoding='bgr8')
            image_msg.header.stamp = self.get_clock().now().to_msg()
            self.image_pub.publish(image_msg)

        self._pub = getattr(self, '_pub', 0) + 1
        if self._pub % 100 == 0:
            self.get_logger().info(
                'obj_detect pub tick=%d dets=%d' % (
                    self._ticks, len(detection_result.detections)))
        if self.publish_result:

            ds = rgb_input.header.stamp
            if ds is not None and (ds.sec != 0 or ds.nanosec != 0):
                detection_result.header.stamp = ds
            else:
                detection_result.header.stamp = self.get_clock().now().to_msg()
            self.detection_pub.publish(detection_result)
            if getattr(self, '_d1', None) is not None:
                for d1_index, d1_detection in enumerate(detection_result.detections):
                    self._d1.emit('published_candidate', lambda: dict(source_stamp=detection_result.header.stamp.sec*1000000000+detection_result.header.stamp.nanosec, candidate_index=d1_index, class_id=d1_detection.id, bbox_center=[float(d1_detection.bbox.center.position.x),float(d1_detection.bbox.center.position.y)], primary_class=d1_detection.results[0].hypothesis.class_id if d1_detection.results else None, mapping_to_inference_index=None))
            if getattr(self, '_d1', None) is not None:
                self._d1.emit('detection_publish', lambda: dict(source_stamp=detection_result.header.stamp.sec*1000000000+detection_result.header.stamp.nanosec, count=len(detection_result.detections)))
            def _ns(stamp):
                return stamp.sec * 1000000000 + stamp.nanosec
            timing = input_timing(
                _ns(rgb_input.header.stamp), _ns(depth_input.header.stamp),
                _ns(detection_result.header.stamp),
                getattr(self, '_previous_input_timing', None))
            self._previous_input_timing = timing
            timing.update(dict(
                processing_wall_s=time.monotonic() - processing_start,
                full_inference_wall_s=full_inference_wall_s,
                zoom_inference_wall_s=zoom_inference_wall_s,
                postprocess_wall_s=time.monotonic() - postprocess_start,
                processing_start_sim_ns=processing_start_sim_ns,
                published_sim_ns=self.get_clock().now().nanoseconds,
                published_detection_count=len(detection_result.detections)))
            self.get_logger().info('input_provenance ' + json.dumps(timing, sort_keys=True))

def main(args=None):
    def executor_for(node):
        if node.detection_callback_isolation:
            return MultiThreadedExecutor(num_threads=2, context=node.context)
        return SingleThreadedExecutor(context=node.context)
    run_node(ObjDetect, args, executor_for)

if __name__ == "__main__":
    main()
