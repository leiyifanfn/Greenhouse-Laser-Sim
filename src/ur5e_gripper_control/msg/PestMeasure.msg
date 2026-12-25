# 单只毛毛虫的视觉估计量：det_tf 由检测框 + 深度估计体长，发布给
# laser_kill_node 用于按质量计算致死阈值（mass ∝ length^3）。
int32 id           # Gazebo 实体编号（pest{id}）
float32 length     # 视觉估计体长 (m)
