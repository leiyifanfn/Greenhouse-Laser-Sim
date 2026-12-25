# patrol 决策锁贯穿：fire-30 aim 决策时冻结的世界系携带锚点，开火前下发给
# laser_kill_node 作为判杀参考位。laser_kill 在开火期对锚定 pid 判光束命中时，
# 只用距锚点 <= carry_refine_m 的实时视觉位，否则用锚点本身——fire-位 相机不可靠/
# 偏置/被末端遮挡（det_tf 停播）时判杀源不漂，杜绝"patrol 瞄准确锁、laser_kill
# 却对偏置实时位判杀"的错位。id=-1 表示清空全部锚点（fire OFF）。
int32 id
float64 px
float64 py
float64 pz
