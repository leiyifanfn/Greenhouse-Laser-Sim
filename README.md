# 温室激光杀虫流程仿真

在 Gazebo Classic 中模拟移动底盘沿温室行间换站、UR5e 巡视叶面、RGB-D 检测幼虫、三维定位、MoveIt 规划、模拟激光照射和目标移除。仅用于软件仿真，请勿连接实物底盘、机械臂或激光器。请在独立的 ROS 域内运行，勿与硬件驱动共用网络或话题桥。

默认演示南侧 1S 行 **14 → 13 → 12** 三个工位。场景中保留 56 株植物和 84 个模拟目标。工位数决定访问哪些植株，不会删除其他障碍物。每株生成 60 个螺旋候选视点。实际执行受可达性、碰撞和停稳检查约束。此包采用多工位巡视节点，独立于单株 19 点精度实验。演示场景根据植株网格生成幼虫初始位置，仿真物理步长为 0.5 毫秒。

## 1. 准备电脑

使用 Ubuntu 22.04 x86_64、Python 3.10、ROS 2 Humble、MoveIt 2 和 Gazebo Classic 11。按 [ROS 2 Humble 安装指南](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html) 配置软件源并安装 Desktop。以下命令在 Bash 执行。建议使用有 OpenGL 支持的桌面和 NVIDIA GPU，在新终端中不要加载其他机器人工作区。

```bash
sudo apt update
sudo apt install -y git build-essential python3-pip python3-venv python3-colcon-common-extensions \
  gazebo libgazebo-dev xvfb xauth \
  ros-humble-{moveit,moveit-visual-tools,moveit-servo,ur-description,ur-moveit-config,ros2-control,ros2-controllers,gazebo-ros-pkgs,gazebo-ros2-control,vision-msgs,tf2-geometry-msgs,cv-bridge,xacro,joint-state-publisher-gui}
mkdir -p ~/sim && cd ~/sim
git clone --depth 1 https://github.com/leiyifanfn/Greenhouse-Laser-Sim.git
cd Greenhouse-Laser-Sim
chmod +x build.sh run.sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -U pip
```

显卡驱动支持 CUDA 12.8 时执行下面第一条。仅 CPU 时改用第二条，推理可能较慢，无法保证实时性。其他驱动请按 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 选择兼容版本。

```bash
.venv/bin/python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
# .venv/bin/python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

## 2. 编译和自检

```bash
./build.sh
./run.sh --check
```

默认顺序编译 8 个包，内存足够时可用 `JOBS=2 ./build.sh`。自检检查工作区来源、场景、网格、机器人描述、Python 节点导入、权重 CPU 单帧推理及 launch 参数。出现 `Preflight passed` 表示静态检查通过，尚未开始运动。

## 3. 启动与观察

任选一条运行，先等模型、控制器和检测节点全部启动。无需手工发送运动或照射命令。

```bash
./run.sh --stations 3
# 快速换站演示，每株只使用首个视点，仍通过真实仿真图像检测
./run.sh --stations 3 --station-check --checked-return
# 单工位调试
./run.sh --stations 1
# 同一行前五个工位，启用幼虫运动
./run.sh --stations 5 --moving
# 无桌面，仍须提供虚拟显示供 RGB-D 相机渲染
xvfb-run -a -s "-screen 0 1280x720x24" ./run.sh --headless --stations 3
```

`--station-check` 每株只访问首个视点，目标尝试失败后等下个视点再试。去掉此选项即可按完整螺旋配置巡视。`--checked-return` 在分段收臂找不到安全路径时，允许调用原有 RRTConnect 收臂服务，并保留碰撞复核和停稳检查。

默认幼虫静止。启动时打印选中的植株编号及本轮目录。看到 `station_arrival` 后核对目标和实际底盘位姿，看到 `inspection_pose` 后检查相机位置与角度误差。检测节点报告 `inference_device`。巡视中出现符合条件的目标时，系统自动进入定位、瞄准和仿真照射流程。无有效目标、规划失败或未达到模拟剂量时可能没有移除事件。

另开终端，在项目根目录运行以下命令，每个持续监听命令单独运行，按 Ctrl+C 结束监听。

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=87
ros2 control list_controllers
ros2 topic echo /laser_fire
ros2 topic echo /pest_killed
```

`/laser_fire` 为模拟照射请求，Gazebo 确认移除后会打印 `delete pest编号 success` 并发布 `/pest_killed`。核对场景中目标是否移除，并逐站核对进站、巡视、收臂及下一站记录。单次控制器成功不代表整条路线成功。结束时在启动终端按 Ctrl+C。

## 4. 哪些地址和参数要改

| 位置 | 用法 |
|---|---|
| 下载目录 | 可把 `~/sim` 换成本机可写的 Linux 路径，建议不含空格。直接下载 ZIP 时进入解压后的根目录，从 chmod 开始。无需云主机 IP、SSH 密钥、原作者目录或真实机器人地址。 |
| `run.sh` | 默认 ROS 在 `/opt/ros/humble`，Gazebo 在 `/usr/share/gazebo`。非标准安装同步检查 build.sh。域或端口占用可用 `SIM_DOMAIN=93 SIM_PORT=11493 ./run.sh`，监听终端也要改 ROS_DOMAIN_ID。 |
| `simulate.py` | 运行时自动解析安装目录并替换场景模板中的 @SIM_GAZEBO@。每次生成独立的 `runs/greenhouse-*/`，其中包含本轮配置、世界文件和日志。移动工程后在新目录重新编译，不复制旧 build、install、log。 |
| `src/patrol/config/patrol_config.yaml` | 取 rows 第一行 plant_ids 的前 N 项，N 为 1～14。保留原坐标和次序。inspection.working_distance 单位为米，spiral_waypoints 是候选视点数，settle_sec 单位为秒。启动器直接读取此文件。 |
| `src/vision/vision/yolov11/models/best.pt` | 已附带姿态检测权重，无需下载训练集。替换时需匹配类别、关键点及自定义层。检测节点 obj_detect.py 的 conf_min 默认 0.25、imgsz 默认 800，参数可在 patrol_bringup.launch.py 的 obj_detect 参数字典中显式传入。 |
| `src/vision/config/start_laser.yaml` | 模拟光束及剂量模型。保持与巡视配置一致，不能作为实物参数。 |
| `clock.yaml` | Gazebo 仿真时钟发布频率。不要通过放宽 TF、碰撞或停稳条件绕开异常。 |

在 WSL 下建议将源码放在 Linux 主目录，避免跨盘编译。改动源码、模型或安装到 share 的配置后，重新执行 `./build.sh` 和 `./run.sh --check`。

## 5. 故障定位

- 缺少 ur_moveit_config 或自定义消息时，检查 apt 安装及 8 个包的构建结果。不要在已加载其他工作区的终端启动。
- 相机无图像或 gzserver 崩溃时，检查 DISPLAY、OpenGL 和 Gazebo 资源目录。使用 run.sh 启动，单独调用 launch 不会生成本机路径。
- 出现 `MOTION SAFETY HALT` 时本轮未完成。保留日志，检查 /clock、/tf、/joint_states、控制器状态和场景碰撞。停止本轮后再重新启动。
- 第三方模型、依赖与权重沿用各自许可，公开下载不代表获得全部素材的再分发许可。

## 联系作者

有问题请联系作者，可在 [GitHub Issues](https://github.com/leiyifanfn/Greenhouse-Laser-Sim/issues) 留言。请附上系统版本、运行命令和相关日志，提交前请隐去个人信息及凭据。

