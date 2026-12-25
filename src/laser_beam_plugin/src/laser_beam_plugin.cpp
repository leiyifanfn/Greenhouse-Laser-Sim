// laser_beam_plugin.cpp
//
// Gazebo WorldPlugin: 在 Gazebo 场景中绘制一条红色自发光"激光光束"圆柱，
// 连接 /laser_beam/from -> /laser_beam/to 两个世界系点。
//
// 可见性由 /laser_beam/visible (std_msgs/Bool) 控制 —— 只有 laser_kill_node
// 判定激光器末端到达"指定位姿"（距离目标 50mm 且光束方向对准目标）时才置
// true；消杀完成后置 false。静态 URDF 里的 laser_beam_visual 已从 xacro
// 移除，本插件是 Gazebo 画面里唯一的光束可视化。
//
// API 说明（Gazebo 11.10.2 +dfsg）：
//   - Scene::CreateVisual 在该版本不存在（头文件与 libgazebo_rendering.so
//     里都只有 Light::CreateVisual），因此光束 Visual 必须直接构造：
//       new rendering::Visual(name, scene_) -> LoadFromMsg(ConstVisualPtr)
//       -> scene_->AddVisual(...)。
//   - Ogre 场景图只能由渲染线程访问，所以几何更新放在
//     event::Events::ConnectPreRender（每渲染帧一次），不在物理线程做。
#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/rendering/RenderingIface.hh>
#include <gazebo/rendering/Scene.hh>
#include <gazebo/rendering/Visual.hh>
#include <gazebo/msgs/visual.pb.h>

#include <gazebo_ros/node.hpp>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <std_msgs/msg/bool.hpp>

#include <rclcpp/rclcpp.hpp>

#include <ignition/math/Pose3.hh>
#include <ignition/math/Quaternion.hh>
#include <ignition/math/Vector3.hh>

#include <cmath>
#include <memory>
#include <mutex>
#include <string>

namespace laser_beam_plugin
{

class LaserBeamPlugin : public gazebo::WorldPlugin
{
public:
  void Load(gazebo::physics::WorldPtr _world, sdf::ElementPtr _sdf) override
  {
    world_ = _world;
    ros_node_ = gazebo_ros::Node::Get(_sdf, "laser_beam_plugin");

    from_sub_ = ros_node_->create_subscription<geometry_msgs::msg::PointStamped>(
      "/laser_beam/from", rclcpp::QoS(10),
      [this](const geometry_msgs::msg::PointStamped::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        from_ = *msg;
        has_from_ = true;
      });
    to_sub_ = ros_node_->create_subscription<geometry_msgs::msg::PointStamped>(
      "/laser_beam/to", rclcpp::QoS(10),
      [this](const geometry_msgs::msg::PointStamped::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        to_ = *msg;
        has_to_ = true;
      });
    visible_sub_ = ros_node_->create_subscription<std_msgs::msg::Bool>(
      "/laser_beam/visible", rclcpp::QoS(10),
      [this](const std_msgs::msg::Bool::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        visible_ = msg->data;
      });

    pre_render_conn_ = gazebo::event::Events::ConnectPreRender(
      std::bind(&LaserBeamPlugin::OnPreRender, this));
    RCLCPP_INFO(ros_node_->get_logger(),
                "laser_beam_plugin loaded (beam drawn on render thread)");
  }

private:
  // 渲染线程：创建/更新光束 Visual。场景可能尚未就绪，惰性获取。
  void OnPreRender()
  {
    if (!scene_) {
      scene_ = gazebo::rendering::get_scene(world_->Name());
      if (!scene_) {
        return;
      }
      CreateBeamVisual();
    }
    if (!beam_) {
      return;
    }

    bool vis = false;
    ignition::math::Vector3d from, to;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      vis = visible_ && has_from_ && has_to_;
      if (vis) {
        from.Set(from_.point.x, from_.point.y, from_.point.z);
        to.Set(to_.point.x, to_.point.y, to_.point.z);
      }
    }
    if (!vis) {
      beam_->SetVisible(false);
      return;
    }

    ignition::math::Vector3d d = to - from;
    double len = d.Length();
    if (len < 1e-4) {
      beam_->SetVisible(false);
      return;
    }
    d /= len;
    beam_->SetWorldPose(
      ignition::math::Pose3d((from + to) * 0.5, QuaternionFromZTo(d)));
    // 圆柱 geometry 是 r=0.004, l=1.0 的基准体；长度实时用 z 向缩放表达。
    beam_->SetScale(ignition::math::Vector3d(1.0, 1.0, len));
    beam_->SetVisible(true);
  }

  void CreateBeamVisual()
  {
    gazebo::msgs::Visual msg;
    msg.set_name("laser_beam_visual_gz");
    // parent_name 留空：Visual(name, scene) 已挂在场景根下，
    // LoadFromMsg 不会尝试按名重挂父级。

    gazebo::msgs::Geometry * geom = msg.mutable_geometry();
    geom->set_type(gazebo::msgs::Geometry::CYLINDER);
    gazebo::msgs::CylinderGeom * cyl = geom->mutable_cylinder();
    cyl->set_radius(0.004);  // 4mm 光束半径
    cyl->set_length(1.0);    // 单位长，之后用 SetScale 沿 z 拉长

    gazebo::msgs::Material * mat = msg.mutable_material();
    gazebo::msgs::Color * emi = mat->mutable_emissive();
    emi->set_r(1.0f); emi->set_g(0.12f); emi->set_b(0.06f); emi->set_a(1.0f);
    gazebo::msgs::Color * amb = mat->mutable_ambient();
    amb->set_r(0.5f); amb->set_g(0.05f); amb->set_b(0.02f); amb->set_a(1.0f);

    gazebo::msgs::Pose * pose = msg.mutable_pose();
    pose->mutable_position()->set_x(0.0);
    pose->mutable_position()->set_y(0.0);
    pose->mutable_position()->set_z(0.0);
    pose->mutable_orientation()->set_w(1.0);
    pose->mutable_orientation()->set_x(0.0);
    pose->mutable_orientation()->set_y(0.0);
    pose->mutable_orientation()->set_z(0.0);

    gazebo::msgs::Vector3d * scale = msg.mutable_scale();
    scale->set_x(1.0);
    scale->set_y(1.0);
    scale->set_z(1.0);

    beam_ = gazebo::rendering::VisualPtr(
      new gazebo::rendering::Visual("laser_beam_visual_gz", scene_));
    gazebo::msgs::VisualPtr vp(new gazebo::msgs::Visual(msg));
    // 注意：生成的 visual.pb.h 里 ConstVisualPtr 定义在全局作用域
    // （namespace 之外），gazebo::msgs::ConstVisualPtr 不存在。
    ::ConstVisualPtr cp(vp);
    beam_->LoadFromMsg(cp);
    scene_->AddVisual(beam_);
    beam_->SetVisible(false);
  }

  // 把 (0,0,1) 旋转到方向 d 的四元数。
  static ignition::math::Quaterniond QuaternionFromZTo(
    const ignition::math::Vector3d & d)
  {
    const ignition::math::Vector3d z(0, 0, 1);
    double dot = z.Dot(d);
    if (dot > 1.0 - 1e-9) {
      return ignition::math::Quaterniond(1.0, 0.0, 0.0, 0.0);  // 同向
    }
    if (dot < -1.0 + 1e-9) {
      return ignition::math::Quaterniond(0.0, 1.0, 0.0, 0.0);  // 反向 180°
    }
    ignition::math::Vector3d axis = z.Cross(d).Normalize();
    double half = std::acos(dot) * 0.5;
    double s = std::sin(half);
    return ignition::math::Quaterniond(
      std::cos(half), axis.X() * s, axis.Y() * s, axis.Z() * s);
  }

  gazebo::physics::WorldPtr world_;
  gazebo_ros::Node::SharedPtr ros_node_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr from_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr to_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr visible_sub_;
  gazebo::event::ConnectionPtr pre_render_conn_;

  gazebo::rendering::ScenePtr scene_;
  gazebo::rendering::VisualPtr beam_;

  std::mutex mutex_;
  geometry_msgs::msg::PointStamped from_, to_;
  bool has_from_ = false;
  bool has_to_ = false;
  bool visible_ = false;
};

GZ_REGISTER_WORLD_PLUGIN(LaserBeamPlugin)

}  // namespace laser_beam_plugin
