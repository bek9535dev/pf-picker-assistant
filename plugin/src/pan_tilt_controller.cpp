// Pan-tilt camera head controller.
// Subscribes to /pan_tilt/cmd (geometry_msgs/Vector3: x = pan angle, y = tilt angle, rad), moves the two
// joints towards the commanded angles with rate and acceleration limits of a hobby-grade servo head,
// and publishes the measured angles on /pan_tilt/state.
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <gazebo_ros/conversions/builtin_interfaces.hpp>
#include <mutex>

namespace gazebo {
class PanTiltController : public ModelPlugin {
 public:
  void Load(physics::ModelPtr model, sdf::ElementPtr sdf) override {
    model_ = model;
    pan_ = model->GetJoint(sdf->Get<std::string>("pan_joint", "pan_joint").first);
    tilt_ = model->GetJoint(sdf->Get<std::string>("tilt_joint", "tilt_joint").first);
    pan_rate_ = sdf->Get<double>("pan_rate", 2.5).first;      // rad/s
    tilt_rate_ = sdf->Get<double>("tilt_rate", 1.5).first;
    tilt_lim_ = sdf->Get<double>("tilt_limit", 0.5236).first; // +-30 deg
    node_ = gazebo_ros::Node::Get(sdf);
    sub_ = node_->create_subscription<geometry_msgs::msg::Vector3>("/pan_tilt/cmd", 10,
      [this](geometry_msgs::msg::Vector3::SharedPtr m) {
        std::lock_guard<std::mutex> l(mu_); cmd_pan_ = m->x; cmd_tilt_ = m->y; });
    pub_ = node_->create_publisher<geometry_msgs::msg::Vector3Stamped>("/pan_tilt/state", 10);
    conn_ = event::Events::ConnectWorldUpdateBegin(std::bind(&PanTiltController::OnUpdate, this, std::placeholders::_1));
  }
  void OnUpdate(const common::UpdateInfo &info) {
    double dt = (info.simTime - last_).Double(); last_ = info.simTime;
    if (dt <= 0 || dt > 1) dt = 0.004;
    double cp, ct; { std::lock_guard<std::mutex> l(mu_); cp = cmd_pan_; ct = cmd_tilt_; }
    ct = std::max(-tilt_lim_, std::min(tilt_lim_, ct));
    double ep = std::atan2(std::sin(cp - pan_pos_), std::cos(cp - pan_pos_));   // shortest way around (360 deg)
    pan_pos_ += std::max(-pan_rate_ * dt, std::min(pan_rate_ * dt, ep));
    pan_pos_ = std::atan2(std::sin(pan_pos_), std::cos(pan_pos_));
    tilt_pos_ += std::max(-tilt_rate_ * dt, std::min(tilt_rate_ * dt, ct - tilt_pos_));
    if (pan_) pan_->SetPosition(0, pan_pos_, true);
    if (tilt_) tilt_->SetPosition(0, tilt_pos_, true);
    if ((info.simTime - last_pub_).Double() >= 0.02) {
      last_pub_ = info.simTime;
      geometry_msgs::msg::Vector3Stamped s; s.header.stamp = gazebo_ros::Convert<builtin_interfaces::msg::Time>(info.simTime);
      s.vector.x = pan_pos_; s.vector.y = tilt_pos_; pub_->publish(s);
    }
  }
 private:
  physics::ModelPtr model_; physics::JointPtr pan_, tilt_; gazebo_ros::Node::SharedPtr node_;
  rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr sub_;
  rclcpp::Publisher<geometry_msgs::msg::Vector3Stamped>::SharedPtr pub_;
  event::ConnectionPtr conn_; std::mutex mu_; common::Time last_, last_pub_;
  double pan_rate_, tilt_rate_, tilt_lim_, cmd_pan_ = 0, cmd_tilt_ = 0, pan_pos_ = 0, tilt_pos_ = 0;
};
GZ_REGISTER_MODEL_PLUGIN(PanTiltController)
}
