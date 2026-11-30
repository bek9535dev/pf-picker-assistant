// Animated worker controller for Gazebo Classic actors.
// Receives the commanded planar pose (x, y, heading) and gait mode from ROS 2, advances the skeletal
// walking animation in proportion to the travelled distance (individual stride ratio), switches to the
// standing animation when the person is not walking (the stride ratio may change with the walking speed), and places two shin colliders at the animated
// leg bones so that a planar laser scanner observes realistic leg motion.
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <mutex>
#include <vector>
#include <algorithm>

namespace gazebo {
class ActorController : public ModelPlugin {
 public:
  void Load(physics::ModelPtr model, sdf::ElementPtr sdf) override {
    actor_ = boost::dynamic_pointer_cast<physics::Actor>(model);
    world_ = model->GetWorld();
    stride_ratio_ = sdf->Get<double>("stride_ratio", 5.1).first;   // animation seconds per metre
    z0_ = sdf->Get<double>("root_height", 1.05).first; zlast_ = z0_;
    leg_left_ = sdf->Get<std::string>("left_shin_model", "").first;
    leg_right_ = sdf->Get<std::string>("right_shin_model", "").first;
    roll_ = sdf->Get<double>("roll", IGN_PI / 2).first;
    // with BVH animations Gazebo reports the bone link poses with permuted axes (z, x, y); "zxy" corrects this
    zxy_ = sdf->Get<std::string>("bone_axes", "xyz").first == "zxy";                // pi/2 for the COLLADA walk.dae, 0 for BVH clips
    const char *yk[5] = {"walk_yaw", "stand_yaw", "pick_yaw", "talk_yaw", "walk_b_yaw"};
    for (int i = 0; i < 5; ++i) yoff_[i] = sdf->Get<double>(yk[i], IGN_PI / 2).first;   // heading of the recorded clip
    x_ = sdf->Get<double>("x", 0).first; y_ = sdf->Get<double>("y", 0).first; yaw_ = sdf->Get<double>("yaw", 0).first;
    tx_ = x_; ty_ = y_; tyaw_ = yaw_;
    node_ = gazebo_ros::Node::Get(sdf);
    sub_ = node_->create_subscription<geometry_msgs::msg::Pose>("/people/" + actor_->GetName() + "/cmd", 10,
      [this](geometry_msgs::msg::Pose::SharedPtr m) {
        std::lock_guard<std::mutex> l(mu_);
        tx_ = m->position.x; ty_ = m->position.y; mode_ = (int)std::lround(m->position.z);
        if (m->orientation.x > 0.1) stride_ratio_ = m->orientation.x;   // speed-dependent stride ratio (s/m)
        tyaw_ = std::atan2(2 * (m->orientation.w * m->orientation.z), 1 - 2 * m->orientation.z * m->orientation.z);
      });
    const char *names[5] = {"walking", "standing", "picking", "talking", "walking_b"};
    for (int i = 0; i < 5; ++i) {
      traj_[i].reset(new physics::TrajectoryInfo()); traj_[i]->type = names[i]; traj_[i]->duration = 1.0;
      has_[i] = (i < 2);
    }
    sdf::ElementPtr an = sdf->GetParent()->HasElement("animation") ? sdf->GetParent()->GetElement("animation") : nullptr;
    while (an) { std::string n = an->Get<std::string>("name"); if (n == "picking") has_[2] = true; if (n == "talking") has_[3] = true; if (n == "walking_b") has_[4] = true;
                 an = an->GetNextElement("animation"); }
    actor_->SetCustomTrajectory(traj_[0]);
    conn_ = event::Events::ConnectWorldUpdateBegin(std::bind(&ActorController::OnUpdate, this, std::placeholders::_1));
  }

  void OnUpdate(const common::UpdateInfo &info) {
    double dt = (info.simTime - last_).Double(); last_ = info.simTime;
    if (dt <= 0 || dt > 1) dt = 0.004;
    double nx, ny, nyaw; int mode;
    { std::lock_guard<std::mutex> l(mu_); nx = tx_; ny = ty_; nyaw = tyaw_; mode = mode_; }
    // commands arrive at 10 Hz: interpolate between them
    double a = std::min(1.0, dt / 0.1);
    double mx = x_ + a * (nx - x_), my = y_ + a * (ny - y_);
    double dyaw = std::atan2(std::sin(nyaw - yaw_), std::cos(nyaw - yaw_));
    yaw_ += std::min(1.0, dt / 0.1) * dyaw;
    double moved = std::hypot(mx - x_, my - y_);
    if (moved > 0.5) moved = 0;            // initial placement jump: do not advance the animation
    x_ = mx; y_ = my;
    if (mode < 0 || mode > 4 || !has_[mode]) mode = (mode == 0 || mode == 4) ? 0 : 1;   // missing animation
    bool walking = (mode == 0 || mode == 4);
    if (!walking) {
      if (cur_ != mode) { actor_->SetCustomTrajectory(traj_[mode]); actor_->SetScriptTime(0); cur_ = mode; }
      actor_->SetScriptTime(actor_->ScriptTime() + dt);
    } else {
      if (cur_ != mode) { actor_->SetCustomTrajectory(traj_[mode]); cur_ = mode; }
      double sr; { std::lock_guard<std::mutex> l(mu_); sr = stride_ratio_; }
      actor_->SetScriptTime(actor_->ScriptTime() + moved * sr);
    }
    // feet on the floor: the clips' root (hips) translation is not applied by the actor, so a squatting or picking clip
    // would leave the body at standing height with the legs lifted. The actor is lowered so that the lowest ankle stays
    // at its height when standing upright (never raised above the upright height); this also restores the natural
    // vertical motion of the hips in walking (lowest in double support).
    double z = z0_;
    auto lf = actor_->GetLink("LeftFoot"), rf = actor_->GetLink("RightFoot"), hp = actor_->GetLink("Hips");
    if (lf && rf && hp && n_upd_ > 10) {
      // vertical distance of the lowest ankle below the hips (bone poses are reported with permuted axes for BVH clips)
      auto vert = [this](const ignition::math::Vector3d &v) { return zxy_ ? v.X() : v.Z(); };
      double h = vert(hp->WorldPose().Pos());
      double dmax = std::max(std::fabs(vert(lf->WorldPose().Pos()) - h), std::fabs(vert(rf->WorldPose().Pos()) - h));
      if (calib_t_ < 1.5) { calib_.push_back(dmax); calib_t_ += dt; }
      else {
        if (ref_ < -1.0) { std::nth_element(calib_.begin(), calib_.begin() + calib_.size() / 2, calib_.end()); ref_ = calib_[calib_.size() / 2]; }
        z = std::min(z0_, z0_ - (ref_ - dmax));
      }
    }
    ++n_upd_; zlast_ = z;
    ignition::math::Pose3d p(x_, y_, z, roll_, 0, yaw_ + yoff_[cur_]);
    actor_->SetWorldPose(p, false, false);
    PlaceShin("LeftLeg", "LeftFoot", leg_left_);
    PlaceShin("RightLeg", "RightFoot", leg_right_);
  }

  // shin collider at the midpoint between knee and ankle bones, relative to the hips bone so that the
  // root motion contained in the animation does not displace it from the body
  void PlaceShin(const std::string &a, const std::string &b, const std::string &name) {
    if (name.empty()) return;
    auto la = actor_->GetLink(a), lb = actor_->GetLink(b), hp = actor_->GetLink("Hips");
    auto m = world_->ModelByName(name);
    if (!la || !lb || !m || !hp) return;
    auto pa = la->WorldPose().Pos(), pb = lb->WorldPose().Pos(), ph = hp->WorldPose().Pos();
    double dx = zxy_ ? 0.5 * (pa.Y() + pb.Y()) - ph.Y() : 0.5 * (pa.X() + pb.X()) - ph.X();
    double dy = zxy_ ? 0.5 * (pa.Z() + pb.Z()) - ph.Z() : 0.5 * (pa.Y() + pb.Y()) - ph.Y();
    m->SetWorldPose(ignition::math::Pose3d(x_ + dx, y_ + dy, 0, 0, 0, 0));
  }

 private:
  physics::ActorPtr actor_; physics::WorldPtr world_; gazebo_ros::Node::SharedPtr node_;
  rclcpp::Subscription<geometry_msgs::msg::Pose>::SharedPtr sub_; event::ConnectionPtr conn_;
  physics::TrajectoryInfoPtr traj_[5]; bool has_[5]; double roll_, yoff_[5]; bool zxy_ = false; std::mutex mu_;
  double stride_ratio_, z0_, x_, y_, yaw_, tx_, ty_, tyaw_; int mode_ = 1, cur_ = 0; common::Time last_;
  double zlast_ = 1.05, ref_ = -9.0, calib_t_ = 0.0; long n_upd_ = 0; std::vector<double> calib_;
  std::string leg_left_, leg_right_;
};
GZ_REGISTER_MODEL_PLUGIN(ActorController)
}
