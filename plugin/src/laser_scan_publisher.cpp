// Planar laser scanner plugin: publishes gazebo::sensors::RaySensor ranges
// directly as a ROS 2 sensor_msgs/LaserScan (no gazebo transport subscription).
#include <gazebo/common/Plugin.hh>
#include <gazebo/sensors/RaySensor.hh>
#include <gazebo_ros/node.hpp>
#include <gazebo_ros/conversions/builtin_interfaces.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>

namespace gazebo {
class LaserScanPublisher : public SensorPlugin {
 public:
  void Load(sensors::SensorPtr sensor, sdf::ElementPtr sdf) override {
    ray_ = std::dynamic_pointer_cast<sensors::RaySensor>(sensor);
    if (!ray_) { gzerr << "LaserScanPublisher: not a ray sensor\n"; return; }
    node_ = gazebo_ros::Node::Get(sdf);
    frame_ = sdf->HasElement("frame_name") ? sdf->Get<std::string>("frame_name") : "lidar_link";
    pub_ = node_->create_publisher<sensor_msgs::msg::LaserScan>("scan", rclcpp::SensorDataQoS());
    conn_ = ray_->ConnectUpdated(std::bind(&LaserScanPublisher::OnUpdate, this));
    ray_->SetActive(true);
  }
 private:
  void OnUpdate() {
    sensor_msgs::msg::LaserScan m;
    m.header.frame_id = frame_;
    m.header.stamp = gazebo_ros::Convert<builtin_interfaces::msg::Time>(ray_->LastMeasurementTime());
    m.angle_min = ray_->AngleMin().Radian();
    m.angle_max = ray_->AngleMax().Radian();
    m.angle_increment = ray_->AngleResolution();
    m.range_min = ray_->RangeMin();
    m.range_max = ray_->RangeMax();
    m.scan_time = 1.0 / ray_->UpdateRate();
    std::vector<double> r; ray_->Ranges(r);
    m.ranges.assign(r.begin(), r.end());
    pub_->publish(m);
  }
  sensors::RaySensorPtr ray_;
  gazebo_ros::Node::SharedPtr node_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr pub_;
  event::ConnectionPtr conn_;
  std::string frame_;
};
GZ_REGISTER_SENSOR_PLUGIN(LaserScanPublisher)
}
