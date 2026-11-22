// Stand-in for the subscription side of autoware_tensorrt_bevdet (bevdet_node.cpp startImageSubscription): the same six message_filters subscribers with
// SensorDataQoS keep_last(1), the same ApproximateTime(10) policy and the same argument order (FL, F, FR, BL, B, BR). Logs the stamps of every set it emits.
#include <chrono>
#include <thread>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
using Img = sensor_msgs::msg::Image;
using Pol = message_filters::sync_policies::ApproximateTime<Img, Img, Img, Img, Img, Img>;
using Sync = message_filters::Synchronizer<Pol>;
class Probe : public rclcpp::Node {
public:
  Probe() : Node("sync_probe") {
    busy_ms_ = declare_parameter<int>("busy_ms", 0);
    auto q = rclcpp::SensorDataQoS{}.keep_last(1).get_rmw_qos_profile();
    const char * names[6] = {"CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"};
    for (int i = 0; i < 6; ++i) sub_[i].subscribe(this, std::string("/nuscenes/") + names[i] + "/image", q);
    sync_ = std::make_shared<Sync>(Pol(10), sub_[0], sub_[1], sub_[2], sub_[3], sub_[4], sub_[5]);
    sync_->registerCallback(std::bind(&Probe::cb, this, std::placeholders::_1, std::placeholders::_2, std::placeholders::_3, std::placeholders::_4, std::placeholders::_5, std::placeholders::_6));
  }
private:
  void cb(const Img::ConstSharedPtr & a, const Img::ConstSharedPtr & b, const Img::ConstSharedPtr & c, const Img::ConstSharedPtr & d, const Img::ConstSharedPtr & e, const Img::ConstSharedPtr & f) {
    const Img::ConstSharedPtr m[6] = {a, b, c, d, e, f};
    auto sec = [](const Img::ConstSharedPtr & x) { return x->header.stamp.sec + x->header.stamp.nanosec * 1e-9; };
    double lo = 1e18, hi = -1e18;
    std::string ids;
    for (auto & x : m) { lo = std::min(lo, sec(x)); hi = std::max(hi, sec(x)); ids += x->header.frame_id + " "; }
    RCLCPP_INFO(get_logger(), "SET n=%d front_stamp=%.3f min=%.3f max=%.3f spread_ms=%.1f size=%ux%u enc=%s frames=%s", ++n_, sec(b), lo, hi, (hi - lo) * 1e3, a->width, a->height, a->encoding.c_str(), ids.c_str());
    if (busy_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(busy_ms_));
  }
  message_filters::Subscriber<Img> sub_[6];
  std::shared_ptr<Sync> sync_;
  int n_ = 0, busy_ms_ = 0;
};
int main(int argc, char ** argv) { rclcpp::init(argc, argv); rclcpp::spin(std::make_shared<Probe>()); rclcpp::shutdown(); }
