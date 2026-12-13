#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "crowd_dwb/msg/track_array.hpp"
#include "crowd_dwb/msg/trajectory_check.hpp"
#include "dwb_core/exceptions.hpp"
#include "dwb_core/trajectory_critic.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "prediction.hpp"
#include "rclcpp/create_publisher.hpp"

namespace crowd_dwb
{
namespace
{
constexpr double kControlPeriod = 0.10;
constexpr double kFirstRiskTime = 0.05;
constexpr double kUncertaintyStopTime = 0.8;
constexpr double kDirectHeadingLimit = 0.30;
// Raw cost per m/s below the cruise cap; x110 scale gives 0.5 for 0.045 m/s.
constexpr double kDirectProgressWeight = 0.10;
constexpr double kNoEstimate = std::numeric_limits<double>::quiet_NaN();

double timeAt(const dwb_msgs::msg::Trajectory2D & trajectory, std::size_t i)
{
  // Jazzy's generator includes the starting pose and an optional duplicate
  // terminal pose. That duplicate shares the last reported time.
  const auto & times = trajectory.time_offsets;
  const auto & offset = times[std::min(i, times.size() - 1)];
  double time = static_cast<double>(offset.sec) + 1e-9 * offset.nanosec;
  if (i == times.size() && i > 0) {
    const auto & last = trajectory.poses[i];
    const auto & previous = trajectory.poses[i - 1];
    if (last.x != previous.x || last.y != previous.y || last.theta != previous.theta) {
      time += kControlPeriod;
    }
  }
  return time;
}

bool sameCommand(const msg::TrajectoryCheck & report, const nav_2d_msgs::msg::Twist2D & command)
{
  return std::abs(report.command_speed_mps - command.x) < 1e-6 &&
         std::abs(report.command_turn_radps - command.theta) < 1e-6;
}
}  // namespace

class PredictiveCritic : public dwb_core::TrajectoryCritic
{
public:
  void onInit() override
  {
    auto node = node_.lock();
    if (!node) {
      throw std::runtime_error("Predictive critic has no controller node");
    }
    robot_radius_ = costmap_ros_->getLayeredCostmap()->getCircumscribedRadius();
    clock_ = node->get_clock();
    const auto key = dwb_plugin_name_ + "." + name_ + ".uncertainty_scale";
    uncertainty_scale_ = node->declare_parameter<double>(key, 1.0);
    const auto boxes = node->declare_parameter<std::vector<double>>(
      dwb_plugin_name_ + "." + name_ + ".map_boxes", std::vector<double>{});
    if (boxes.size() % 5 != 0 ||
      !std::all_of(boxes.begin(), boxes.end(), [](double v) {return std::isfinite(v);}))
    {
      throw std::invalid_argument("map_boxes requires groups of x, y, width, depth, yaw");
    }
    for (std::size_t i = 0; i < boxes.size(); i += 5) {
      if (boxes[i + 2] <= 0.0 || boxes[i + 3] <= 0.0) {
        throw std::invalid_argument("map box dimensions must be positive");
      }
      boxes_.push_back({boxes[i], boxes[i+1], boxes[i+2], boxes[i+3], boxes[i+4]});
    }
    hold_forward_heading_ = node->declare_parameter<bool>(
      dwb_plugin_name_ + "." + name_ + ".hold_forward_heading", false);
    const auto prefix = dwb_plugin_name_ + "." + name_ + ".";
    // Layered framework (all off by default, so existing controllers keep
    // their behaviour): a bounded-acceleration hard check at short lead
    // times, forecasts clipped to the floor, and a cost on reversing.
    max_obstacle_accel_ = node->declare_parameter<double>(prefix + "max_obstacle_accel", 0.0);
    hard_horizon_ = node->declare_parameter<double>(prefix + "hard_horizon", 1.0);
    hard_sigma_scale_ = node->declare_parameter<double>(prefix + "hard_sigma_scale", 1.0);
    reverse_penalty_ = node->declare_parameter<double>(prefix + "reverse_penalty", 0.0);
    const auto bounds = node->declare_parameter<std::vector<double>>(
      prefix + "arena_bounds", std::vector<double>{});
    if (!bounds.empty()) {
      if (bounds.size() != 4 || bounds[0] >= bounds[1] || bounds[2] >= bounds[3]) {
        throw std::invalid_argument("arena_bounds requires min_x, max_x, min_y, max_y");
      }
      arena_ = {true, bounds[0], bounds[1], bounds[2], bounds[3]};
    }
    if (max_obstacle_accel_ < 0.0 || hard_horizon_ <= kFirstRiskTime || reverse_penalty_ < 0.0) {
      throw std::invalid_argument("invalid layered critic parameters");
    }
    diagnostics_ = rclcpp::create_publisher<msg::TrajectoryCheck>(*node, "/crowd/dynamics", rclcpp::QoS(5));
    subscription_ = node->create_subscription<msg::TrackArray>(
      "/crowd/tracks", rclcpp::QoS(5),
      [this](msg::TrackArray::ConstSharedPtr tracks) {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_ = std::move(tracks);
      });
  }

  bool prepare(
    const geometry_msgs::msg::Pose2D & pose, const nav_2d_msgs::msg::Twist2D & velocity,
    const geometry_msgs::msg::Pose2D &, const nav_2d_msgs::msg::Path2D &) override
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      batch_ = latest_;
    }
    heading_ = {std::cos(pose.theta), std::sin(pose.theta)};
    progress_x_ = pose.x;
    linear_speed_ = velocity.x;
    progress_speed_ = velocity.x * std::max(0.0, heading_.x);
    reports_.clear();
    rejected_ = 0;
    nearest_id_ = 0;
    nearest_distance_ = std::numeric_limits<double>::infinity();
    if (!batch_ || batch_->header.frame_id != costmap_ros_->getGlobalFrameID()) {
      batch_.reset();
      return true;
    }
    age_ = (clock_->now() - rclcpp::Time(batch_->header.stamp, clock_->get_clock_type())).seconds();
    if (!usableTrackAge(age_)) {
      batch_.reset();
      return true;
    }
    for (const auto & track : batch_->tracks) {
      const auto relative = separation(pose, track, age_);
      const double distance = std::hypot(relative.x, relative.y);
      if (relative.x * heading_.x + relative.y * heading_.y <= 0.0 &&
        distance < nearest_distance_)
      {
        nearest_id_ = track.id;
        nearest_distance_ = distance;
      }
    }
    return true;
  }

  double scoreTrajectory(const dwb_msgs::msg::Trajectory2D & trajectory) override
  {
    double heading_cost = 0.0;
    double map_cost = 0.0;
    for (const auto & box : boxes_) {
      for (const auto & pose : trajectory.poses) {
        const double gap = box.distance(pose.x, pose.y) - robot_radius_;
        // At 0.22 m/s with 0.1 s samples the nearest sample is within 1.1 cm.
        if (gap < 0.04 && moving(trajectory)) {
          throw dwb_core::IllegalTrajectoryException(name_, "mapped box clearance");
        }
        map_cost = std::max(map_cost, 1.5 * (0.16 - gap));
      }
    }
    if (hold_forward_heading_ && !trajectory.poses.empty()) {
      const auto heading_error = [](double angle) {
          return std::abs(std::atan2(std::sin(angle), std::cos(angle)));
        };
      const double initial = heading_error(trajectory.poses.front().theta);
      const double limit = std::max(initial, kDirectHeadingLimit) + 1e-6;
      for (const auto & pose : trajectory.poses) {
        if (heading_error(pose.theta) > limit) {
          throw dwb_core::IllegalTrajectoryException(name_, "would turn away from direct route");
        }
      }
      if (initial > kDirectHeadingLimit && trajectory.velocity.x > 1e-6) {
        throw dwb_core::IllegalTrajectoryException(name_, "must face direct route before driving");
      }
      heading_cost = heading_error(trajectory.poses.back().theta);
    }
    if (!batch_) {
      // Direct route: at speed the acceleration limit leaves no zero-speed
      // sample, so rejecting every moving candidate makes DWB fail and the
      // controller stop dead, possibly inside a sweep it was escaping. While
      // the track stream is briefly stale, forbid speeding up instead.
      const double allowed = hold_forward_heading_ ? std::abs(linear_speed_) + 1e-6 : 1e-6;
      if (std::abs(trajectory.velocity.x) > allowed) {
        throw dwb_core::IllegalTrajectoryException(name_, "no fresh track stream");
      }
      return heading_cost + map_cost;
    }
    if (batch_->staging_limit_active &&
      !canBrakeBeforeLimit(batch_->staging_limit_x - progress_x_, progress_speed_,
                         trajectory.velocity.x * std::max(0.0, heading_.x)))
    {
      throw dwb_core::IllegalTrajectoryException(name_, "cannot brake before crossing limit");
    }
    if (trajectory.time_offsets.empty() || trajectory.poses.size() < 2 ||
      trajectory.poses.size() > trajectory.time_offsets.size() + 1)
    {
      throw dwb_core::IllegalTrajectoryException(name_, "invalid trajectory timestamps");
    }

    const double reserved_speed = batch_->crossing_speed_mps;
    const double speed_cap = reserved_speed > 0.0 ? reserved_speed : 0.22;
    // Permit the next deceleration step if a scan lowers the cap while moving.
    if (trajectory.velocity.x > std::max(speed_cap, linear_speed_ - 0.045) + 1e-6) {
      throw dwb_core::IllegalTrajectoryException(name_, "exceeds crossing speed cap");
    }

    msg::TrajectoryCheck report;
    report.command_speed_mps = trajectory.velocity.x;
    report.command_turn_radps = trajectory.velocity.theta;
    report.nearest_forward_track_id = nearest_id_;
    report.nearest_forward_track_distance_m = nearest_id_ ? nearest_distance_ : kNoEstimate;
    report.inline_time_s = report.inline_lateral_distance_m = kNoEstimate;
    report.minimum_footprint_gap_m = std::numeric_limits<double>::infinity();
    report.minimum_gap_time_s = kNoEstimate;

    double cost = 0.0;
    for (std::size_t i = 1; i < trajectory.poses.size(); ++i) {
      const double start = timeAt(trajectory, i - 1);
      const double end = timeAt(trajectory, i);
      if (end <= start || end <= kFirstRiskTime) {
        continue;  // The final pose can duplicate the previous one.
      }
      for (const auto & track : batch_->tracks) {
        const auto first = separation(trajectory.poses[i - 1], track, age_ + start);
        const auto last = separation(trajectory.poses[i], track, age_ + end);
        if (track.id == nearest_id_ && std::isnan(report.inline_time_s)) {
          const double inline_fraction = alignmentFraction(first, last, heading_);
          if (inline_fraction >= 0.0) {
            const auto at_inline = interpolate(first, last, inline_fraction);
            report.inline_time_s = start + inline_fraction * (end - start);
            report.inline_lateral_distance_m =
              std::abs(-at_inline.x * heading_.y + at_inline.y * heading_.x);
          }
        }

        const double minimum = std::clamp((kFirstRiskTime - start) / (end - start), 0.0, 1.0);
        const double fraction = closestFraction(first, last, minimum);
        const auto at_closest = interpolate(first, last, fraction);
        const double lead = start + fraction * (end - start);
        const double range = std::hypot(at_closest.x, at_closest.y);
        const double footprint = robot_radius_ + track.radius;
        const double gap = range - footprint;
        if (gap < report.minimum_footprint_gap_m) {
          report.minimum_footprint_gap_m = gap;
          report.minimum_gap_time_s = lead;
        }
        if (moving(trajectory) && gap <= 0.0) {
          ++rejected_;
          throw dwb_core::IllegalTrajectoryException(name_, "predicted swept collision");
        }
        cost = std::max(cost, riskAt(track, at_closest, lead, footprint).cost);

        if (max_obstacle_accel_ > 0.0) {
          if (start < hard_horizon_ && moving(trajectory) &&
            violatesReachable(track, first, last, start, end, minimum, footprint))
          {
            ++rejected_;
            throw dwb_core::IllegalTrajectoryException(name_, "inside reachable set");
          }
        } else if (start < kUncertaintyStopTime) {
          // Evaluate the short interval separately when the closest point for
          // the entire segment is after the near-term uncertainty cutoff.
          const double near_end = std::min(end, kUncertaintyStopTime);
          const auto near_first = interpolate(first, last, minimum);
          const auto near_last = interpolate(first, last, (near_end - start) / (end - start));
          const double near_fraction = closestFraction(near_first, near_last);
          const auto near_point = interpolate(near_first, near_last, near_fraction);
          const double near_start = start + minimum * (end - start);
          const double near_time = near_start + near_fraction * (near_end - near_start);
          const auto risk = riskAt(track, near_point, near_time, footprint);
          if (risk.reject) {
            ++rejected_;
            throw dwb_core::IllegalTrajectoryException(name_, "near-term uncertainty overlap");
          }
        }
      }
    }
    if (!std::isfinite(report.minimum_footprint_gap_m)) {
      report.minimum_footprint_gap_m = kNoEstimate;
    }
    reports_.push_back(report);
    // Prefer the reserved profile among candidates that pass the live checks.
    double speed_cost = reserved_speed > 0.0 ?
      std::max(0.0, reserved_speed - trajectory.velocity.x) : 0.0;
    // Direct route only: from rest, the acceleration limit samples at most
    // 0.045 m/s, which moves too little to change GoalDist. A one-cell
    // PathDist step then makes standing still the best legal candidate
    // forever. A small preference for speed breaks that tie. The staging
    // limit and collision checks above remain hard constraints.
    if (hold_forward_heading_ && reserved_speed <= 0.0) {
      speed_cost = kDirectProgressWeight * std::max(0.0, speed_cap - trajectory.velocity.x);
    }
    speed_cost += reverse_penalty_ * std::max(0.0, -trajectory.velocity.x);
    return cost + heading_cost + map_cost + speed_cost;
  }

  void debrief(const nav_2d_msgs::msg::Twist2D & command) override
  {
    const auto selected = std::find_if(reports_.begin(), reports_.end(),
      [&command](const auto & report) {return sameCommand(report, command);});
    if (selected == reports_.end()) {
      return;
    }
    selected->header.stamp = clock_->now();
    selected->header.frame_id = costmap_ros_->getGlobalFrameID();
    selected->collision_rejected_candidates = rejected_;
    diagnostics_->publish(*selected);
  }

private:
  static bool moving(const dwb_msgs::msg::Trajectory2D & trajectory)
  {
    return std::abs(trajectory.velocity.x) > 1e-6;
  }

  static double processNoise(const msg::Track & track)
  {
    return track.process_noise > 0.0 ? track.process_noise : kWhiteAcceleration;
  }

  // Robot minus forecast obstacle centre, the centre kept inside the floor.
  RelativePoint separation(
    const geometry_msgs::msg::Pose2D & robot, const msg::Track & track, double time) const
  {
    const auto centre = arena_.clamp(
      track.x + time * track.vx, track.y + time * track.vy, track.radius);
    return {robot.x - centre.x, robot.y - centre.y};
  }

  // Hard check for lead times up to hard_horizon_: the footprint gap must
  // exceed what an obstacle with bounded acceleration could close, at the
  // segment ends and at its closest point inside the window.
  bool violatesReachable(
    const msg::Track & track, RelativePoint first, RelativePoint last,
    double start, double end, double minimum, double footprint) const
  {
    const double window_end = std::min(1.0, (hard_horizon_ - start) / (end - start));
    if (window_end < minimum) {
      return false;
    }
    const double closest = closestFraction(first, last, minimum);
    for (double fraction : {minimum, std::min(closest, window_end), window_end}) {
      const auto offset = interpolate(first, last, fraction);
      const double lead = std::max(start + fraction * (end - start), kFirstRiskTime);
      const double distance = std::hypot(offset.x, offset.y);
      const double divisor = std::max(distance, 1e-6);
      const double sigma = std::sqrt(positionVariance(
        track.covariance, age_ + lead, offset.x / divisor, offset.y / divisor, 0.0));
      if (distance - footprint <
        reachableMargin(age_ + lead, sigma, hard_sigma_scale_, max_obstacle_accel_))
      {
        return true;
      }
    }
    return false;
  }

  FootprintRisk riskAt(
    const msg::Track & track, RelativePoint offset, double lead, double footprint) const
  {
    const double distance = std::hypot(offset.x, offset.y);
    const double divisor = std::max(distance, 1e-6);
    const double sigma = std::sqrt(positionVariance(
      track.covariance, age_ + lead, offset.x / divisor, offset.y / divisor,
      processNoise(track)));
    // Include the lower endpoint of the clipped safety interval.
    return footprintRisk(std::max(lead, kFirstRiskTime + 1e-8),
                         distance - footprint, sigma, uncertainty_scale_);
  }

  std::mutex mutex_;
  msg::TrackArray::ConstSharedPtr latest_, batch_;
  rclcpp::Subscription<msg::TrackArray>::SharedPtr subscription_;
  rclcpp::Publisher<msg::TrajectoryCheck>::SharedPtr diagnostics_;
  rclcpp::Clock::SharedPtr clock_;
  std::vector<msg::TrajectoryCheck> reports_;
  RelativePoint heading_{1.0, 0.0};
  unsigned int nearest_id_{0};
  unsigned int rejected_{0};
  double nearest_distance_{0.0};
  double age_{0.0};
  double progress_x_{0.0};
  double progress_speed_{0.0};
  double linear_speed_{0.0};
  double robot_radius_{0.17};
  double uncertainty_scale_{1.0};
  bool hold_forward_heading_{false};
  double max_obstacle_accel_{0.0};
  double hard_horizon_{1.0};
  double hard_sigma_scale_{1.0};
  double reverse_penalty_{0.0};
  ArenaBounds arena_;
  std::vector<MapBox> boxes_;
};
}  // namespace crowd_dwb

PLUGINLIB_EXPORT_CLASS(crowd_dwb::PredictiveCritic, dwb_core::TrajectoryCritic)
