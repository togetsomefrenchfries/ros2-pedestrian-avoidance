#ifndef CROWD_DWB__PREDICTION_HPP_
#define CROWD_DWB__PREDICTION_HPP_

#include <algorithm>
#include <array>
#include <cmath>

namespace crowd_dwb
{
constexpr double kWhiteAcceleration = 0.10;
constexpr double kTrackTimeout = 0.65;

inline bool usableTrackAge(double age)
{
  return age >= 0.0 && age <= kTrackTimeout;
}

inline double positionVariance(
  const std::array<double, 16> & covariance, double t, double nx, double ny,
  double white_acceleration = kWhiteAcceleration)
{
  const double h[] = {nx, ny, t * nx, t * ny};
  double variance = white_acceleration * t * t * t / 3.0;
  for (int row = 0; row < 4; ++row) {
    for (int col = 0; col < 4; ++col) {
      variance += h[row] * covariance[4 * row + col] * h[col];
    }
  }
  return std::max(0.0, variance);
}

inline bool canBrakeBeforeLimit(double distance, double speed, double requested)
{
  constexpr double control_period = 0.10;
  constexpr double deceleration = 0.45;
  const double forward = std::max({0.0, speed, requested});
  return requested <= 0.0 ||
         forward * control_period + forward * forward / (2.0 * deceleration) <= distance;
}

inline double advisorySpeedCost(
  double requested, double reserved, double limit_distance, double progress_speed)
{
  const double target = reserved > 0.0 ? reserved : 0.22;
  const bool room = canBrakeBeforeLimit(limit_distance, progress_speed, target);
  // Reverse is costed separately, so a stopped reference does not penalize it twice.
  return std::abs(std::max(0.0, requested) - (room ? target : 0.0));
}

struct RelativePoint
{
  double x;
  double y;
};

// Box in the known odom-aligned floor plan. Dimensions are full widths.
struct MapBox
{
  double x, y, width, depth, yaw;

  double distance(double px, double py) const
  {
    const double dx = px - x, dy = py - y;
    const double c = std::cos(yaw), s = std::sin(yaw);
    const double u = std::abs(c * dx + s * dy) - width * 0.5;
    const double v = std::abs(-s * dx + c * dy) - depth * 0.5;
    return std::hypot(std::max(u, 0.0), std::max(v, 0.0));
  }
};

inline RelativePoint interpolate(RelativePoint first, RelativePoint last, double fraction)
{
  return {first.x + fraction * (last.x - first.x),
          first.y + fraction * (last.y - first.y)};
}

inline double closestFraction(RelativePoint first, RelativePoint last, double minimum = 0.0)
{
  const double dx = last.x - first.x;
  const double dy = last.y - first.y;
  const double squared_displacement = dx * dx + dy * dy;
  if (squared_displacement <= 1e-12) {
    return minimum;
  }
  return std::clamp(-(first.x * dx + first.y * dy) / squared_displacement, minimum, 1.0);
}

inline double alignmentFraction(RelativePoint first, RelativePoint last, RelativePoint heading)
{
  const double before = first.x * heading.x + first.y * heading.y;
  const double after = last.x * heading.x + last.y * heading.y;
  if (std::abs(before) <= 1e-9) {
    return 0.0;
  }
  if (before * after > 0.0) {
    return -1.0;
  }
  return std::clamp(before / (before - after), 0.0, 1.0);
}

// Worst-case extra displacement of an obstacle over `lead` seconds when its
// acceleration is bounded by `accel`, on top of the tracked uncertainty
// sigma (without process noise; the bound replaces it). Used as a hard
// constraint at short lead times only, where it holds for any motion
// pattern: reversals, turns and stops included.
inline double reachableMargin(double lead, double sigma, double sigma_scale, double accel)
{
  return 0.5 * accel * lead * lead + sigma_scale * sigma;
}

// Inner floor rectangle; a forecast centre is kept a radius inside it.
struct ArenaBounds
{
  bool active{false};
  double min_x{0.0}, max_x{0.0}, min_y{0.0}, max_y{0.0};

  RelativePoint clamp(double x, double y, double radius) const
  {
    if (!active) {
      return {x, y};
    }
    const auto limit = [radius](double value, double low, double high) {
        return low + radius > high - radius ? 0.5 * (low + high) :
               std::clamp(value, low + radius, high - radius);
      };
    return {limit(x, min_x, max_x), limit(y, min_y, max_y)};
  }
};

struct FootprintRisk
{
  bool reject;
  double cost;
};

inline FootprintRisk footprintRisk(double lead, double gap, double sigma, double scale)
{
  const double near_allowance = std::min(0.12, scale * sigma);
  const bool reject = lead > 0.05 && lead <= 0.8 && gap < near_allowance;
  const double shortfall = std::max(0.0, 0.30 + scale * sigma - gap);
  return {reject, shortfall * shortfall / (1.0 + lead)};
}
}  // namespace crowd_dwb

#endif  // CROWD_DWB__PREDICTION_HPP_
