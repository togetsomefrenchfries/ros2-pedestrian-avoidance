#include <array>
#include <cmath>
#include <iostream>

#include "prediction.hpp"

int main()
{
  const crowd_dwb::MapBox rotated{1., 2., 2., 1., std::acos(-1.) / 2.};
  if (rotated.distance(1., 2.) != 0. ||
    std::abs(rotated.distance(2., 2.) - 0.5) > 1e-9 ||
    std::abs(rotated.distance(1.8, 3.4) - 0.5) > 1e-9)
  {
    std::cerr << "Incorrect distance to rotated box\n";
    return 1;
  }
  using crowd_dwb::alignmentFraction;
  using crowd_dwb::advisorySpeedCost;
  if (advisorySpeedCost(0.45, 0.45, 1., 0.3) != 0. ||
    advisorySpeedCost(0.22, 0.45, 1., 0.3) <= 0. ||
    advisorySpeedCost(0., 0., 0.03, 0.22) != 0. ||
    !std::isfinite(advisorySpeedCost(0.45, 0.22, 0.03, 0.22)) ||
    advisorySpeedCost(-0.1, 0., 0.03, 0.22) != 0.)
  {
    std::cerr << "Invalid hybrid speed preference\n";
    return 1;
  }
  using crowd_dwb::canBrakeBeforeLimit;
  using crowd_dwb::closestFraction;
  using crowd_dwb::interpolate;
  using crowd_dwb::footprintRisk;
  using crowd_dwb::positionVariance;
  using crowd_dwb::usableTrackAge;
  const std::array<double, 16> covariance{
    0.01, 0.0, 0.0, 0.0,
    0.0, 0.01, 0.0, 0.0,
    0.0, 0.0, 0.04, 0.0,
    0.0, 0.0, 0.0, 0.04};
  const auto clear = footprintRisk(0.4, 0.6, 0.05, 1.0);
  const auto imminent = footprintRisk(0.4, -0.01, 0.05, 1.0);
  const auto later = footprintRisk(1.3, -0.01, 0.05, 1.0);
  const auto between = interpolate({-0.4, 0.5}, {0.4, -0.5},
                                   closestFraction({-0.4, 0.5}, {0.4, -0.5}));
  const auto same_x_pass = interpolate({-0.4, 0.6}, {0.4, 0.6},
                                       alignmentFraction({-0.4, 0.6}, {0.4, 0.6}, {1., 0.}));
  if (std::hypot(between.x, between.y) > 1e-12 ||
    std::abs(same_x_pass.x) > 1e-12 || std::abs(same_x_pass.y - 0.6) > 1e-12 ||
    alignmentFraction({-1.0, 0.0}, {-0.2, 0.0}, {1., 0.}) != -1.0 ||
    std::abs(closestFraction({-1., 0.}, {1., 0.}, 0.75) - 0.75) > 1e-12)
  {
    std::cerr << "Incorrect between-sample separation or time of alignment\n";
    return 1;
  }
  if (!canBrakeBeforeLimit(0.20, 0.22, 0.22) ||
    canBrakeBeforeLimit(0.03, 0.22, 0.22) || !canBrakeBeforeLimit(-0.03, 0.22, 0.0) ||
    !usableTrackAge(0.2) || usableTrackAge(0.7) || usableTrackAge(-0.1) ||
    clear.reject || clear.cost != 0.0 || !imminent.reject || later.reject || later.cost <= 0.0 ||
    std::abs(positionVariance(covariance, 1.0, 1., 0., 0.30) - 0.15) > 1e-12 ||
    std::abs(positionVariance(covariance, 1.0, 1., 0., 0.) - 0.05) > 1e-12 ||
    std::abs(positionVariance(covariance, 1.0, 1., 0.) - (0.05 + 0.10 / 3.0)) > 1e-12)
  {
    std::cerr << "Unexpected predictive trajectory scoring or covariance propagation\n";
    return 1;
  }
  {
    // Layered framework helpers.
    using crowd_dwb::reachableMargin;
    if (std::abs(reachableMargin(1.0, 0.05, 1.0, 0.4) - 0.25) > 1e-12 ||
      reachableMargin(0.5, 0.0, 1.0, 0.4) >= reachableMargin(1.0, 0.0, 1.0, 0.4))
    {
      std::cerr << "Incorrect reachable margin\n";
      return 1;
    }
    const crowd_dwb::ArenaBounds arena{true, -1.86, 16.86, -3.68, 3.68};
    const auto inside = arena.clamp(2.0, 1.0, 0.19);
    const auto beyond = arena.clamp(2.0, -5.0, 0.19);
    const crowd_dwb::ArenaBounds off{};
    const auto free = off.clamp(2.0, -5.0, 0.19);
    if (inside.x != 2.0 || inside.y != 1.0 || std::abs(beyond.y + 3.49) > 1e-12 ||
      beyond.x != 2.0 || free.y != -5.0)
    {
      std::cerr << "Incorrect arena clamp\n";
      return 1;
    }
    const double with_noise = positionVariance(covariance, 2.0, 1.0, 0.0, 0.30);
    const double without = positionVariance(covariance, 2.0, 1.0, 0.0, 0.0);
    if (std::abs(with_noise - without - 0.30 * 8.0 / 3.0) > 1e-12) {
      std::cerr << "Incorrect per-track process noise\n";
      return 1;
    }
  }
  return 0;
}
