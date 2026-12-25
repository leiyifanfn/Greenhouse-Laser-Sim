#pragma once
#include <cmath>
#include <stdexcept>

namespace motion_control {
class RecentCollision {
public:
  explicit RecentCollision(double maximum_gap) : gap_(maximum_gap) {
    if (!std::isfinite(gap_) || gap_ <= 0.) throw std::invalid_argument("collision gap");
  }
  void reset() { seen_ = consecutive_ = false; }
  void observe(double now, double scale) {
    if (!std::isfinite(now) || !std::isfinite(scale) || scale < 0. || scale > 1.) {
      reset();
      return;
    }
    consecutive_ = seen_ && now >= last_ && now-last_ <= gap_;
    last_ = now;
    seen_ = true;
  }
  bool ready(double now) const {
    return seen_ && consecutive_ && std::isfinite(now) && now >= last_ && now-last_ <= gap_;
  }
  double age(double now) const { return seen_ ? now-last_ : -1.; }
private:
  double gap_, last_ = 0.;
  bool seen_ = false, consecutive_ = false;
};
}
