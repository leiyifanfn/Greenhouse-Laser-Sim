#pragma once
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <deque>
#include <vector>

namespace motion_control {
enum class Owner { idle, global, local };
enum class StopOrigin { none, owner_request, internal_timeout, terminal_fault };
enum class TerminalStatus { none, succeeded, aborted, canceled };

inline int stopped_sample_count(int count, std::int64_t previous,
                                std::int64_t stamp, bool stationary) {
  if (!stationary || stamp < previous) return 0;
  return stamp > previous ? count + 1 : count;
}

inline bool stop_velocity_valid(double value, double limit, bool simulation_position_stop) {
  return std::isfinite(value) && (simulation_position_stop || std::fabs(value) <= limit);
}

class PositionWindow {
public:
  void observe(std::int64_t stamp, const std::vector<double> &position, bool valid) {
    if (!valid || position.empty()) { samples_.clear(); return; }
    for (double value : position)
      if (!std::isfinite(value)) { samples_.clear(); return; }
    if (!samples_.empty() && (stamp < samples_.back().first ||
        position.size() != samples_.back().second.size())) samples_.clear();
    if (!samples_.empty() && stamp == samples_.back().first) return;
    samples_.emplace_back(stamp, position);
    while (!samples_.empty() && samples_.front().first < stamp - 150000000)
      samples_.pop_front();
  }
  bool stable() const {
    if (samples_.size() < 3 || samples_.back().first-samples_.front().first < 100000000) return false;
    for (std::size_t j = 0; j < samples_.front().second.size(); ++j) {
      double low = samples_.front().second[j], high = low;
      for (const auto &sample : samples_) {
        low = std::min(low, sample.second[j]);
        high = std::max(high, sample.second[j]);
      }
      if (high-low > .0005) return false;
    }
    return true;
  }
  std::size_t size() const { return samples_.size(); }
private:
  std::deque<std::pair<std::int64_t, std::vector<double>>> samples_;
};

// Callers serialize access; a cancellation acknowledgement is not a terminal result.
class Ownership {
public:
  std::uint64_t acquire(Owner requested, bool stopped) {
    if (requested == Owner::idle || owner_ != Owner::idle || !stopped) return 0;
    owner_ = requested;
    stopping_ = false;
    stop_origin_ = StopOrigin::none;
    terminal_status_ = TerminalStatus::none;
    stopped_evidence_ = false;
    stop_order_ = 0;
    terminal_order_ = 0;
    return ++generation_;
  }
  bool stop(std::uint64_t generation,
            StopOrigin origin = StopOrigin::terminal_fault) {
    if (!owns(generation)) return false;
    if (!stopping_) {
      stop_origin_ = origin;
      stop_order_ = ++event_order_;
    }
    stopping_ = true;
    return true;
  }
  bool terminal(std::uint64_t generation, TerminalStatus status) {
    if (!owns(generation) || owner_ != Owner::global) return false;
    if (status == TerminalStatus::none || terminal_status_ != TerminalStatus::none) return false;
    terminal_status_ = status;
    terminal_order_ = ++event_order_;
    return true;
  }
  bool release_completed_global() {
    if (owner_ != Owner::global || terminal_status_ != TerminalStatus::succeeded || stopping_) return false;
    owner_ = Owner::idle;
    return true;
  }
  bool local_hold_sent(std::uint64_t generation) {
    if (!needs_local_hold(generation)) return false;
    terminal_status_ = TerminalStatus::succeeded;
    return true;
  }

  bool needs_local_hold(std::uint64_t generation) const {
    return owns(generation) && owner_ == Owner::local && stopping_ &&
        terminal_status_ == TerminalStatus::none;
  }
  bool observe_stopped(bool stopped) {
    if (!stopped || owner_ == Owner::idle) return false;
    if (stopping_) stopped_evidence_ = true;
    if ((owner_ == Owner::global && stopping_ &&
         terminal_status_ != TerminalStatus::none) ||
        (owner_ == Owner::local && stopping_ &&
         terminal_status_ != TerminalStatus::none)) {
      owner_ = Owner::idle;
      return true;
    }
    return false;
  }
  bool owner_abort_confirmed() const {
    return owner_ == Owner::idle && stopped_evidence_ &&
        stop_origin_ == StopOrigin::owner_request && stop_order_ < terminal_order_ &&
        (terminal_status_ == TerminalStatus::aborted ||
         terminal_status_ == TerminalStatus::canceled);
  }
  bool owns(std::uint64_t generation) const {
    return owner_ != Owner::idle && generation == generation_;
  }
  Owner owner() const { return owner_; }
  bool local_active() const { return owner_ == Owner::local && !stopping_; }
  bool stopping() const { return stopping_; }
  bool terminal_received() const { return terminal_status_ != TerminalStatus::none; }
  StopOrigin stop_origin() const { return stop_origin_; }
  TerminalStatus terminal_status() const { return terminal_status_; }
  std::uint64_t generation() const { return generation_; }
private:
  Owner owner_ = Owner::idle;
  std::uint64_t generation_ = 0;
  bool stopping_ = false;
  StopOrigin stop_origin_ = StopOrigin::none;
  TerminalStatus terminal_status_ = TerminalStatus::none;
  bool stopped_evidence_ = false;
  std::uint64_t event_order_ = 0;
  std::uint64_t stop_order_ = 0;
  std::uint64_t terminal_order_ = 0;
};
}
