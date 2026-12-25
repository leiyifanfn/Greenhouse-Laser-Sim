#pragma once
#include <memory>

namespace motion_control {
// The native RT bridge may retain a success request after ROS accepted cancel.
// Only finish cancellation when that exact goal has left the RT active slot.
struct NoopTerminalCancelObserver {
  void operator()(const char *) const {}
};

// Observer calls are limited to a cancel awaiting terminal confirmation.  They
// deliberately do not alter the native terminal or fallback return contract.
template<class Bridge, class ReadActive, class Result,
         class Observer = NoopTerminalCancelObserver>
bool flush_retired_cancel(const std::shared_ptr<Bridge> &goal, ReadActive read_active,
                          const std::shared_ptr<Result> &cancel_result,
                          Observer observer = {}) {
  if (!goal || !goal->gh_ || !goal->gh_->is_active()) return false;
  const bool cancel_pending = goal->gh_->is_canceling();
  if (cancel_pending) observer("before_runNonRealtime");
  goal->runNonRealtime();
  if (cancel_pending) {
    observer("after_runNonRealtime");
    if (!goal->gh_->is_active()) observer("native_terminal_after_cancel");
    observer("before_read_active");
  }
  const auto active = read_active();
  if (cancel_pending) observer("after_read_active");
  if (goal->gh_->is_canceling() && (!active || active->gh_ != goal->gh_)) {
    observer("before_fallback_cancel");
    goal->gh_->canceled(cancel_result);
    observer("after_fallback_cancel");
    observer("fallback_cancel_return");
    return true;
  }
  return false;
}
}
