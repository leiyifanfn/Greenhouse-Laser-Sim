'Fixed-scene experiment lifecycle accounting.'
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import time
from functools import wraps
from threading import RLock
from typing import Callable, Iterable, Optional

TERMINAL_STATUSES = {
    "success", "timeout", "exhausted", "runtime_error", "interrupted",
}

class ExperimentSessionError(RuntimeError):
    """Raised when the experiment recorder cannot be initialized safely."""

def synchronized(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return guarded

@dataclass
class ExperimentClock:
    monotonic: Callable[[], float] = time.monotonic
    sim_time: Callable[[], Optional[float]] = lambda: None

@dataclass
class ExperimentSession:
    initial_target_ids: Iterable[int]
    events_path: str
    summary_path: str
    task_timeout_s: Optional[float] = None
    clock: ExperimentClock = field(default_factory=ExperimentClock)
    require_patrol_complete: bool = False
    patrol_route_ids: Iterable[str] = ()
    kill_evaluation_protocol: str = "legacy_mesh_v1"
    require_surface_coverage: bool = False
    surface_coverage: Optional[object] = None

    def __post_init__(self) -> None:
        self._lock = RLock()
        ids = [int(i) for i in self.initial_target_ids]
        if not ids:
            raise ExperimentSessionError("initial_target_ids must not be empty")
        if len(ids) != len(set(ids)):
            raise ExperimentSessionError("initial_target_ids contains duplicates")
        if self.task_timeout_s is not None and self.task_timeout_s <= 0:
            raise ExperimentSessionError("task_timeout_s must be positive")
        routes = list(self.patrol_route_ids)
        if (type(self.require_patrol_complete) is not bool or
                any(not isinstance(route, str) or not route for route in routes) or
                len(routes) != len(set(routes)) or
                (self.require_patrol_complete and not routes)):
            raise ExperimentSessionError('whole-plant protocol requires unique frozen route IDs')
        if self.kill_evaluation_protocol not in ('legacy_mesh_v1', 'environment_fixed_dose_v2'):
            raise ExperimentSessionError('unknown kill evaluation protocol')
        if type(self.require_surface_coverage) is not bool:
            raise ExperimentSessionError('require_surface_coverage must be boolean')
        if self.require_surface_coverage and not self.require_patrol_complete:
            raise ExperimentSessionError('surface acceptance also requires patrol route accounting')
        self.patrol_route_ids = tuple(routes)
        self.patrol_coverage = {}
        self.initial_target_ids = frozenset(ids)
        self.deleted_target_ids: set[int] = set()
        self.status: Optional[str] = None
        self.reason: Optional[str] = None
        self.started = False
        self.start_monotonic: Optional[float] = None
        self.end_monotonic: Optional[float] = None
        self.sequence = 0
        self._ensure_output_available(self.events_path)
        self._ensure_output_available(self.summary_path)
        for path in (self.events_path, self.summary_path):
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
        self._events_fh = open(self.events_path, "x", encoding="utf-8")

    @staticmethod
    def _ensure_output_available(path: str) -> None:
        if not path:
            raise ExperimentSessionError("output path must not be empty")
        if os.path.exists(path):
            raise FileExistsError(path)

    @property
    def terminal(self) -> bool:
        return self.status is not None

    @synchronized
    def start(self) -> None:
        if self.started:
            return
        self.started = True
        self.start_monotonic = self.clock.monotonic()
        self.record_event("started", initial_target_ids=sorted(self.initial_target_ids))

    @synchronized
    def dispatch_while_running(self, send: Callable[[], None]) -> bool:
        """Atomic with finish(), including timeout from another callback group."""
        if self.terminal or self.check_timeout():
            return False
        send()
        return True

    @synchronized
    def check_timeout(self) -> bool:
        if self.terminal or not self.started or self.task_timeout_s is None:
            return False
        elapsed = self.clock.monotonic() - float(self.start_monotonic)
        if elapsed >= self.task_timeout_s:
            self.finish("timeout", "task_time_budget")
            return True
        return False

    @synchronized
    def confirm_deleted(self, target_id: int) -> bool:
        if self.terminal:
            return False
        if not self.started:
            self.start()
        pid = int(target_id)
        if pid not in self.initial_target_ids:
            self.record_event("unknown_target", target_id=pid)
            self.finish("runtime_error", "unknown_target_id")
            return False
        if pid in self.deleted_target_ids:
            self.record_event("duplicate_delete_ignored", target_id=pid)
            return False
        self.deleted_target_ids.add(pid)
        self.record_event("delete_confirmed", target_id=pid)
        return self._finish_if_complete()

    @property
    def patrol_complete(self) -> bool:
        return bool(self.patrol_route_ids) and all(
            route in self.patrol_coverage and
            self.patrol_coverage[route]['traversed'] and
            len(self.patrol_coverage[route]['executed']) ==
            self.patrol_coverage[route]['candidate_count']
            for route in self.patrol_route_ids)

    @property
    def surface_complete(self) -> bool:
        return self.surface_coverage is not None and self.surface_coverage.complete is True

    @synchronized
    def recheck_surface_coverage(self) -> bool:
        if self.terminal:
            return False
        return self._finish_if_complete()

    def _finish_if_complete(self) -> bool:
        if (self.deleted_target_ids == self.initial_target_ids and
                (not self.require_patrol_complete or self.patrol_complete) and
                (not self.require_surface_coverage or self.surface_complete)):
            reason = ('all_initial_targets_deleted_and_patrol_complete'
                      if self.require_patrol_complete else 'all_initial_targets_deleted')
            if self.require_surface_coverage:
                reason = 'all_initial_targets_deleted_and_leaf_surfaces_covered'
            self.finish('success', reason)
            return True
        return False

    @synchronized
    def begin_patrol_route(self, route_id: str, candidate_count: int) -> None:
        if self.terminal:
            return
        if (route_id not in self.patrol_route_ids or type(candidate_count) is not int
                or candidate_count <= 0):
            raise ValueError('invalid patrol route or candidate count')
        previous = self.patrol_coverage.get(route_id)
        if previous and previous['candidate_count'] != candidate_count:
            raise ValueError('frozen patrol route changed')
        if previous is None:
            self.patrol_coverage[route_id] = dict(
                candidate_count=candidate_count, executed=set(), unreachable=set(),
                failed=set(), traversed=False)
        route = self.patrol_coverage[route_id]

        route['traversed'] = (route['traversed'] and
                              len(route['executed']) == route['candidate_count'])
        self.record_event('patrol_route_started', route_id=route_id,
                          candidate_count=candidate_count)

    @synchronized
    def record_patrol_views(self, route_id: str, indices: Iterable[int], outcome: str) -> None:
        if self.terminal:
            return
        route = self.patrol_coverage.get(route_id)
        indices = list(indices)
        if (route is None or outcome not in ('executed', 'unreachable', 'failed') or
                any(type(i) is not int or not 0 <= i < route['candidate_count']
                    for i in indices)):
            raise ValueError('invalid patrol coverage evidence')
        route[outcome].update(indices)
        self.record_event('patrol_views', route_id=route_id, indices=sorted(set(indices)),
                          outcome=outcome)

    @synchronized
    def end_patrol_route(self, route_id: str) -> bool:
        if self.terminal:
            return False
        if route_id not in self.patrol_coverage:
            raise ValueError('patrol route was not started')
        self.patrol_coverage[route_id]['traversed'] = True
        self.record_event('patrol_route_traversed', route_id=route_id)
        return self._finish_if_complete()

    @synchronized
    def notify_respawn(self, target_id: int) -> None:
        if self.terminal:
            return
        if not self.started:
            self.start()
        self.record_event("unexpected_respawn", target_id=int(target_id))
        self.finish("runtime_error", "unexpected_respawn")

    def exhausted(self, reason: str) -> None:
        if not self.terminal:
            self.finish("exhausted", reason)

    def interrupted(self, reason: str = "interrupted") -> None:
        if not self.terminal:
            self.finish("interrupted", reason)

    def runtime_error(self, reason: str) -> None:
        if not self.terminal:
            self.finish("runtime_error", reason)

    @synchronized
    def finish(self, status: str, reason: str) -> None:
        if status not in TERMINAL_STATUSES:
            raise ValueError(f"bad terminal status: {status}")
        if self.terminal:
            return
        if status == "success" and self.deleted_target_ids != self.initial_target_ids:
            raise ExperimentSessionError("success requires all initial targets deleted")
        if status == 'success' and self.require_patrol_complete and not self.patrol_complete:
            raise ExperimentSessionError('success requires completed patrol coverage')
        if status == 'success' and self.require_surface_coverage and not self.surface_complete:
            raise ExperimentSessionError('success requires verified front/back leaf surface coverage')
        self.status = status
        self.reason = reason
        self.end_monotonic = self.clock.monotonic()
        self.record_event("terminal", status=status, reason=reason)
        with open(self.summary_path, "x", encoding="utf-8") as fh:
            json.dump(self.summary(), fh, indent=2, sort_keys=True)
            fh.write("\n")
        self.close()

    @synchronized
    def record_event(self, event: str, **fields) -> None:
        self.sequence += 1
        row = {
            "sequence": self.sequence,
            "event": event,
            "t_monotonic": self.clock.monotonic(),
            "t_sim": self.clock.sim_time(),
        }
        row.update(fields)
        self._events_fh.write(json.dumps(row, sort_keys=True) + "\n")
        self._events_fh.flush()

    @synchronized
    def summary(self) -> dict:
        total = len(self.initial_target_ids)
        done = len(self.deleted_target_ids)
        elapsed = None
        if self.start_monotonic is not None:
            end = self.end_monotonic
            if end is None:
                end = self.clock.monotonic()
            elapsed = end - self.start_monotonic
        return {
            "status": self.status,
            "reason": self.reason,
            "initial_target_ids": sorted(self.initial_target_ids),
            "deleted_target_ids": sorted(self.deleted_target_ids),
            "remaining_target_ids": sorted(self.initial_target_ids - self.deleted_target_ids),
            "target_completion_fraction": done / total,
            "elapsed_monotonic_s": elapsed,
            'require_patrol_complete': self.require_patrol_complete,
            'patrol_route_traversed': bool(self.patrol_route_ids) and all(
                self.patrol_coverage.get(route, {}).get('traversed', False)
                for route in self.patrol_route_ids),
            'patrol_complete': self.patrol_complete,
            'view_route_protocol_passed': (self.require_patrol_complete and
                                           self.status == 'success' and self.patrol_complete),
            'kill_evaluation_protocol': self.kill_evaluation_protocol,
            'require_surface_coverage': self.require_surface_coverage,
            'leaf_surface_coverage': (self.surface_coverage.summary()
                                      if self.surface_coverage is not None else None),
            'whole_plant_perfect': (self.kill_evaluation_protocol == 'environment_fixed_dose_v2' and
                                    self.require_patrol_complete and self.require_surface_coverage and
                                    self.status == 'success' and self.patrol_complete and self.surface_complete),
            'patrol_coverage_basis': 'completed_collision_checked_trajectories_and_endpoint_confirmation; not_optical_surface_coverage',
            'patrol_coverage': {
                route: dict(candidate_count=data['candidate_count'],
                            executed_count=len(data['executed']),
                            executed_indices=sorted(data['executed']),
                            unreachable_indices=sorted(data['unreachable']),
                            failed_indices=sorted(data['failed']),
                            unexecuted_indices=sorted(set(range(data['candidate_count'])) - data['executed']),
                            traversed=data['traversed'])
                for route, data in self.patrol_coverage.items()},
        }

    @synchronized
    def close(self) -> None:
        fh = getattr(self, "_events_fh", None)
        if fh is not None and not fh.closed:
            fh.flush()
            fh.close()
