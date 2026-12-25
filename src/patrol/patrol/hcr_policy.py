"""Candidate layer selection. Decisions grant no motion authority."""
from dataclasses import dataclass
from enum import Enum
import math

class Layer(str, Enum):
    KEEP = 'KEEP'
    LOCAL = 'LOCAL'
    GLOBAL = 'GLOBAL'
    SAFE_STOP = 'SAFE_STOP'

@dataclass(frozen=True)
class PlanKey:
    target_id: int
    clock_epoch: int
    scene_generation: int
    plan_generation: int

@dataclass(frozen=True)
class LayerLimits:
    keep_enter_m: float
    keep_exit_m: float
    local_capture_m: float
    risk_limit_m: float | None = None

    def __post_init__(self):
        values = (self.keep_enter_m, self.keep_exit_m, self.local_capture_m)
        if (not all(math.isfinite(value) for value in values)
                or not 0 < self.keep_enter_m <= self.keep_exit_m <= .003
                or not self.keep_exit_m <= self.local_capture_m <= .030
                or (self.risk_limit_m is not None and
                    (not math.isfinite(self.risk_limit_m) or self.risk_limit_m <= 0))):
            raise ValueError('invalid hierarchy limits')

@dataclass(frozen=True)
class LayerEvidence:
    expected_key: PlanKey
    retained_key: PlanKey | None
    deviation_m: float
    risk_m: float | None
    source_valid: bool
    motion_safe: bool
    physically_stopped: bool
    local_path_verified: bool
    local_joint_reserve_verified: bool
    global_available: bool
    wall_budget_s: float
    replan_budget: int
    local_estimate_wall_s: float
    global_estimate_wall_s: float
    hold_remaining_s: float = 0.
    failure_cooldown_remaining_s: float = 0.

@dataclass(frozen=True)
class LayerDecision:
    layer: Layer
    reason: str

def select_layer(evidence, limits, previous):
    if not evidence.source_valid or not evidence.motion_safe:
        return LayerDecision(Layer.SAFE_STOP, 'source_or_motion_safety_unconfirmed')
    if not math.isfinite(evidence.deviation_m) or evidence.deviation_m < 0:
        return LayerDecision(Layer.SAFE_STOP, 'invalid_deviation')
    if limits.risk_limit_m is not None and (
            evidence.risk_m is None or not math.isfinite(evidence.risk_m)
            or not 0 <= evidence.risk_m <= limits.risk_limit_m):
        return LayerDecision(Layer.SAFE_STOP, 'risk_unconfirmed_or_exceeded')
    within_hold = previous == Layer.KEEP or evidence.hold_remaining_s > 0
    keep = limits.keep_exit_m if within_hold else limits.keep_enter_m
    if evidence.retained_key == evidence.expected_key and evidence.deviation_m <= keep:
        return LayerDecision(Layer.KEEP, 'current_plan_valid')
    if not evidence.physically_stopped:
        return LayerDecision(Layer.SAFE_STOP, 'confirm_stop_before_switch')
    if (not math.isfinite(evidence.wall_budget_s) or evidence.wall_budget_s <= 0
            or evidence.replan_budget <= 0):
        return LayerDecision(Layer.SAFE_STOP, 'replanning_budget_exhausted')
    if evidence.failure_cooldown_remaining_s > 0:
        return LayerDecision(Layer.SAFE_STOP, 'replanning_failure_cooldown')
    if (evidence.local_path_verified and evidence.local_joint_reserve_verified
            and evidence.deviation_m <= limits.local_capture_m
            and 0 <= evidence.local_estimate_wall_s <= evidence.wall_budget_s):
        return LayerDecision(Layer.LOCAL, 'verified_local_motion_within_budget')
    if (evidence.global_available
            and 0 <= evidence.global_estimate_wall_s <= evidence.wall_budget_s):
        return LayerDecision(Layer.GLOBAL, 'bounded_global_replan')
    return LayerDecision(Layer.SAFE_STOP, 'no_qualified_plan_in_budget')
