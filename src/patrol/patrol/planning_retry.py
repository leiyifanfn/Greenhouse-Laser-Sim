"""Bounded two-attempt planning with one allocation and wall deadline."""
import math
import time

def plan_with_retry(call, budget_s, wait_s, clock=time.monotonic):
    if not all(math.isfinite(v) and v > 0 for v in (budget_s, wait_s)):
        raise ValueError('retry requires explicit positive finite budgets')
    deadline = clock() + min(budget_s, wait_s)
    allocation_left = budget_s
    last = (False, 'retry budget exhausted', -1.0, -1.0, -1)
    attempts = 0
    for index in range(2):
        remaining = deadline-clock()
        if remaining <= 0:
            break
        allocation = min(allocation_left/(2-index), remaining)
        allocation_left -= allocation
        last = call(allocation, remaining)
        attempts += 1

        if last[0] or last[1] != 'planning failed':
            break
    return last, attempts
