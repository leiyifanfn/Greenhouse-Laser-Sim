"""Bounded, opt-in consistency between wall-time prediction and returned plans."""
from collections import deque
import math
import threading
import time

class SimWallRate:
    def __init__(self, window_s=3., minimum_span_s=.75, max_age_s=.3):
        self.window_s,self.minimum_span_s,self.max_age_s=window_s,minimum_span_s,max_age_s
        self.samples=deque(maxlen=128)
        self.lock=threading.Lock()
        self.epoch=0

    def observe(self, sim_ns, wall_s):
        if not isinstance(sim_ns,int) or sim_ns<0 or not math.isfinite(wall_s):
            return
        with self.lock:
            if self.samples and (sim_ns<self.samples[-1][0] or wall_s<self.samples[-1][1]):
                self.samples.clear();self.epoch+=1
            if self.samples and (sim_ns==self.samples[-1][0] or wall_s==self.samples[-1][1]):
                return
            self.samples.append((sim_ns,wall_s))
            while len(self.samples)>1 and self.samples[0][1]<wall_s-self.window_s:
                self.samples.popleft()

    def snapshot(self, now_wall):
        with self.lock:

            rows=tuple(r for r in self.samples if r[1]<=now_wall);epoch=self.epoch
        result=dict(ready=False,reason='insufficient_clock_span',epoch=epoch,samples=len(rows))
        if len(rows)<6:return result
        span=rows[-1][1]-rows[0][1];sim_span=(rows[-1][0]-rows[0][0])*1e-9
        age=now_wall-rows[-1][1]
        result.update(wall_span_s=span,sim_span_s=sim_span,age_wall_s=age)
        if not 0<=age<=self.max_age_s:
            return dict(result,reason='stale_or_future_clock')
        if span<self.minimum_span_s or sim_span<=0:return result
        return dict(result,ready=True,reason='measured_clock_rate',wall_per_sim=span/sim_span)

def point(value):
    try:result=tuple(float(v) for v in value)
    except (TypeError,ValueError):raise ValueError('invalid prediction point')
    if len(result)!=3 or not all(math.isfinite(v) for v in result):
        raise ValueError('invalid prediction point')
    return result

def consistent_plan(call, forecast, initial_target, *, budget_s, wait_s,
                    planning_lead_s, tolerance_m=.003, clock_epoch=None, clock=time.monotonic):
    'Use the existing two-call allocation for rejection retry or time correction.'
    if not all(math.isfinite(x) and x>0 for x in (budget_s,wait_s,tolerance_m)) or tolerance_m>.003:
        raise ValueError('requires existing positive planning budgets and <=3mm tolerance')
    if not math.isfinite(planning_lead_s) or planning_lead_s<0:
        raise ValueError('invalid planning lead')
    target=point(initial_target)
    deadline=clock()+min(budget_s,wait_s)
    allocation_left=budget_s
    evidence=[];requests=[];calls=0
    result=dict(ready=False,reason='consistency_budget_exhausted',calls=0,corrections=0,checks=evidence,requests=requests)
    for index in range(2):
        remaining=deadline-clock()
        if remaining<=0:break
        allocation=min(allocation_left/(2-index),remaining)
        allocation_left-=allocation
        response=call(target,allocation,remaining);calls+=1
        ok,message,wall_s,duration,waypoints=response
        requests.append(dict(call=calls,target=list(target),allocation_s=allocation,wait_s=remaining,
                             success=bool(ok),message=message,service_wall_s=wall_s))
        result.update(calls=calls,message=message,trajectory_sim_s=duration if math.isfinite(duration) else None,
                      planned_target=list(target))
        if clock()>deadline:
            return dict(result,reason='consistency_deadline')
        if not ok:
            result['reason']='planning_failed'
            if message!='planning failed':return result
            continue
        if not math.isfinite(duration) or duration<=0:
            return dict(result,reason='invalid_returned_duration')
        check=forecast(duration,0.)
        if not check.get('ready'):
            return dict(result,reason=check.get('reason','forecast_unavailable'))
        if clock_epoch is not None and check.get('epoch')!=clock_epoch:
            return dict(result,reason='clock_epoch_changed')
        try:refreshed=point(check['target'])
        except (KeyError,ValueError):return dict(result,reason='invalid_forecast_point')
        shift=math.dist(target,refreshed)
        evidence.append(dict(call=calls,planned_target=list(target),trajectory_sim_s=duration,
                             projected_target=list(refreshed),shift_m=shift,forecast=check))
        if clock()>deadline:return dict(result,reason='consistency_deadline')
        uncertainty=check.get('uncertainty_radius_m')
        if uncertainty is not None:
            limit=check.get('risk_limit_m')
            if not math.isfinite(uncertainty) or uncertainty<0:
                return dict(result,reason='invalid_forecast_uncertainty')
            risk=shift+uncertainty
            evidence[-1]['forecast_risk_m']=risk
            if limit is not None and (not math.isfinite(limit) or limit<=0):
                return dict(result,reason='invalid_forecast_risk_limit')
            if limit is not None and risk>limit and (shift<=tolerance_m or uncertainty>=limit):
                return dict(result,reason='forecast_risk_exceeded')
        if shift<=tolerance_m:return dict(result,ready=True,reason='consistent_returned_plan')
        result['reason']='returned_plan_target_inconsistent'
        if index==1:break
        correction=forecast(duration,planning_lead_s)
        if not correction.get('ready'):
            return dict(result,reason=correction.get('reason','forecast_unavailable'))
        if clock_epoch is not None and correction.get('epoch')!=clock_epoch:
            return dict(result,reason='clock_epoch_changed')
        try:target=point(correction['target'])
        except (KeyError,ValueError):return dict(result,reason='invalid_forecast_point')
        result['corrections']+=1
    return result
