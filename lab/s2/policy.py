"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on queue backlog and estimated arrival demand, accounting for starting workers
    and cold-start-aware scale-down hysteresis."""
    cap = max(1e-6, obs.capacity)
    total_cur = obs.ready + obs.starting

    # Estimate arrival rate using queue delta + served work over DECIDE_EVERY.
    prev_w = mem.get("prev_waiting", obs.waiting)
    prev_t = mem.get("prev_t", obs.t)
    dt = max(1.0, obs.t - prev_t) if obs.t > prev_t else float(DECIDE_EVERY)

    # Busy fraction of ready workers: when queue > 0 they are saturated (~1.0);
    # otherwise infer from CPU (sim uses 0.15 at 100% busy, live cluster ~0.12).
    if obs.waiting > 0:
        served_rate = obs.ready * cap
    else:
        est_busy = min(1.0, obs.cpu / 0.12) if obs.ready > 0 else 0.0
        served_rate = obs.ready * cap * est_busy

    inst_arrival = max(0.0, served_rate + (obs.waiting - prev_w) / dt)
    ema_rate = mem.get("ema_rate")
    if ema_rate is None:
        ema_rate = inst_arrival
    else:
        # Respond faster to surges than drops
        alpha = 0.6 if inst_arrival > ema_rate else 0.35
        ema_rate = alpha * inst_arrival + (1.0 - alpha) * ema_rate

    mem["prev_waiting"] = obs.waiting
    mem["prev_t"] = obs.t
    mem["ema_rate"] = ema_rate

    # Target steady-state workers for incoming arrival rate (with 85% target utilization headroom)
    steady_workers = ema_rate / (cap * 0.85)
    # Backlog drain workers: clear current queue within one decision interval (or 2*SLO)
    drain_horizon = max(float(DECIDE_EVERY), min(10.0, 0.25 * obs.cold_s + 4.0))
    backlog_workers = obs.waiting / (cap * drain_horizon)

    raw_desired = math.ceil(steady_workers + backlog_workers)
    # Ensure at least 1 worker whenever there is work, and clamp to [MIN_WORKERS, MAX_WORKERS]
    raw_desired = max(MIN_WORKERS, min(MAX_WORKERS, raw_desired))

    # Avoid over-reacting to tiny transient queues when cold start is long:
    # only count queue pressure strongly if queue exceeds ~0.5s of ready capacity or is growing.
    if obs.waiting > obs.ready * cap * 0.5:
        raw_desired = max(raw_desired, math.ceil((ema_rate + obs.waiting / DECIDE_EVERY) / cap))
        raw_desired = min(MAX_WORKERS, raw_desired)

    # Scale-down hysteresis proportional to cold_s so we don't thrash workers across cold starts.
    # Starting workers can be cancelled slightly sooner if queue has completely drained.
    window = max(15.0, min(35.0, obs.cold_s * 0.85))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, raw_desired))
    hist = [(t, d) for t, d in hist if obs.t - t <= window]
    mem["recs"] = hist

    desired = raw_desired
    if desired < total_cur:
        if obs.waiting > 0:
            # Never scale down while there is still a backlog waiting
            desired = total_cur
        else:
            # Hold peak recent recommendation over the stabilization window
            held = max(d for _, d in hist)
            if obs.starting > 0 and desired < obs.ready:
                # We can cancel excess starting workers if idle, but protect ready workers
                desired = max(obs.ready, held)
            else:
                desired = held

    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
