#!/usr/bin/env python3
"""Synthetic vibration-series generator + test runner.

Mimics the observed data-generating process (irregular sampling, lognormal
noise with a correlated wander, low inactive floor readings, isolated
glitches, restart transients, daily/weekly cycles) and checks the
classifier against the kit's own checker, using known ground truth.
"""
import json
import math
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as M

KIT = os.path.expanduser(
    "~/workspace/makefun/kits-watch/u-quick-pika-95-7579-vibration-trend-"
    "classification-8b5c2a08-kit")
CHECKER = os.path.join(KIT, "examples/reference/checker/main.ts")


def gen_times(rng, span=90.0, rate=1.0, fixed_gap=None):
    """Irregular timestamps: about `rate` readings/day with jitter, plus
    zero or one long inactive stretch (5-20 days) with no readings, like
    the dev examples (dense sampling, occasional gaps)."""
    t = 0.0
    out = []
    gaps = []
    if fixed_gap is not None:
        gaps.append(fixed_gap)
    elif rng.random() < 0.6:
        g0 = rng.uniform(5, span - 30)
        gaps.append((g0, g0 + rng.uniform(5, 20)))
    while t < span:
        out.append(round(t, 4))
        step = rng.expovariate(rate)
        nxt = t + max(0.05, step)
        for g0, g1 in gaps:
            if t < g0 <= nxt:
                nxt = g1 + rng.expovariate(rate)
                break
        t = nxt
    return out


def ar_noise(rng, n, sigma=0.06, rho=0.55):
    """Log10 noise: iid part plus a correlated wander."""
    x = 0.0
    out = []
    for _ in range(n):
        x = rho * x + rng.gauss(0, sigma * math.sqrt(1 - rho * rho))
        out.append(x + rng.gauss(0, sigma * 0.5))
    return out


def build(rng, baseline_fn, span=90.0, b0=1.0, floor_frac=None,
          floor_blocks=True, glitch_n=2, transient=False, cycle_amp=0.0,
          fixed_gap=None):
    """baseline_fn(t) -> baseline level (linear space). Returns (t, v)."""
    t = gen_times(rng, span=span, fixed_gap=fixed_gap)
    noise = ar_noise(rng, len(t))
    floor = floor_frac if floor_frac is not None else rng.uniform(0.01, 0.10)
    floor_abs = floor * b0
    v = []
    floor_flags = []
    # inactive blocks: contiguous stretches logged at the floor level
    inactive = set()
    if floor_blocks:
        t0 = rng.uniform(5, span * 0.4)
        t1 = t0 + rng.uniform(5, 15)
        for i, tt in enumerate(t):
            if t0 <= tt <= t1:
                inactive.add(i)
    for i, tt in enumerate(t):
        base = baseline_fn(tt)
        cyc = 1.0
        if cycle_amp:
            cyc = 1.0 + cycle_amp * math.sin(2 * math.pi * tt / 7.0
                                            + rng.uniform(0, 0.1))
        val = base * cyc * (10 ** noise[i])
        is_floor = i in inactive or rng.random() < 0.12
        if is_floor:
            # an inactive reading: the low floor level
            val = floor_abs * (10 ** rng.gauss(0, 0.08))
        v.append(val)
        floor_flags.append(is_floor)
    # isolated glitches: one reading far above its neighbours, on ACTIVE
    # readings only (a glitched floor reading would bridge the floor
    # gap and break the floor split).
    act_idx = [i for i in range(len(v)) if not floor_flags[i]]
    for _ in range(glitch_n):
        if len(act_idx) > 5:
            j = rng.choice(act_idx)
            v[j] *= rng.uniform(2.5, 8.0)
    # restart transient: a brief elevation right after a long gap
    if transient:
        gaps = [(t[i + 1] - t[i], i) for i in range(len(t) - 1)]
        gaps.sort(reverse=True)
        if gaps and gaps[0][0] > 5:
            j = gaps[0][1] + 1
            for k in range(min(3, len(v) - j)):
                v[j + k] *= (2.2 - 0.5 * k)
    return t, v


def flat(b0):
    return lambda t: b0


def rise_linear(b0, tau, slope):
    return lambda t: b0 + (slope * (t - tau) if t > tau else 0.0)


def rise_exp(b0, tau, rate):
    return lambda t: b0 * (10 ** (rate * (t - tau))) if t > tau else b0


def rise_two_stage(b0, tau1, tau2, s1, s2):
    def f(t):
        if t <= tau1:
            return b0
        if t <= tau2:
            return b0 + s1 * (t - tau1)
        return b0 + s1 * (tau2 - tau1) + s2 * (t - tau2)
    return f


def rise_decel(b0, tau, total, span):
    # concave in log space: fast first, slowing later
    def f(t):
        if t <= tau:
            return b0
        u = (t - tau) / max(span - tau, 1.0)
        return b0 * (10 ** (total * (1 - (1 - u) ** 2)))
    return f


def step_fn(b0, tau, ratio, ramp=0.0, overshoot=0.0):
    def f(t):
        if t <= tau:
            return b0
        if ramp > 0 and t < tau + ramp:
            frac = (t - tau) / ramp
            lvl = b0 + (b0 * ratio - b0) * frac
            if overshoot:
                lvl += overshoot * b0 * math.sin(math.pi * frac)
            return lvl
        return b0 * ratio
    return f


def spike_fn(b0, tau, peak_ratio, width, rec_frac=1.0):
    def f(t):
        if t <= tau:
            return b0
        u = t - tau
        if u >= width:
            return b0 + (b0 * peak_ratio - b0) * (1 - rec_frac) \
                if rec_frac < 1 else b0
        # smooth bump: rises then falls back
        shape = math.sin(math.pi * u / width) ** 1.5
        return b0 + (b0 * peak_ratio - b0) * shape
    return f


def tail_rise_fn(b0, tail_start, factor):
    """Flat baseline, then a clear upward departure only at the very
    end (rule C): too few elevated readings to confirm a change."""
    return lambda t: b0 * factor if t > tail_start else b0


def return_high_fn(b0, low, t0, t1):
    """High early regime, a long low stretch, then back to the earlier
    high regime: not a change (like dev-5)."""
    def f(t):
        if t < t0 or t > t1:
            return b0
        return low
    return f


CASES = []


def case(name, label, onset, **kw):
    CASES.append((name, label, onset, kw))


def define_cases():
    rng = random.Random(20261203)
    # sustained_rise variants
    case("rise-linear", "sustained_rise", 40.0,
         fn=rise_linear(1.0, 40.0, 0.09), b0=1.0)
    case("rise-exp", "sustained_rise", 35.0,
         fn=rise_exp(2.0, 35.0, 0.016), b0=2.0)
    case("rise-two-stage", "sustained_rise", 30.0,
         fn=rise_two_stage(1.5, 30.0, 45.0, 0.02, 0.12), b0=1.5)
    case("rise-decel", "sustained_rise", 38.0,
         fn=rise_decel(1.0, 38.0, 0.9, 90.0), b0=1.0)
    case("rise-small", "sustained_rise", 42.0,
         fn=rise_linear(5.0, 42.0, 0.05), b0=5.0)
    case("rise-noisy-cycle", "sustained_rise", 40.0,
         fn=rise_exp(0.5, 40.0, 0.018), b0=0.5, cycle_amp=0.15)
    # step_stable variants
    case("step-abrupt", "step_stable", 55.0,
         fn=step_fn(1.0, 55.0, 1.35), b0=1.0)
    case("step-big", "step_stable", 50.0,
         fn=step_fn(6.0, 50.0, 4.0), b0=6.0)
    case("step-ramp", "step_stable", 48.0,
         fn=step_fn(2.0, 48.0, 2.5, ramp=4.0), b0=2.0)
    case("step-overshoot", "step_stable", 60.0,
         fn=step_fn(1.0, 60.0, 1.8, ramp=3.0, overshoot=0.6), b0=1.0)
    case("step-small", "step_stable", 70.0,
         fn=step_fn(1.0, 70.0, 1.22), b0=1.0)
    case("step-gap", "step_stable", 45.0,
         fn=step_fn(1.0, 45.0, 2.0), b0=1.0)
    # spike_recovery variants
    case("spike-wide", "spike_recovery", 40.0,
         fn=spike_fn(1.0, 40.0, 2.5, 12.0), b0=1.0)
    case("spike-narrow", "spike_recovery", 38.0,
         fn=spike_fn(0.3, 38.0, 3.0, 5.0), b0=0.3)
    case("spike-partial", "spike_recovery", 42.0,
         fn=spike_fn(1.0, 42.0, 2.2, 10.0, rec_frac=0.75), b0=1.0)
    case("spike-big", "spike_recovery", 35.0,
         fn=spike_fn(2.0, 35.0, 4.0, 15.0), b0=2.0)
    # no_change variants
    case("flat", "no_change", None, fn=flat(1.0), b0=1.0)
    case("drift-up", "no_change", None,
         fn=lambda t: 1.0 * (1 + 0.001 * t), b0=1.0)
    case("drift-down", "no_change", None,
         fn=lambda t: 3.0 * (1 - 0.001 * t), b0=3.0)
    case("flat-transient", "no_change", None, fn=flat(1.2), b0=1.2,
         transient=True)
    case("flat-glitchy", "no_change", None, fn=flat(0.8), b0=0.8,
         glitch_n=5)
    case("flat-cycle", "no_change", None, fn=flat(1.0), b0=1.0,
         cycle_amp=0.2)
    # insufficient_data: rule A (few active readings) and B (short span)
    case("insuff-few", "insufficient_data", None, fn=flat(1.0), b0=1.0,
         span=90.0, rate=0.12)
    case("insuff-short", "insufficient_data", None, fn=flat(1.0), b0=1.0,
         span=10.0)
    # insufficient_data: rule C (clear departure only at the very end,
    # 2-5 elevated readings, under 7 days)
    case("insuff-tail", "insufficient_data", None,
         fn=tail_rise_fn(1.0, 85.0, 2.0), b0=1.0)
    # no_change: a return to an earlier high regime after a long low
    # stretch is not a change (like dev-5)
    case("flat-return-high", "no_change", None,
         fn=return_high_fn(1.25, 0.4, 20.0, 55.0), b0=1.25)
    # step across a long inactive gap (no readings 40-55d)
    case("step-gap-long", "step_stable", 45.0,
         fn=step_fn(1.0, 45.0, 2.0), b0=1.0, fixed_gap=(40.0, 55.0))
    return rng


def _coverage_ok(t, onset):
    """The change must be observable: >=6 readings strictly before the
    onset spanning >=10 days, and >=7 at/after it spanning >=14 days
    (the kit's own confirmation rules)."""
    if onset is None:
        return True
    pre = [x for x in t if x < onset]
    post = [x for x in t if x >= onset]
    return (len(pre) >= 6 and len(post) >= 7
            and pre[-1] - pre[0] >= 10.0
            and post[-1] - post[0] >= 14.0)


def run():
    rng = define_cases()
    tmp = "/tmp/vibsynth"
    os.makedirs(tmp + "/in", exist_ok=True)
    os.makedirs(tmp + "/out", exist_ok=True)
    os.makedirs(tmp + "/ref", exist_ok=True)
    results = []
    for idx, (name, label, onset, kw) in enumerate(CASES):
        span = kw.pop("span", 90.0)
        rate = kw.pop("rate", 1.0)
        fn = kw.pop("fn")
        b0 = kw.pop("b0")
        # Re-roll the seed until the change is observable in the data
        # (the real generator only ships judgeable cases).
        t = v = None
        for attempt in range(20):
            r = random.Random(1000 + idx + 1000 * attempt)
            t, v = build(r, fn, span=span, b0=b0, **kw)
            if _coverage_ok(t, onset):
                break
        # keep the generator's own rate by resampling times if needed
        if rate != 1.0:
            t2 = []
            tt = 0.0
            while tt < span:
                t2.append(round(tt, 4))
                tt += max(0.05, r.expovariate(rate))
            # map values by nearest time (crude but fine for count tests)
            v2 = []
            for tt in t2:
                j = min(range(len(t)), key=lambda k: abs(t[k] - tt))
                v2.append(v[j])
            t, v = t2, v2
        data = {"timestamps": t, "values": v}
        with open(f"{tmp}/in/{name}.in", "w") as f:
            f.write(json.dumps(data) + "\n")
        ref = {"label": label, "onset_time": onset}
        with open(f"{tmp}/ref/{name}.out", "w") as f:
            f.write(json.dumps(ref) + "\n")
        got_label, got_onset = M.classify(t, v)
        with open(f"{tmp}/out/{name}.out", "w") as f:
            f.write(json.dumps({"label": got_label,
                                "onset_time": got_onset}) + "\n")
        cp = subprocess.run(["node", CHECKER, f"{tmp}/in/{name}.in",
                             f"{tmp}/ref/{name}.out", f"{tmp}/out/{name}.out"],
                            capture_output=True, text=True)
        ok = cp.returncode == 0
        results.append((name, label, onset, got_label, got_onset, ok,
                        cp.stderr.strip()))
        print(f"{name:18s} want={label}/{onset} got={got_label}/{got_onset} "
              f"-> {'PASS' if ok else 'FAIL ' + cp.stderr.strip()}")
    n_pass = sum(1 for r in results if r[5])
    print(f"\nPASS: {n_pass}/{len(results)}")
    return results


if __name__ == "__main__":
    run()
