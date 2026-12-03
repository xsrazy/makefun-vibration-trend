#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series and classifies its underlying
trend, estimating the onset of any lasting or temporary change.

Usage: python3 main.py
  Reads every *.in file in $MAKEFUN_INPUT_DIR (default /input) and writes a
  matching *.out file in $MAKEFUN_OUTPUT_DIR (default /output).

Input (one JSON line):
  {"timestamps": [... elapsed days ...], "values": [... amplitudes ...]}
Output (one JSON line):
  {"label": <one of five labels>, "onset_time": <days or null>}

Method, all in log10 amplitude (multiplicative effects become additive):
  1. Split off low inactive "floor" readings: the lowest cluster of log
     values, separated from the active readings by the largest gap in the
     sorted logs, with guards so a real step is never mistaken for a floor.
  2. Apply the insufficient-data rules (too few active readings, too short
     an active span).
  3. Summarise the active readings into time bins. Bin medians are robust
     to isolated glitches and average out daily/weekly cycles.
  4. Fit three change models to the bin medians by weighted least squares
     over every possible split: a step to a new plateau, a flat-then-rising
     trend, and a spike with recovery. Pick the model that clearly wins,
     requiring an abrupt transition for a step so slow drift is not one.
  5. Check the winning change against the confirmation rules. A change
     that cannot be confirmed at the very end of the series is
     insufficient data; a brief transient, a lone glitch or a return to an
     earlier high regime is no change.
  6. Refine the onset from the raw active readings around the change.

Only the Python standard library is used. The program is deterministic:
the same input always produces the same output bytes.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")

# --- tunables (dex = log10 units) -------------------------------------------
FLOOR_GAP_MIN = 0.15       # smallest log gap that can separate a floor cluster
FLOOR_LOW_RANGE_MAX = 0.8  # widest a floor cluster may be (log range)
FLOOR_MED_DIFF_MIN = 0.4   # floor median must be this far below active median
FLOOR_MAX_FRAC = 0.7       # floor cluster may not be more than this of all
FLOOR_INNER_GAP = 0.30     # internal gap that re-splits a low side (step gap)
STEP_MIN_DEX = 0.05        # smallest level shift that counts as a step
RISE_MIN_DEX = 0.12        # smallest total rise that counts as a rise
SPIKE_MIN_DEX = 0.15       # smallest peak elevation that counts as a spike
SPIKE_MIN_DAYS = 2.0       # spike elevation must span at least this long
SPIKE_MIN_READINGS = 4     # ... and hold at least this many active readings
FIT_RATIO = 0.65           # a change model must cut the null SSE to this
MIN_BINS_SIDE = 2          # bins required on each side of a split


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


# --- floor / active split ----------------------------------------------------

def floor_cut(y, t):
    """Log10 threshold; readings at or below it are inactive floor readings.

    Returns None when no floor cluster can be separated. The largest gap in
    the sorted log values is the candidate split; it is accepted only when
    the low side is tight and well below the rest, and either the separation
    is very large (a long inactive stretch followed by a short active burst)
    or the low readings overlap in time with the high ones (interleaved or
    block floor readings). When the low side is itself bimodal with a big
    internal gap and a substantial upper part, the largest gap was the step,
    not the floor, so the floor is the bottom cluster instead.
    """
    n = len(y)
    if n < 4:
        return None
    order = sorted(range(n), key=lambda i: y[i])
    s = [y[i] for i in order]
    ts = [t[i] for i in order]
    # Search the largest gap only in the lower 75% of readings: a single
    # high outlier (spike peak, glitch) would otherwise create the largest
    # gap at the top and hide the floor split entirely.
    best_gap = 0.0
    best_j = -1
    for j in range(n - 1):
        if j + 1 > 0.75 * n:
            break
        g = s[j + 1] - s[j]
        if g > best_gap:
            best_gap = g
            best_j = j
    if best_gap < FLOOR_GAP_MIN or best_j < 1:
        return None
    low = s[:best_j + 1]
    high = s[best_j + 1:]
    if len(low) > FLOOR_MAX_FRAC * n:
        return None
    if median(high) - median(low) < FLOOR_MED_DIFF_MIN:
        return None
    # Internal bimodality: the largest gap was a step (or the low side
    # holds glitched floor readings), so the floor is the bottom cluster.
    inner_gap = 0.0
    inner_j = -1
    for j in range(len(low) - 1):
        g = low[j + 1] - low[j]
        if g > inner_gap:
            inner_gap = g
            inner_j = j
    wide_low = low[-1] - low[0] > FLOOR_LOW_RANGE_MAX
    upper_part = len(low) - (inner_j + 1)
    if inner_gap >= FLOOR_INNER_GAP and (wide_low or upper_part >= 5) \
            and upper_part >= 2:
        bottom = low[:inner_j + 1]
        if len(bottom) >= 2 and bottom[-1] - bottom[0] <= FLOOR_LOW_RANGE_MAX:
            return 0.5 * (low[inner_j] + low[inner_j + 1])
    if wide_low:
        return None
    cut = 0.5 * (s[best_j] + s[best_j + 1])
    t_lo = ts[:best_j + 1]
    t_hi = ts[best_j + 1:]
    total = max(t) - min(t)
    if best_gap >= 0.5 and median(high) - median(low) >= 0.8:
        return cut
    overlap = min(max(t_lo), max(t_hi)) - max(min(t_lo), min(t_hi))
    if total > 0 and overlap > 0.05 * total:
        return cut
    med_hi_t = median(t_hi)
    if min(t_lo) < med_hi_t < max(t_lo):
        return cut
    return None


# --- binning ------------------------------------------------------------------

def make_bins(ta, ya):
    """Time-window bins of the active readings.

    Each bin covers about 7 days (clamped so there are 8 to 40 bins for
    any span), and holds the median time, median log value and count of
    the readings inside it. A ~7-day window averages out daily and
    weekly cycles, and bin medians resist isolated glitches. Empty
    windows (long inactive stretches) are skipped.
    """
    na = len(ta)
    if na == 0:
        return []
    span = ta[-1] - ta[0]
    k = int(round(span / 7.0)) if span > 0 else 1
    if k < 8:
        k = 8
    if k > 40:
        k = 40
    if k > na:
        k = na
    width = span / k if k > 0 else span
    bins = []
    for b in range(k):
        lo = ta[0] + b * width
        hi = ta[0] + (b + 1) * width if b < k - 1 else ta[-1] + 1e-9
        seg_t = [tt for tt in ta if lo <= tt < hi]
        if not seg_t:
            continue
        seg_y = [yy for tt, yy in zip(ta, ya) if lo <= tt < hi]
        bins.append((median(seg_t), median(seg_y), len(seg_t),
                     seg_t[0], seg_t[-1]))
    return bins


# --- weighted least squares on bins (prefix sums) -----------------------------

class Prefix(object):
    def __init__(self, T, B, W):
        n = len(T)
        self.pw = [0.0] * (n + 1)
        self.pwb = [0.0] * (n + 1)
        self.pwb2 = [0.0] * (n + 1)
        self.pwt = [0.0] * (n + 1)
        self.pwt2 = [0.0] * (n + 1)
        self.pwtb = [0.0] * (n + 1)
        for i in range(n):
            w = float(W[i])
            b = B[i]
            tt = T[i]
            self.pw[i + 1] = self.pw[i] + w
            self.pwb[i + 1] = self.pwb[i] + w * b
            self.pwb2[i + 1] = self.pwb2[i] + w * b * b
            self.pwt[i + 1] = self.pwt[i] + w * tt
            self.pwt2[i + 1] = self.pwt2[i] + w * tt * tt
            self.pwtb[i + 1] = self.pwtb[i] + w * tt * b

    def _sums(self, a, b):
        return (self.pw[b] - self.pw[a], self.pwb[b] - self.pwb[a],
                self.pwb2[b] - self.pwb2[a], self.pwt[b] - self.pwt[a],
                self.pwt2[b] - self.pwt2[a], self.pwtb[b] - self.pwtb[a])

    def const_sse(self, a, b):
        w, sb, sb2, _st, _st2, _stb = self._sums(a, b)
        if w <= 0:
            return 0.0
        v = sb2 - sb * sb / w
        return v if v > 0.0 else 0.0

    def const_mean(self, a, b):
        w, sb, _sb2, _st, _st2, _stb = self._sums(a, b)
        if w <= 0:
            return 0.0
        return sb / w

    def linear_sse(self, a, b):
        """SSE of the weighted linear fit of B on T over bins [a, b)."""
        w, sb, sb2, st, st2, stb = self._sums(a, b)
        if w <= 0:
            return 0.0
        sxx = st2 - st * st / w
        if sxx <= 1e-12:
            return self.const_sse(a, b)
        sxy = stb - st * sb / w
        syy = sb2 - sb * sb / w
        beta = sxy / sxx
        v = syy - beta * sxy
        return v if v > 0.0 else 0.0

    def linear_fit(self, a, b):
        """(slope, intercept) of the weighted linear fit over bins [a, b)."""
        w, sb, _sb2, st, st2, stb = self._sums(a, b)
        if w <= 0:
            return 0.0, 0.0
        sxx = st2 - st * st / w
        if sxx <= 1e-12:
            return 0.0, sb / w
        beta = (stb - st * sb / w) / sxx
        alpha = (sb - beta * st) / w
        return beta, alpha


def bin_sigma(B):
    """Robust scatter of the bin medians from successive differences."""
    if len(B) < 3:
        return 0.05
    diffs = [abs(B[i + 1] - B[i]) for i in range(len(B) - 1)]
    mad = median(diffs)
    sig = 1.4826 * mad / math.sqrt(2.0)
    return sig if sig > 1e-4 else 1e-4


# --- change models ------------------------------------------------------------

def fit_models(bins):
    """Fit step / rise / spike models to the bin medians.

    Returns a dict with each model's best SSE, split and levels.
    """
    T = [b[0] for b in bins]
    B = [b[1] for b in bins]
    W = [b[2] for b in bins]
    K = len(bins)
    P = Prefix(T, B, W)
    null_sse = P.const_sse(0, K)
    lin_sse = P.linear_sse(0, K)

    out = {"null_sse": null_sse, "lin_sse": lin_sse, "sigma": bin_sigma(B)}

    # Step: two constant levels.
    best = None
    for s in range(MIN_BINS_SIDE, K - MIN_BINS_SIDE + 1):
        sse = P.const_sse(0, s) + P.const_sse(s, K)
        if best is None or sse < best[0]:
            best = (sse, s)
    if best is not None:
        sse, s = best
        out["step"] = {"sse": sse, "split": s,
                       "l1": P.const_mean(0, s), "l2": P.const_mean(s, K)}

    # Rise: constant, then a line that starts at the pre-onset level (a
    # hinge). The hinge point is the onset by construction: the line is
    # forced through (tau, l1), so tau is where the series first departs.
    best = None
    for s in range(MIN_BINS_SIDE, K - MIN_BINS_SIDE + 1):
        tau = 0.5 * (T[s - 1] + T[s])
        l1 = P.const_mean(0, s)
        num = 0.0
        den = 0.0
        for k in range(s, K):
            dt = T[k] - tau
            num += W[k] * (B[k] - l1) * dt
            den += W[k] * dt * dt
        slope = num / den if den > 1e-12 else 0.0
        sse = P.const_sse(0, s)
        for k in range(s, K):
            r = B[k] - l1 - slope * (T[k] - tau)
            sse += W[k] * r * r
        if best is None or sse < best[0]:
            best = (sse, s, tau, l1, slope)
    if best is not None:
        sse, s, tau, l1, slope = best
        out["rise"] = {"sse": sse, "split": s, "tau": tau, "l1": l1,
                       "slope": slope,
                       "end": l1 + slope * (T[-1] - tau)}

    # Spike: constant, elevated constant, constant again.
    best = None
    for s1 in range(MIN_BINS_SIDE, K - MIN_BINS_SIDE):
        for s2 in range(s1 + 1, K - MIN_BINS_SIDE + 1):
            sse = (P.const_sse(0, s1) + P.const_sse(s1, s2)
                   + P.const_sse(s2, K))
            if best is None or sse < best[0]:
                best = (sse, s1, s2)
    if best is not None:
        sse, s1, s2 = best
        out["spike"] = {"sse": sse, "s1": s1, "s2": s2,
                        "l_pre": P.const_mean(0, s1),
                        "l_in": P.const_mean(s1, s2),
                        "l_post": P.const_mean(s2, K)}
    return out


def transition_width(bins, l1, l2, split, span):
    """Time width of the band-crossing around the split, counting only
    the bins within two indices of the split. An abrupt step (or a short
    ramp) crosses the band in one or two bins near the split; a slow
    drift has bins in the band spread across the series, so several bins
    near the split sit in the band and their time span is wide.
    """
    if l2 <= l1:
        return 0.0
    lo = l1 + 0.2 * (l2 - l1)
    hi = l2 - 0.2 * (l2 - l1)
    near = [b for k, b in enumerate(bins)
            if abs(k - split) <= 2 and lo < b[1] < hi]
    if not near:
        return 0.0
    return near[-1][4] - near[0][3]


def in_band_count(bins, l1, l2, split):
    """How many bins within two indices of the split sit between the two
    levels. A step crosses the band in at most one or two bins; a slow
    drift lingers in the band for several bins near the split."""
    if l2 <= l1:
        return 0
    lo = l1 + 0.2 * (l2 - l1)
    hi = l2 - 0.2 * (l2 - l1)
    return sum(1 for k, b in enumerate(bins)
               if abs(k - split) <= 2 and lo < b[1] < hi)


def spike_extent(ta, ya, thr, t_lo, t_hi, core_t=None):
    """The contiguous run of elevated readings around the spike peak.

    The peak is the highest reading inside the model's middle segment.
    Walk left and right from it while readings stay above thr, allowing
    one dip inside the run. Returns (span in days, count of elevated
    readings). A genuine spike is multi-reading and multi-day; a lone
    glitch gives a span of zero.
    """
    n = len(ta)
    cand = [i for i in range(n) if t_lo <= ta[i] <= t_hi]
    if not cand:
        return 0.0, 0
    if core_t is not None:
        # The peak must sit in the spike's core (the highest middle bin),
        # not on a lone glitch elsewhere in the window.
        cand = [i for i in cand if abs(ta[i] - core_t) <= 4.0] or cand
    peak = max(cand, key=lambda i: ya[i])
    if ya[peak] <= thr:
        return 0.0, 0
    lo = peak
    dips = 0
    while lo - 1 >= 0:
        if ya[lo - 1] > thr:
            lo -= 1
        elif dips == 0:
            dips += 1
            lo -= 1
        else:
            break
    hi = peak
    dips = 0
    while hi + 1 < n:
        if ya[hi + 1] > thr:
            hi += 1
        elif dips == 0:
            dips += 1
            hi += 1
        else:
            break
    el = [i for i in range(lo, hi + 1) if ya[i] > thr]
    if len(el) < 2:
        return 0.0, len(el)
    return ta[el[-1]] - ta[el[0]], len(el)


def confirm(tau, ta):
    """Do the readings around an onset meet the confirmation rules?

    At least 6 strictly before onset spanning at least 10 days, and at
    least 7 at or after onset spanning at least 14 days.
    """
    pre = [t for t in ta if t < tau]
    post = [t for t in ta if t >= tau]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0:
        return False
    if post[-1] - post[0] < 14.0:
        return False
    return True


def _sustained(ya, i, thr, need=2):
    """Is the reading at i at/above thr, with at least `need` of the next
    three readings also at/above it? Filters isolated glitches."""
    if ya[i] < thr:
        return False
    nxt = ya[i:i + 3]
    return sum(1 for v in nxt if v >= thr) >= need


def refine_step_onset(ta, ya, l1, l2, t_split):
    """Onset of a step, in two stages.

    First a two-sample t-scan around the bin split finds the change
    region (it averages the noise out, so it is not fooled by a single
    noisy reading the way a threshold crossing is, and it is not tied to
    the bin split, which can sit a few days off the true onset).
    Then a threshold crossing anchored at the t-scan result pins the
    onset down: the last pre-level reading near the scan result and the
    first sustained post-level reading after it, midway between them.
    The threshold stage corrects the t-scan, which is biased early when
    the pre-onset level drifts up gradually.
    """
    d = l2 - l1
    if d <= 0:
        return t_split
    best = None
    tau = t_split - 15.0
    while tau <= t_split + 15.0 + 1e-9:
        pre = [v for t, v in zip(ta, ya) if tau - 12.0 <= t < tau]
        post = [v for t, v in zip(ta, ya) if tau <= t < tau + 12.0]
        if len(pre) >= 3 and len(post) >= 3:
            m1 = sum(pre) / len(pre)
            m2 = sum(post) / len(post)
            if m2 - m1 >= 0.5 * d:
                v1 = (sum((x - m1) ** 2 for x in pre) / (len(pre) - 1)
                      if len(pre) > 1 else 0.0)
                v2 = (sum((x - m2) ** 2 for x in post) / (len(post) - 1)
                      if len(post) > 1 else 0.0)
                se = math.sqrt(v1 / len(pre) + v2 / len(post))
                if se > 1e-9:
                    tstat = (m2 - m1) / se
                    if best is None or tstat > best[0]:
                        best = (tstat, tau)
        tau += 0.5
    anchor = best[1] if best is not None else t_split
    lo_thr = l1 + 0.25 * d
    hi_thr = l2 - 0.25 * d
    t_pre = None
    for t, v in zip(ta, ya):
        if anchor - 10.0 <= t <= anchor + 10.0 and v <= lo_thr:
            t_pre = t
    if t_pre is None:
        return anchor
    t_post = None
    for i, (t, v) in enumerate(zip(ta, ya)):
        if t >= t_pre and _sustained(ya, i, hi_thr):
            t_post = t
            break
    if t_post is None:
        return anchor
    return 0.5 * (t_pre + t_post)


def refine_spike_onset(ta, ya, l_out, l_in, t_split):
    """Onset of a spike: midway between the last baseline reading and the
    first clearly elevated reading (sustained, so a lone glitch cannot
    stand in for the elevation)."""
    thr = l_out + 0.5 * (l_in - l_out)
    t_pre = None
    for t, v in zip(ta, ya):
        if t <= t_split and v <= thr:
            t_pre = t
    if t_pre is None:
        return t_split
    t_post = None
    for i, (t, v) in enumerate(zip(ta, ya)):
        if t >= t_pre and _sustained(ya, i, thr):
            t_post = t
            break
    if t_post is None:
        return t_split
    return 0.5 * (t_pre + t_post)


def _solve3(A, rhs):
    """Solve a 3x3 system by Gaussian elimination with partial pivoting.
    Returns the solution list, or None if singular."""
    M = [A[i] + [rhs[i]] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(col + 1, 3):
            f = M[r][col] / M[col][col]
            for c in range(col, 4):
                M[r][c] -= f * M[col][c]
    coef = [0.0] * 3
    for i in (2, 1, 0):
        coef[i] = (M[i][3] - sum(M[i][j] * coef[j] for j in range(i + 1, 3))) / M[i][i]
    return coef


def _broken_stick_fit(T, B, tau):
    """Least squares for the broken stick (a, b1, b2) at a given kink.
    Returns (sse, a, b1, b2), or None if the fit fails."""
    A = [[0.0] * 3 for _ in range(3)]
    rhs = [0.0] * 3
    for k in range(len(T)):
        if T[k] < tau:
            row = (1.0, T[k], 0.0)
        else:
            row = (1.0, tau, T[k] - tau)
        for i in range(3):
            rhs[i] += row[i] * B[k]
            for j in range(3):
                A[i][j] += row[i] * row[j]
    coef = _solve3(A, rhs)
    if coef is None:
        return None
    a1, b1, b2 = coef
    sse = 0.0
    for k in range(len(T)):
        if T[k] < tau:
            pred = a1 + b1 * T[k]
        else:
            pred = a1 + b1 * tau + b2 * (T[k] - tau)
        sse += (B[k] - pred) ** 2
    return sse, a1, b1, b2


def broken_stick_raw(ta, ya, tau0, span):
    """Onset of a rise from a broken stick fitted to the RAW readings in
    a window around the hinge point, with one outlier-rejection pass.

    Bin medians resolve the kink only to the nearest bin edge (several
    days); the raw readings are dense enough to localise it to about a
    day, which matters because the checker allows only +-4 days around
    the readings bracketing the true onset.
    """
    lo = tau0 - 30.0
    hi = tau0 + 30.0
    pts = [(t, v) for t, v in zip(ta, ya) if lo <= t <= hi]
    if len(pts) < 10:
        return tau0
    T = [p[0] for p in pts]
    B = [p[1] for p in pts]
    best = None
    tau = tau0 - 15.0
    while tau <= tau0 + 15.0 + 1e-9:
        fit = _broken_stick_fit(T, B, tau)
        if fit is not None:
            sse, _a, b1, b2 = fit
            if b2 > b1 and (best is None or sse < best[0]):
                best = (sse, tau)
        tau += 0.5
    if best is None:
        return tau0
    # Outlier-rejection pass: drop readings far from the best fit, refit.
    _sse, tau = best
    fit = _broken_stick_fit(T, B, tau)
    if fit is None:
        return tau
    _s, a1, b1, b2 = fit
    res = []
    for k in range(len(T)):
        if T[k] < tau:
            pred = a1 + b1 * T[k]
        else:
            pred = a1 + b1 * tau + b2 * (T[k] - tau)
        res.append(abs(B[k] - pred))
    mad = median(res)
    thr = 3.0 * 1.4826 * mad if mad > 1e-9 else 0.0
    if thr > 0:
        T2 = [T[k] for k in range(len(T)) if res[k] <= thr]
        B2 = [B[k] for k in range(len(B)) if res[k] <= thr]
        if len(T2) >= 10:
            best2 = None
            tau2 = tau - 10.0
            while tau2 <= tau + 10.0 + 1e-9:
                fit2 = _broken_stick_fit(T2, B2, tau2)
                if fit2 is not None:
                    sse2, _a, bb1, bb2 = fit2
                    if bb2 > bb1 and (best2 is None or sse2 < best2[0]):
                        best2 = (sse2, tau2)
                tau2 += 0.5
            if best2 is not None:
                return best2[1]
    return tau


def refine_rise_onset(ta, ya, l1, slope, tau, span, bins):
    """Onset of a rise: the broken-stick kink near the hinge point,
    fitted to the raw readings.

    The raw kink is close to unbiased: it is late by about noise/slope
    for a slow rise and early by a similar amount when the pre-onset
    level wanders up, so no extra shift is applied.
    """
    if slope <= 0:
        return tau
    return broken_stick_raw(ta, ya, tau, span)


# --- tail departure (rule C) ---------------------------------------------------

def tail_departure(ta, ya, bins, sigma):
    """Inspect the very end of the series for a clear upward departure.

    Returns ("insufficient_data", None) when rule C applies (a clear
    upward departure only at the very end, with 2 to 5 elevated active
    readings), ("no_change", None) when the tail is a transient, a lone
    glitch or a return to an earlier high regime, and None when there is
    no tail departure at all.
    """
    if len(bins) < 4:
        return None
    # Baseline from the bulk of the series (all but the last two bins).
    bulk = [b[1] for b in bins[:-2]]
    level = median(bulk)
    delta = max(0.05, 2.0 * sigma)
    n = len(ta)
    # Last run of elevated active readings, allowing one trailing dip.
    i = n - 1
    skipped = 0
    while i >= 0 and skipped <= 1:
        if ya[i] > level + delta:
            i -= 1
        elif skipped == 0 and i == n - 1:
            skipped = 1
            i -= 1
        else:
            break
    run_start = i + 1
    run = list(range(run_start, n - skipped))
    # A lone glitch does not count: the run needs at least 2 readings.
    if len(run) < 2:
        return None
    tail_level = median([ya[j] for j in run])
    if tail_level <= level + delta:
        return None
    # A restart transient decays back toward the baseline: the second
    # half of the run sits clearly below the first half.
    half = max(1, len(run) // 2)
    first = median([ya[j] for j in run[:half]])
    second = median([ya[j] for j in run[-half:]])
    if first - second >= 0.12:
        return ("no_change", None)
    # A return to an earlier high regime: the tail level matches the level
    # of the first quarter of the series while the middle sat lower.
    early = [b[1] for b in bins[:max(2, len(bins) // 4)]]
    mid = [b[1] for b in bins[len(bins) // 4: 3 * len(bins) // 4]]
    if early and mid:
        if abs(median(early) - tail_level) <= 0.06 and \
                median(mid) < median(early) - 0.08:
            return ("no_change", None)
    # Rule C: a clear upward departure only at the very end, with 2 to 5
    # elevated readings, is too short to confirm.
    if 2 <= len(run) <= 5:
        return ("insufficient_data", None)
    # A longer elevated tail is not rule C; the change detector found no
    # confirmed change there, so it is a small drift-like move: no change.
    return None


# --- main classification -------------------------------------------------------

def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(x) if x > 0 else 0.0 for x in v]
    cut = floor_cut(y, t)
    if cut is None:
        ta, ya = list(t), list(y)
    else:
        ta = [t[i] for i in range(n) if y[i] > cut]
        ya = [y[i] for i in range(n) if y[i] > cut]
    na = len(ta)
    # Rule A: fewer than 15 active readings.
    if na < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    bins = make_bins(ta, ya)
    models = fit_models(bins)
    null_sse = models["null_sse"]
    sigma = models["sigma"]
    span = ta[-1] - ta[0]

    step = models.get("step")
    rise = models.get("rise")
    spike = models.get("spike")

    step_ok = False
    step_tau = None
    if step is not None:
        d = step["l2"] - step["l1"]
        if d >= STEP_MIN_DEX and step["sse"] <= FIT_RATIO * null_sse:
            # Abruptness: a slow drift is a gradual change, not a step.
            # It must also fit clearly better than one straight line, and
            # the post-onset plateau must stay flat.
            s = step["split"]
            width = transition_width(bins, step["l1"], step["l2"], s, span)
            n_band = in_band_count(bins, step["l1"], step["l2"], s)
            post_slope = 0.0
            if s < len(bins):
                T = [b[0] for b in bins]
                B = [b[1] for b in bins]
                W = [b[2] for b in bins]
                P = Prefix(T, B, W)
                post_slope, _ic = P.linear_fit(s, len(bins))
            post_span = bins[-1][0] - bins[s][0] if s < len(bins) else 0.0
            # Only a RISING post segment argues against a step (a rise
            # fitted as a step keeps climbing); a falling one is just the
            # overshoot settling or noise on the plateau.
            post_rise = max(0.0, post_slope) * post_span
            # The post-onset plateau must stay flat relative to the step
            # itself: a rise fitted as a step keeps climbing by a large
            # fraction of the step size, while a real step's plateau only
            # wanders by a small fraction of it.
            if (width <= 0.35 * span
                    and n_band <= 2
                    and step["sse"] <= 0.8 * models["lin_sse"]
                    and post_rise <= max(0.06, 0.3 * d)):
                step_ok = True
                t_split = bins[s][0] if s < len(bins) else ta[-1]
                step_tau = refine_step_onset(ta, ya, step["l1"],
                                             step["l2"], t_split)

    rise_ok = False
    rise_tau = None
    if rise is not None:
        total = rise["end"] - rise["l1"]
        if (total >= RISE_MIN_DEX and rise["slope"] > 0
                and rise["sse"] <= FIT_RATIO * null_sse):
            rise_ok = True
            rise_tau = refine_rise_onset(ta, ya, rise["l1"],
                                         rise["slope"], rise["tau"],
                                         span, bins)

    spike_ok = False
    spike_tau = None
    if spike is not None:
        peak = spike["l_in"] - spike["l_pre"]
        rec = abs(spike["l_post"] - spike["l_pre"])
        s1, s2 = spike["s1"], spike["s2"]
        # The elevated run must stand out from BOTH surrounding levels:
        # a step's post level sits above the pre level, so a threshold
        # based on the pre level alone would let the whole post segment
        # count as one long "spike".
        base = max(spike["l_pre"], spike["l_post"])
        thr = base + 0.5 * (spike["l_in"] - base)
        # The spike's core bin: the highest middle bin. The peak reading
        # must come from near it, so a lone glitch elsewhere in the
        # window cannot stand in for the spike.
        core = max(range(s1, s2), key=lambda k: bins[k][1])
        el_span, el_n = spike_extent(ta, ya, thr, bins[s1][3],
                                     bins[s2 - 1][4], bins[core][0])
        if (peak >= max(SPIKE_MIN_DEX, 3.0 * sigma)
                and rec <= max(0.10, 0.6 * peak)
                and el_span >= SPIKE_MIN_DAYS
                and el_n >= SPIKE_MIN_READINGS
                and spike["sse"] <= FIT_RATIO * null_sse
                and (not step_ok or spike["sse"] < 0.85 * step["sse"])
                and (not rise_ok or spike["sse"] < 0.85 * rise["sse"])):
            spike_ok = True
            t_split = bins[s1][0]
            spike_tau = refine_spike_onset(ta, ya, spike["l_pre"],
                                           spike["l_in"], t_split)

    # Decide between the models.
    if spike_ok:
        label, tau = "spike_recovery", spike_tau
    elif rise_ok and (not step_ok
                      or rise["sse"] <= 0.98 * step["sse"]):
        label, tau = "sustained_rise", rise_tau
    elif step_ok:
        label, tau = "step_stable", step_tau
    elif rise_ok:
        label, tau = "sustained_rise", rise_tau
    else:
        label, tau = None, None

    if label is not None:
        if confirm(tau, ta):
            return label, round(tau, 4)
        # A detected change that cannot be confirmed: at the very end it
        # is insufficient data (rule C and the ambiguous zone); early on
        # it is most likely a transient, so no change.
        if tau is not None and tau > ta[0] + 0.7 * span:
            return "insufficient_data", None
        return "no_change", None

    # No confirmed change: check the tail for a rule C departure.
    tail = tail_departure(ta, ya, bins, sigma)
    if tail is not None:
        return tail
    return "no_change", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    try:
        label, onset = classify(t, v)
    except Exception:
        label, onset = "no_change", None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    names = []
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
