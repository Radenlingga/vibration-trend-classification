"""Vibration trend classification and onset estimation.

Entry point: for every .in file in MAKEFUN_INPUT_DIR (default /input),
read one UTF-8 JSON line {"timestamps": [...], "values": [...]} and
write one UTF-8 JSON line {"label": <label>, "onset_time": <float|null>}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).
Python 3.13, standard library only.

Pipeline: drop low inactive (floor) readings, discount isolated glitches
for shape analysis (they still count as active timestamps for the
insufficient-data rules), find the first sustained departure of the
baseline from the level just before it, then classify what follows:
recovery to the old level is a spike, a flat new level is a step, and a
level that keeps climbing is a sustained rise.
"""
import bisect
import json
import math
import os
import sys


def _median(xs):
    s = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


class Series:
    """Active readings with glitch flags and sliding-window levels."""

    def __init__(self, times, values):
        self.t = times
        self.v = values
        self.n = len(times)
        self.glitch = self._mark_glitches()
        self.ct = [t for t, g in zip(times, self.glitch) if not g]
        self.cv = [v for v, g in zip(values, self.glitch) if not g]

    def _mark_glitches(self):
        n = self.n
        flags = [False] * n
        if n < 5:
            return flags
        for i in range(n):
            lo = max(0, i - 3)
            hi = min(n, i + 4)
            neigh = [self.v[j] for j in range(lo, hi) if j != i]
            if len(neigh) < 4:
                continue
            med = _median(neigh)
            if med <= 0:
                continue
            ratio = self.v[i] / med
            near = 0
            for j in (i - 1, i + 1):
                if 0 <= j < n and 0.67 < self.v[j] / med < 1.5:
                    near += 1
            if (ratio > 2.4 or ratio < 1 / 2.4) and near == 2:
                flags[i] = True
        return flags

    def window_levels(self, half_days=5.0, min_pts=3):
        t, v = self.ct, self.cv
        n = len(t)
        levels = []
        left = 0
        right = 0
        window = []
        for i in range(n):
            while right < n and t[right] <= t[i] + half_days:
                bisect.insort(window, v[right])
                right += 1
            while left < n and t[left] < t[i] - half_days:
                del window[bisect.bisect_left(window, v[left])]
                left += 1
            levels.append(_median(window) if len(window) >= min_pts else v[i])
        return levels


def _win_median(t, v, t0, t1):
    xs = [x for tt, x in zip(t, v) if t0 <= tt <= t1]
    return _median(xs) if xs else None


def _theil_sen(t, v, log_space=True, max_pairs=3000):
    n = len(t)
    if n < 3:
        return 0.0
    pts = [(t[i], math.log(v[i]) if log_space else v[i])
           for i in range(n) if v[i] > 0]
    n = len(pts)
    if n < 3:
        return 0.0
    step = max(1, n // 60)
    sample = pts[::step]
    slopes = []
    m = len(sample)
    for a in range(m):
        for b in range(a + 1, m):
            dt = sample[b][0] - sample[a][0]
            if dt > 1e-9:
                slopes.append((sample[b][1] - sample[a][1]) / dt)
            if len(slopes) >= max_pairs:
                break
        if len(slopes) >= max_pairs:
            break
    return _median(slopes) if slopes else 0.0


def _line_intersection(t, v, target, log_space):
    """Fit a robust line through (t, v) or (t, log v) and return the time
    it crosses target (a level, or log of it); None when it never does."""
    if len(t) < 4:
        return None
    slope = _theil_sen(t, v, log_space=log_space)
    if abs(slope) < 1e-9:
        return None
    mt = _median(t)
    mv = _median([math.log(x) if log_space else x for x in v])
    goal = math.log(target) if log_space else target
    t_star = mt + (goal - mv) / slope
    if t[0] - 30.0 <= t_star <= t[-1] + 5.0:
        return t_star
    return None


def _sustained_crossing(ct, levels, start, hi, lo, horizon=15.0):
    """First index >= start whose level clears hi and whose level does
    not fall back under lo within the following horizon days."""
    n = len(ct)
    next_bad = [n] * (n + 1)
    for k in range(n - 1, -1, -1):
        next_bad[k] = k if levels[k] < lo else next_bad[k + 1]
    k = start
    while k < n:
        if levels[k] > hi:
            bad = next_bad[k]
            if bad >= n or ct[bad] > ct[k] + horizon:
                return k
        k += 1
    return None


def _median_sorted(s):
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def _window_levels(t, v, half_days=5.0, min_pts=3):
    n = len(t)
    levels = []
    left = 0
    right = 0
    window = []
    for i in range(n):
        while right < n and t[right] <= t[i] + half_days:
            bisect.insort(window, v[right])
            right += 1
        while left < n and t[left] < t[i] - half_days:
            del window[bisect.bisect_left(window, v[left])]
            left += 1
        levels.append(_median_sorted(window) if len(window) >= min_pts else v[i])
    return levels



def _floor_theta(pairs):
    """Threshold separating inactive floor readings from active ones.

    Primary signal: a hard gap in the sorted values (next value at
    least 2.2x the previous) whose classes are well separated in log
    space. Among such gaps the most separated one wins, which prefers
    a floor boundary over a step boundary when both exist; but if the
    winning lower class is one long opening segment and the separation
    is moderate, it is the baseline before a step, not a floor.
    Fallback: an Otsu split on log values with the same prefix test,
    a dominance test, and finally a fraction of the overall median."""
    vals = sorted(v for _, v in pairs)
    n = len(vals)
    if n < 8:
        return 0.30 * _median(vals)
    logs = [math.log(v) for v in vals]
    prefix = [0.0]
    for x in logs:
        prefix.append(prefix[-1] + x)

    def sep_at(k):
        m_lo = prefix[k] / k
        m_hi = (prefix[n] - prefix[k]) / (n - k)
        return m_hi - m_lo

    def lower_is_baseline(split):
        lower = [(t, v) for t, v in pairs if v <= split]
        if len(lower) < 15 or len(lower) >= n:
            return False
        span = lower[-1][0] - lower[0][0]
        gaps_ok = all(lower[i + 1][0] - lower[i][0] <= 21.0
                      for i in range(len(lower) - 1))
        is_prefix = lower[-1][0] == pairs[len(lower) - 1][0]
        return is_prefix and span >= 14.0 and gaps_ok

    gaps = [k for k in range(2, n - 2)
            if vals[k] >= 2.2 * vals[k - 1] and sep_at(k) > math.log(2.5)]
    if gaps:
        k = max(gaps, key=sep_at)
        split = math.sqrt(vals[k - 1] * vals[k])
        if sep_at(k) <= math.log(6.0) and lower_is_baseline(split):
            lower_vals = [v for _, v in pairs if v <= split]
            return 0.30 * _median(lower_vals)
        return split

    best = None
    for k in range(3, n - 3):
        if vals[k] <= vals[k - 1]:
            continue
        s = sep_at(k)
        if s < math.log(2.5):
            continue
        score = k * (n - k) * s * s
        if best is None or score > best[0]:
            best = (score, k)
    if best is None:
        return 0.30 * _median(vals)
    k = best[1]
    split = math.sqrt(vals[k - 1] * vals[k])
    lower = [(t, v) for t, v in pairs if v <= split]
    if lower_is_baseline(split):
        return 0.30 * _median([v for _, v in lower])
    if len(lower) > 0.55 * n:
        return split
    return 0.30 * _median(vals)


def classify(timestamps, values):
    pairs = sorted(zip(timestamps, values))
    if not pairs:
        return {"label": "insufficient_data", "onset_time": None}
    v_all = [p[1] for p in pairs]

    # --- floor (inactive) removal -------------------------------------
    theta = _floor_theta(pairs)
    act = [(t, v) for t, v in pairs if v >= theta]
    if act:
        head_end = act[0][0] + (act[-1][0] - act[0][0]) / 3.0
        base0 = _median([v for t, v in act if t <= head_end])
        if base0 > 0:
            act = [(t, v) for t, v in pairs if v >= theta or v >= 0.45 * base0]
    if not act:
        return {"label": "insufficient_data", "onset_time": None}

    s = Series([p[0] for p in act], [p[1] for p in act])

    # --- rules A and B (glitches count as active readings) ------------
    if s.n < 15:
        return {"label": "insufficient_data", "onset_time": None}
    if s.t[-1] - s.t[0] < 14.0:
        return {"label": "insufficient_data", "onset_time": None}

    ct, cv = s.ct, s.cv
    n = len(ct)
    if n < 8:
        return {"label": "no_change", "onset_time": None}

    # working series for shape analysis, decimated when huge so the
    # sliding-window passes stay fast; counts and spans below always
    # use the full clean series
    if n > 4000:
        step = -(-n // 4000)
        widx = list(range(0, n, step))
        if widx[-1] != n - 1:
            widx.append(n - 1)
        wt = [ct[k] for k in widx]
        wv = [cv[k] for k in widx]
    else:
        wt, wv = ct, cv
    wn = len(wt)
    levels = _window_levels(wt, wv)

    # --- departure scan against the local pre level --------------------
    dep = None
    pre_win = []
    post_win = []
    post28_win = []
    pre_left = 0
    post_right = 0
    post28_right = 0
    for i in range(wn):
        while post_right < wn and wt[post_right] <= wt[i] + 14.0:
            if post_right >= i:
                bisect.insort(post_win, wv[post_right])
            post_right += 1
        while post28_right < wn and wt[post28_right] <= wt[i] + 28.0:
            if post28_right >= i:
                bisect.insort(post28_win, wv[post28_right])
            post28_right += 1
        if i > 0:
            bisect.insort(pre_win, wv[i - 1])
            del post_win[bisect.bisect_left(post_win, wv[i - 1])]
            del post28_win[bisect.bisect_left(post28_win, wv[i - 1])]
        while pre_left < i and wt[pre_left] < wt[i] - 21.0:
            del pre_win[bisect.bisect_left(pre_win, wv[pre_left])]
            pre_left += 1
        if len(pre_win) < 6:
            continue
        if wt[i - 1] - wt[i - len(pre_win)] < 12.0:
            continue  # baseline not yet established: early-series wobble
        pl = _median_sorted(pre_win)
        if pl <= 0:
            continue
        if len(post_win) < 4:
            continue
        ratio = _median_sorted(post_win) / pl
        ratio28 = _median_sorted(post28_win) / pl
        if ratio > 1.22 or ratio28 > 1.32:
            dep = i
            break
    if dep is None:
        return {"label": "no_change", "onset_time": None}

    # locate the transition: the first sustained crossing of the local
    # level above the band, never falling back to the old level after it
    lo_k = bisect.bisect_left(wt, wt[dep] - 21.0)
    pl_dep = _median(wv[lo_k:dep]) if dep > lo_k else wv[dep]
    first_up = _sustained_crossing(wt, levels, dep, pl_dep * 1.13, pl_dep * 0.98)
    if first_up is None:
        first_up = dep
    if first_up == 0:
        return {"label": "no_change", "onset_time": None}
    up_time = wt[first_up]
    onset_mid = 0.5 * (wt[first_up - 1] + up_time)

    # reference level: the readings just before the transition (full data)
    full_first = bisect.bisect_left(ct, up_time)
    lo_k = bisect.bisect_left(ct, up_time - 21.0)
    pre_level = (_median(cv[lo_k:full_first]) if full_first > lo_k
                 else pl_dep) or pl_dep

    pre_count = full_first
    post_count = n - full_first
    pre_span = ct[full_first - 1] - ct[0] if full_first >= 2 else 0.0
    post_span = ct[-1] - ct[full_first] if post_count >= 2 else 0.0

    # --- rule C: unconfirmed upward tail --------------------------------
    if post_count <= 5 and ct[-1] - onset_mid < 7.0:
        return {"label": "insufficient_data", "onset_time": None}

    # --- confirmation requirements --------------------------------------
    confirmed = (pre_count >= 6 and pre_span >= 10.0
                 and post_count >= 7 and post_span >= 14.0)
    if not confirmed:
        return {"label": "no_change", "onset_time": None}

    # --- restart transient right after a long gap decays away -----------
    if full_first > 0 and ct[full_first] - ct[full_first - 1] >= 7.0:
        tail_from = bisect.bisect_left(ct, ct[full_first] + 10.0)
        tail = _median(cv[tail_from:]) if tail_from < n else None
        head_post = _median(cv[full_first:full_first + max(3, post_count // 4)])
        if tail is not None and tail < pre_level * 1.10 and head_post > pre_level * 1.17:
            return {"label": "no_change", "onset_time": None}

    # --- shape of what follows ------------------------------------------
    span = ct[-1] - up_time
    tail_from = bisect.bisect_left(ct, up_time + 0.75 * span)
    tail_v = cv[tail_from:]
    end_level = (_median(tail_v) if len(tail_v) >= 3
                 else _median(cv[max(full_first, n - max(3, post_count // 4)):]))
    peak_level = max(levels[first_up:])
    end_ratio = end_level / pre_level
    peak_ratio = peak_level / pre_level

    give_back = ((peak_ratio - end_ratio) / (peak_ratio - 1.0)
                 if peak_ratio > 1.0 else 0.0)
    if (peak_ratio > 1.25 and give_back > 0.55
            and end_ratio < 1.15 + 0.45 * (peak_ratio - 1.0)):
        onset = _jump_midpoint(ct, cv, full_first, pre_level, peak_level)
        return {"label": "spike_recovery", "onset_time": onset}
    if end_ratio < 1.18:
        return {"label": "no_change", "onset_time": None}

    # persistent elevation: step or still rising?
    late = [(tt, vv) for tt, vv in zip(wt[first_up:], wv[first_up:])
            if tt > onset_mid + 12.0]
    is_rise = False
    if len(late) >= 6:
        lt = [p[0] for p in late]
        lv_ = [p[1] for p in late]
        third = max(2, len(lv_) // 3)
        growth = _median(lv_[-third:]) / max(_median(lv_[:third]), 1e-12)
        slope = _theil_sen(lt, lv_, log_space=True)
        if growth > 1.13 or (slope > 0.002 and growth > 1.06):
            is_rise = True
    if is_rise:
        onset = _rise_onset(wt, levels, pre_level, first_up)
        return {"label": "sustained_rise", "onset_time": onset}
    onset = _jump_midpoint(ct, cv, full_first, pre_level, end_level)
    return {"label": "step_stable", "onset_time": onset}



def _jump_midpoint(ct, cv, first_up, base, top):
    """Onset of a fast transition: midpoint between the last reading at
    or below base + 25% of the jump and the first sustained reading at
    or above base + 50% of the jump, searched near the level crossing."""
    jump = top - base
    if jump <= 0:
        return ct[first_up]
    lo_thr = base + 0.25 * jump
    hi_thr = base + 0.50 * jump
    t0 = ct[first_up] - 10.0
    t1 = ct[first_up] + 10.0
    first_hi = None
    for k in range(len(ct)):
        if t0 <= ct[k] <= t1 and cv[k] >= hi_thr:
            nxt = [cv[m] for m in range(k + 1, min(len(ct), k + 4))]
            if not nxt or _median(nxt) >= lo_thr:
                first_hi = k
                break
    if first_hi is None:
        return ct[first_up]
    last_lo = None
    for k in range(first_hi - 1, -1, -1):
        if ct[k] < t0:
            break
        if cv[k] <= lo_thr:
            last_lo = k
            break
    if last_lo is None:
        return ct[first_hi]
    return 0.5 * (ct[last_lo] + ct[first_hi])


def _rise_onset(ct, levels, pre_level, first_up):
    """Estimate when a gradual rise leaves the baseline. The shape of
    the early rise picks the estimator: accelerating rises are located
    by the smoothed level's crossing of pre*1.30; decelerating rises by
    a linear fit through the early band; near-exponential rises by the
    earliest of the log/linear fits and the crossing."""
    def crossing(mult):
        target = pre_level * mult
        for tt, lv in zip(ct, levels):
            if lv > target:
                return tt
        return None

    c130 = crossing(1.30)
    band_t = []
    band_v = []
    wide_t = []
    wide_v = []
    low_t = []
    low_v = []
    for tt, lv in zip(ct, levels):
        if pre_level * 1.12 < lv < pre_level * 1.65:
            band_t.append(tt)
            band_v.append(lv)
        if pre_level * 1.12 < lv < pre_level * 2.2:
            wide_t.append(tt)
            wide_v.append(lv)
        if pre_level * 1.12 < lv < pre_level * 1.45:
            low_t.append(tt)
            low_v.append(lv)
    lin = _line_intersection(band_t, band_v, pre_level, False)
    logi = _line_intersection(wide_t, wide_v, pre_level, True)
    logi_narrow = _line_intersection(band_t, band_v, pre_level, True)
    lin_low = _line_intersection(low_t, low_v, pre_level, False)
    curv = 1.0
    if len(band_t) >= 6:
        mid = len(band_t) // 2
        dt1 = max(band_t[mid] - band_t[0], 1e-9)
        dt2 = max(band_t[-1] - band_t[mid], 1e-9)
        s1 = (math.log(band_v[mid]) - math.log(band_v[0])) / dt1
        s2 = (math.log(band_v[-1]) - math.log(band_v[mid])) / dt2
        if s1 > 1e-9:
            curv = s2 / s1
    if curv > 1.35:
        est = c130 if c130 is not None else (logi or lin)
    elif curv < 0.7:
        cands = [x for x in (lin_low, lin, crossing(1.22)) if x is not None]
        est = min(cands) if cands else None
    else:
        cands = [x for x in (logi, c130) if x is not None]
        est = min(cands) if cands else None
    if est is None:
        return ct[first_up]
    if band_t:
        est = max(est, band_t[0] - 7.0)
    est = max(est, ct[0])
    est = min(est, ct[first_up] + 10.0)
    return est


def solve(payload):
    answer = classify(payload["timestamps"], payload["values"])
    onset = answer["onset_time"]
    stamps = payload["timestamps"]
    if onset is not None and stamps:
        # the contract keeps a change's onset inside the input's own
        # time range; an estimator may land a hair outside it
        answer = dict(answer)
        answer["onset_time"] = min(max(onset, min(stamps)), max(stamps))
    return answer


def _first_json_line(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                return json.loads(line)
    raise ValueError(f"no JSON line in {path}")


def _run_dir(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
    for name in names:
        payload = _first_json_line(os.path.join(input_dir, name))
        answer = solve(payload)
        out_name = name[:-3] + ".out"
        with open(os.path.join(output_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")
    return len(names)


if __name__ == "__main__":
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(in_dir):
        _run_dir(in_dir, out_dir)
    else:
        data = json.loads(sys.stdin.read().strip().splitlines()[0])
        print(json.dumps(solve(data)))
