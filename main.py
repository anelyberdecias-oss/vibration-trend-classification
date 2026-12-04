"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file and
writes {"label": ..., "onset_time": ...} per .out file.  Pure stdlib.

Method, in order:
  1. Split off low inactive ("floor") readings at the largest multiplicative
     gap in the sorted values, when such a gap is wide; the rest are active.
  2. insufficient_data rules A (too few active) and B (active span < 14 d).
  3. Drop isolated glitches (a point far from the median of its nearest
     active neighbours, which themselves agree in scale).
  4. Look for a spike: a local, multi-reading elevation that recovers to the
     level seen just before it.  Runs that start right after a restart and
     decay away are transients, not spikes.
  5. Otherwise scan every split point with two prefix-sum models on log
     values -- a level step and a flat-then-log-linear rise -- and take the
     better fitting confirmed change as step_stable or sustained_rise.
  6. If nothing is confirmed, apply tail rule C (a clear upward departure
     confined to the last few readings and last few days), else no_change.
Every path returns a valid answer; a crash falls back to no_change.
"""

import json
import math
import os

LABELS_CHANGE = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def split_floor(times, values):
    """Return the smallest active value, or None when there is no floor.

    The split sits at the widest multiplicative gap in the sorted values,
    but two patterns must not be mistaken for a floor: an upper cluster
    that is one contiguous block in time with lower readings on both sides
    is a spike, not a floor; and a clean time-separated split whose two
    sides each meet the confirmed-change minimums is a genuine step.
    """
    s = sorted(values)
    n = len(s)
    best_ratio = 1.5
    best_k = None
    for k in range(2, n - 2):
        if s[k - 1] > 0.0:
            ratio = s[k] / s[k - 1]
            if ratio > best_ratio:
                best_ratio = ratio
                best_k = k
    if best_k is None:
        return None
    cut = s[best_k]
    upper_idx = [i for i, v in enumerate(values) if v >= cut]
    lower_idx = [i for i, v in enumerate(values) if v < cut]
    contiguous = upper_idx[-1] - upper_idx[0] == len(upper_idx) - 1
    if contiguous and lower_idx[0] < upper_idx[0] and lower_idx[-1] > upper_idx[-1]:
        return None  # a lone elevated block with baseline on both sides
    if lower_idx[-1] < upper_idx[0]:
        lo_span = times[lower_idx[-1]] - times[lower_idx[0]]
        hi_span = times[upper_idx[-1]] - times[upper_idx[0]]
        if len(lower_idx) >= 6 and len(upper_idx) >= 7 \
                and lo_span >= 10.0 and hi_span >= 14.0:
            return None  # both sides confirmable: a step, not a floor
    return cut


def remove_glitches(times, values):
    """Drop isolated points far from their nearest active neighbours."""
    n = len(values)
    if n < 5:
        return times, values
    keep_t, keep_v = [], []
    for i in range(n):
        neigh = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n:
                neigh.append(values[j])
        med = median(neigh)
        if med > 0.0 and (values[i] > 2.5 * med or values[i] < med / 2.5):
            continue
        keep_t.append(times[i])
        keep_v.append(values[i])
    if len(keep_v) < 4:
        return times, values
    return keep_t, keep_v


def rolling_median(values, half=2):
    n = len(values)
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(values[lo:hi]))
    return out


class Prefix:
    """Prefix sums over (t, y) so segment SSEs for mean / linear fits are O(1)."""

    def __init__(self, t, y):
        n = len(y)
        self.n = n
        self.st = [0.0] * (n + 1)
        self.sy = [0.0] * (n + 1)
        self.stt = [0.0] * (n + 1)
        self.sty = [0.0] * (n + 1)
        self.syy = [0.0] * (n + 1)
        for i in range(n):
            self.st[i + 1] = self.st[i] + t[i]
            self.sy[i + 1] = self.sy[i] + y[i]
            self.stt[i + 1] = self.stt[i] + t[i] * t[i]
            self.sty[i + 1] = self.sty[i] + t[i] * y[i]
            self.syy[i + 1] = self.syy[i] + y[i] * y[i]

    def mean_sse(self, a, b):
        m = b - a
        if m <= 0:
            return 0.0
        sy = self.sy[b] - self.sy[a]
        syy = self.syy[b] - self.syy[a]
        return max(0.0, syy - sy * sy / m)

    def hinge_sse(self, a, b, base, onset_t):
        """SSE for base + slope * (t - onset_t) on [a, b), slope >= 0 fitted.

        A rise must depart from the pre-change level at its onset; a plain
        line fit can slide the onset early by extrapolating under the
        baseline, which is exactly the failure this model rules out.
        """
        m = b - a
        if m < 3:
            return self.mean_sse(a, b)
        st = self.st[b] - self.st[a]
        sy = self.sy[b] - self.sy[a]
        stt = self.stt[b] - self.stt[a]
        sty = self.sty[b] - self.sty[a]
        syy = self.syy[b] - self.syy[a]
        # u = t - onset_t over the segment; fit y = base + slope * u.
        su = st - m * onset_t
        suu = stt - 2.0 * onset_t * st + m * onset_t * onset_t
        suy = sty - onset_t * sy
        resid = sy - base * m
        if suu <= 1e-12:
            return self.mean_sse(a, b)
        slope = (suy - base * su) / suu
        if slope < 0.0:
            slope = 0.0
        sse = syy - 2.0 * base * sy - 2.0 * slope * sty \
            + 2.0 * slope * onset_t * sy + m * base * base \
            + 2.0 * base * slope * su + slope * slope * suu
        return max(0.0, sse)


def confirmed(active_t, onset):
    """The brief's confirmed-change minimums, on full active timestamps."""
    pre = [x for x in active_t if x < onset]
    post = [x for x in active_t if x >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0 - 1e-9:
        return False
    if post[-1] - post[0] < 14.0 - 1e-9:
        return False
    return True


def onset_midpoint(active_t, first_post_t):
    """Midpoint between the last active reading before and the first at/after
    the detected change, matching how the reference onsets sit."""
    prev = None
    for x in active_t:
        if x < first_post_t:
            prev = x
        else:
            break
    if prev is None:
        return first_post_t
    return 0.5 * (prev + first_post_t)


def find_spike(raw_t, raw_v, act_t, ct, cv, floor_cut):
    """Detect a genuine spike on the cleaned active series.

    A run of >= 3 readings clearly above the level of the preceding active
    readings, spanning at least a day, followed by >= 3 readings back near
    that level.  A run that begins right after inactive readings or a long
    gap and decays from its first reading is a restart transient: skip it.
    Returns the first post-onset timestamp, or None.
    """
    n = len(cv)
    i = 6
    while i < n - 2:
        pre = cv[max(0, i - 20):i]
        if len(pre) < 6:
            i += 1
            continue
        base = median(pre)
        if cv[i] <= base * 1.35:
            i += 1
            continue
        j = i
        while j < n and cv[j] > base * 1.3:
            j += 1
        run = cv[i:j]
        if len(run) >= 3 and ct[j - 1] - ct[i] >= 1.0 \
                and median(run) > base * 1.45 and j < n - 2:
            after = cv[j:j + 20]
            if len(after) >= 3 and median(after) < base * 1.35:
                # Restart-transient test: preceded (in the raw series) by
                # floor readings or a long gap, and decaying from the start.
                onset_t = ct[i]
                idx = 0
                while idx < len(raw_t) and raw_t[idx] < onset_t:
                    idx += 1
                preceded = False
                if idx >= 2:
                    gap = raw_t[idx] - raw_t[idx - 1] if idx < len(raw_t) else 0.0
                    low_before = floor_cut is not None and raw_v[idx - 1] < floor_cut
                    preceded = low_before or gap > 10.0
                third = max(1, len(run) // 3)
                decays = median(run[:third]) > 1.25 * median(run[-third:])
                if not (preceded and decays):
                    return onset_t
        i = max(j, i + 1)
    return None


def refine_rise_onset(ct, cv, yw, approx_idx):
    """Refine a rise onset.  Cost scans only localise a rise roughly, so
    combine two views: the time a line fitted to the clearly departed
    readings crosses the pre-rise level envelope, and the first index
    whose following readings sit clearly above that envelope and stay
    there.  The crossing is used when it lands between the rough onset
    and the future-window detection.
    """
    pre_seg = cv[:approx_idx + 2]
    base = median(pre_seg)
    # The baseline may cycle through operating levels before a rise, so a
    # departure must clear the upper envelope of those levels, not just
    # their median; otherwise the last high level masquerades as the rise.
    env = sorted(pre_seg)[min(len(pre_seg) - 1, int(0.9 * len(pre_seg)))]
    start = max(5, approx_idx - 3)
    fut_idx = None
    for strong in (True, False):
        for i in range(start, len(cv) - 4):
            fut = cv[i:i + 10]
            if len(fut) < 5:
                break
            fm = median(fut)
            if strong:
                hit = cv[i] > base * 1.05 and fm > env * 1.2 and fm > base * 1.35
            else:
                hit = cv[i] > base * 1.05 and fm > base * 1.22
            if hit:
                fut_idx = i
                break
        if fut_idx is not None:
            break
    if fut_idx is None:
        return approx_idx
    # Line fit (least squares on logs) over clearly departed readings.
    target = math.log(env)
    base_log = math.log(base)
    dep = [i for i in range(max(0, approx_idx - 5), len(cv))
           if yw[i] > max(base_log + 0.18, target + 0.12)]
    dep = dep[:14]  # only the departure's own segment sets the local slope
    if len(dep) >= 8:
        sx = sum(ct[i] for i in dep)
        sy = sum(yw[i] for i in dep)
        sxx = sum(ct[i] * ct[i] for i in dep)
        sxy = sum(ct[i] * yw[i] for i in dep)
        k = len(dep)
        denom = k * sxx - sx * sx
        if denom > 1e-9:
            slope = (k * sxy - sx * sy) / denom
            if slope > 0.002:
                icept = (sy - slope * sx) / k
                cross_t = (target - icept) / slope
                cross_idx = None
                for i in range(len(ct)):
                    if ct[i] >= cross_t:
                        cross_idx = i
                        break
                if cross_idx is not None and start <= cross_idx <= fut_idx:
                    return cross_idx
    return fut_idx


def tail_rule_c(raw_active_t, ct, cv):
    """Rule C: a clear upward departure confined to the very end."""
    n = len(cv)
    for tail_n in (2, 3, 4, 5):
        m = n - tail_n
        if m < 10:
            continue
        pre = cv[:m]
        tail = cv[m:]
        base = median(pre)
        if min(tail) <= base * 1.25 or median(tail) <= base * 1.4:
            continue
        if max(pre) > median(tail) * 0.9:
            continue  # a return to an earlier high regime is not rule C
        third = max(1, tail_n // 2)
        if tail[0] == max(tail) and median(tail) < tail[0] * 0.7:
            continue  # decaying tail looks like a transient, not a departure
        first_tail_t = ct[m]
        prev_active = None
        for x in raw_active_t:
            if x < first_tail_t:
                prev_active = x
            else:
                break
        if prev_active is None:
            continue
        mid = 0.5 * (prev_active + first_tail_t)
        if raw_active_t[-1] - mid < 7.0 - 1e-9:
            return True
    return False


def solve(timestamps, values):
    n = len(values)
    floor_cut = split_floor(timestamps, values)
    act_t, act_v = [], []
    for t, v in zip(timestamps, values):
        if floor_cut is None or v >= floor_cut:
            act_t.append(t)
            act_v.append(v)
    # Rules A and B take precedence regardless of shape.
    if len(act_t) < 15:
        return {"label": "insufficient_data", "onset_time": None}
    if act_t[-1] - act_t[0] < 14.0 - 1e-9:
        return {"label": "insufficient_data", "onset_time": None}

    ct, cv = remove_glitches(act_t, act_v)
    m = len(cv)
    y = [math.log(v) for v in cv]
    smooth = rolling_median(y)
    yw = []
    for i in range(m):
        r = y[i] - smooth[i]
        r = max(-1.0, min(1.0, r))
        yw.append(smooth[i] + r)
    # Local noise scale from successive differences of the cleaned logs.
    diffs = [abs(y[i + 1] - y[i]) for i in range(m - 1)]
    sigma = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.05
    shift_min = max(0.16, 3.5 * sigma)

    # Spike first: a local elevation with recovery is not a step or a rise.
    spike_t = find_spike(timestamps, values, act_t, ct, cv, floor_cut)
    if spike_t is not None:
        onset = onset_midpoint(act_t, spike_t)
        if confirmed(act_t, onset):
            return {"label": "spike_recovery", "onset_time": round(onset, 4)}

    # Scan split points with step and rise models on winsorised logs.
    pre = Prefix(ct, yw)
    total_const = pre.mean_sse(0, m)
    best_step = None
    best_rise = None
    for j in range(5, m - 4):
        c_step = pre.mean_sse(0, j) + pre.mean_sse(j, m)
        if best_step is None or c_step < best_step[0]:
            best_step = (c_step, j)
        mu_pre = pre.sy[j] / j
        mid_t = 0.5 * (ct[j - 1] + ct[j])
        c_rise = pre.mean_sse(0, j) + pre.hinge_sse(j, m, mu_pre, mid_t)
        if best_rise is None or c_rise < best_rise[0]:
            best_rise = (c_rise, j)
    if best_step is None:
        return {"label": "no_change", "onset_time": None}

    def segment_stats(j):
        base = median(cv[:j])
        post = cv[j:]
        k = max(3, len(post) // 3)
        return base, median(post), median(post[:k]), median(post[-k:])

    # Prefer the rise model only when it clearly out-fits the step model.
    label = None
    onset_idx = None
    if best_rise[0] < best_step[0] * 0.92:
        j = best_rise[1]
        base, post_med, first_med, last_med = segment_stats(j)
        if last_med > first_med * 1.25 and last_med > base * (1.0 + shift_min):
            label, onset_idx = "sustained_rise", j
    if label is None:
        j = best_step[1]
        base, post_med, first_med, last_med = segment_stats(j)
        shift = abs(math.log(post_med / base)) if base > 0 else 0.0
        # A step-shaped best split whose post segment keeps climbing to the
        # end is really a rise; use the rise model's onset for it.
        if post_med > base and last_med > first_med * 1.35 \
                and last_med > base * 1.5 and shift >= shift_min:
            rj = best_rise[1]
            rbase, _, _, rlast = segment_stats(rj)
            if rlast > rbase * 1.5:
                label, onset_idx = "sustained_rise", rj
            else:
                label, onset_idx = "sustained_rise", j
        elif shift >= shift_min and post_med > base:
            label, onset_idx = "step_stable", j

    if label is not None:
        if label == "sustained_rise":
            onset_idx = refine_rise_onset(ct, cv, yw, onset_idx)
        onset = onset_midpoint(act_t, ct[onset_idx])
        if confirmed(act_t, onset):
            # Backup spike check: the post segment recovers to baseline.
            if label == "step_stable":
                base, post_med, first_med, last_med = segment_stats(onset_idx)
                mid_max = max(cv[onset_idx:])
                if last_med < base * 1.35 and mid_max > base * 1.5:
                    label = "spike_recovery"
            return {"label": label, "onset_time": round(onset, 4)}
        # An unconfirmed candidate may still be rule C territory below.

    if tail_rule_c(act_t, ct, cv):
        return {"label": "insufficient_data", "onset_time": None}
    return {"label": "no_change", "onset_time": None}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    except OSError:
        names = []
    for name in names:
        answer = {"label": "no_change", "onset_time": None}
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.loads(fh.readline())
            ts = [float(x) for x in data["timestamps"]]
            vs = [float(x) for x in data["values"]]
            if len(ts) == len(vs) and len(ts) >= 1:
                answer = solve(ts, vs)
        except Exception:
            answer = {"label": "no_change", "onset_time": None}
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
