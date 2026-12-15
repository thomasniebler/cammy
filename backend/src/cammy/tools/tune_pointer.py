"""Replay a recorded fingertip stream through the pointer tracker and tune it.

Record with ``CAMMY_POINTER_LOG=run.csv`` (see docs/CONFIGURATION.md), then::

    uv run python -m cammy.tools.tune_pointer run.csv [--trials 400] [--write-config]

There is no ground truth for a real recording, so the reference is a
*non-causal* smoothing of the same samples (median filter, then a Gaussian: it
sees the future, so it has neither jitter nor lag). A causal tracker is scored
against it:

- **rest**: RMS error (px) where the reference is nearly still: jitter
- **motion**: RMS error (px) where it moves, against the reference ``latency``
  seconds *later* (what the lookahead is for): lag
- **rejected**: share of samples the outlier gate threw away (information)

The cost is ``rest + motion_weight * motion`` (default weight 1). The tool
prints the defaults, the best parameters found, and the keys for
``action.tracker`` in config.json (``--write-config`` writes them).

CODEMAP:
- load_samples(): CSV -> samples (t, x, y or None)
- clean_runs(): one hand, split at dropouts
- reference(): non-causal smoothing of a run
- evaluate(): replay + score for one parameter set
- tune(): random search around the defaults
"""

import argparse
import json
import math
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..common.trajectory import FingerTracker

Sample = Tuple[float, Optional[float], Optional[float]]

# Tracker parameters that can be tuned, with their search ranges (log scale)
SEARCH_SPACE: Dict[str, Tuple[float, float]] = {
    "meas_noise": (0.001, 0.012),
    "accel_rest": (0.1, 4.0),
    "accel_move": (8.0, 120.0),
    "still_speed": (0.15, 0.9),
    "move_speed": (0.8, 3.0),
    "gate_dist": (0.03, 0.12),
}
DEFAULT_LOOKAHEAD_S = 0.02
GAP_S = 0.25  # a longer silence ends a run
PX = 1000.0  # errors are reported in pixels of a 1000 px screen


def load_samples(path: str) -> List[Sample]:
    """Read ``t,x,y`` rows (empty x/y = finger not seen)."""
    samples: List[Sample] = []
    for line in Path(path).read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) != 3 or not parts[0]:
            continue
        try:
            t = float(parts[0])
            x = float(parts[1]) if parts[1] else None
            y = float(parts[2]) if parts[2] else None
        except ValueError:
            continue  # header or junk
        samples.append((t, x, y))
    return samples


def clean_runs(samples: Sequence[Sample], min_len: int = 8) -> List[List[Tuple[float, float, float]]]:
    """Split into continuous single-hand runs.

    Older recordings can hold two samples with the same timestamp (two hands
    pointing at once); the one closest to the previous sample is kept.
    """
    runs: List[List[Tuple[float, float, float]]] = []
    cur: List[Tuple[float, float, float]] = []
    pending: List[Tuple[float, float, float]] = []

    def flush_pending() -> None:
        nonlocal pending
        if not pending:
            return
        if cur:
            px, py = cur[-1][1], cur[-1][2]
            pick = min(pending, key=lambda s: math.hypot(s[1] - px, s[2] - py))
        else:
            pick = pending[0]
        cur.append(pick)
        pending = []

    def end_run() -> None:
        nonlocal cur
        flush_pending()
        if len(cur) >= min_len:
            runs.append(cur)
        cur = []

    for t, x, y in samples:
        if x is None or y is None:
            end_run()
            continue
        last_t = pending[-1][0] if pending else (cur[-1][0] if cur else None)
        if last_t is not None and t - last_t > GAP_S:
            end_run()
        if pending and abs(t - pending[-1][0]) < 1e-3:
            pending.append((t, x, y))
        else:
            flush_pending()
            pending = [(t, x, y)]
    end_run()
    return runs


def _median(vals: Sequence[float]) -> float:
    return statistics.median(vals)


def reference(run: Sequence[Tuple[float, float, float]], sigma: float = 2.0):
    """Non-causal smoothing of a run: median of 5, then a Gaussian over +-3 sigma."""
    n = len(run)
    xs, ys = [r[1] for r in run], [r[2] for r in run]
    mx = [_median(xs[max(0, i - 2): i + 3]) for i in range(n)]
    my = [_median(ys[max(0, i - 2): i + 3]) for i in range(n)]
    radius = int(3 * sigma)
    weights = [math.exp(-0.5 * (k / sigma) ** 2) for k in range(-radius, radius + 1)]
    out = []
    for i in range(n):
        sw = sx = sy = 0.0
        for k, w in zip(range(-radius, radius + 1), weights):
            j = i + k
            if 0 <= j < n:
                sw += w
                sx += w * mx[j]
                sy += w * my[j]
        out.append((run[i][0], sx / sw, sy / sw))
    return out


def _interp(ref, t: float) -> Tuple[float, float]:
    """The reference position at time t (clamped to the run)."""
    if t <= ref[0][0]:
        return ref[0][1], ref[0][2]
    if t >= ref[-1][0]:
        return ref[-1][1], ref[-1][2]
    lo, hi = 0, len(ref) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ref[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    a, b = ref[lo], ref[hi]
    f = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0.0
    return a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])


@dataclass
class Score:
    rest: float
    motion: float
    rejected: float
    frames: int
    rest_frames: int
    motion_frames: int

    def cost(self, motion_weight: float = 1.0) -> float:
        return self.rest + motion_weight * self.motion


def evaluate(
    runs: Sequence[Sequence[Tuple[float, float, float]]],
    params: Dict[str, float],
    lookahead_s: float = DEFAULT_LOOKAHEAD_S,
    latency_s: float = 0.04,
    still_ref_speed: float = 0.3,
) -> Score:
    rest_sq: List[float] = []
    motion_sq: List[float] = []
    rejected = frames = 0
    for run in runs:
        ref = reference(run)
        tracker = FingerTracker(**params)
        for i, (t, x, y) in enumerate(run):
            before = tracker.position
            tracker.update(x, y, t)
            frames += 1
            if i > 0 and before is not None:
                # a rejected sample leaves the position at the prediction
                got = tracker.position
                if got is not None and math.hypot(got[0] - x, got[1] - y) > 0.5 * params.get("gate_dist", 0.05):
                    rejected += 1
            out = tracker.predicted(lookahead_s)
            if out is None or i < 3:
                continue
            speed = 0.0
            if 0 < i < len(ref):
                dt = ref[i][0] - ref[i - 1][0]
                if dt > 0:
                    speed = math.hypot(ref[i][1] - ref[i - 1][1], ref[i][2] - ref[i - 1][2]) / dt
            if speed < still_ref_speed:
                target = (ref[i][1], ref[i][2])
                rest_sq.append(((out[0] - target[0]) ** 2 + (out[1] - target[1]) ** 2) * PX * PX)
            else:
                target = _interp(ref, t + latency_s)
                motion_sq.append(((out[0] - target[0]) ** 2 + (out[1] - target[1]) ** 2) * PX * PX)
    rms = lambda v: math.sqrt(sum(v) / len(v)) if v else 0.0
    return Score(rms(rest_sq), rms(motion_sq), rejected / max(frames, 1), frames, len(rest_sq), len(motion_sq))


def defaults() -> Dict[str, float]:
    """The parameters FingerTracker uses when nothing is configured."""
    import inspect

    sig = inspect.signature(FingerTracker.__init__)
    return {k: sig.parameters[k].default for k in SEARCH_SPACE}


def tune(runs, trials: int = 400, motion_weight: float = 1.0, seed: int = 7):
    """Random search (log-uniform) around and beyond the defaults; returns (params, score)."""
    rnd = random.Random(seed)
    best_params = defaults()
    best = evaluate(runs, best_params)
    for _ in range(trials):
        cand = {
            k: math.exp(rnd.uniform(math.log(lo), math.log(hi))) for k, (lo, hi) in SEARCH_SPACE.items()
        }
        if cand["move_speed"] <= cand["still_speed"] + 0.2:
            continue
        score = evaluate(runs, cand)
        if score.cost(motion_weight) < best.cost(motion_weight):
            best_params, best = cand, score
    return best_params, best


def _fmt(score: Score) -> str:
    return (
        f"rest {score.rest:5.2f} px ({score.rest_frames} frames)   "
        f"motion {score.motion:6.2f} px ({score.motion_frames} frames)   "
        f"rejected {100 * score.rejected:4.1f} %"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv", help="pointer recording (CAMMY_POINTER_LOG)")
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--motion-weight", type=float, default=1.0,
                    help="weight of lag against jitter in the cost (default 1)")
    ap.add_argument("--write-config", action="store_true",
                    help="write the result to action.tracker in the cammy config file")
    args = ap.parse_args(argv)

    samples = load_samples(args.csv)
    runs = clean_runs(samples)
    frames = sum(len(r) for r in runs)
    if frames < 100:
        print(f"Only {frames} usable frames in {len(runs)} runs: record a longer session "
              "(a minute or two of steady pointing).", file=sys.stderr)
        return 1
    print(f"{len(samples)} rows -> {len(runs)} runs, {frames} frames "
          f"(median {statistics.median(len(r) for r in runs):.0f} frames per run)")

    base = evaluate(runs, defaults())
    print("\ndefaults  ", _fmt(base))
    params, score = tune(runs, args.trials, args.motion_weight)
    print("best found", _fmt(score))
    base_cost = base.cost(args.motion_weight)
    if base_cost > 0:
        gain = 100 * (1 - score.cost(args.motion_weight) / base_cost)
        print(f"cost {gain:+.1f} % vs defaults\n")
    else:  # a recording without any jitter: nothing to improve on
        print("cost: defaults are already perfect on this recording (0 error)\n")
    rounded = {k: round(v, 4) for k, v in params.items()}
    print('"tracker":', json.dumps(rounded, indent=2))

    if args.write_config:
        from ..common.config import get_config_manager

        manager = get_config_manager()
        config = manager.load()
        config.action.tracker = rounded
        manager.save(config)
        print("\nWritten to action.tracker; restart the backend.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
