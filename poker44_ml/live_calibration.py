"""Unsupervised live-distribution calibration from real axon traffic.

The model's score-remap is fit on the static benchmark. On the live eval the raw
score distribution drifts, which moves the operating point relative to the
validator's 0.5 decision threshold (the recall/FPR term in the reward rounds at
0.5). With NO labels, we realign the operating point to the live distribution
using only a prevalence prior: shift scores so the live above-0.5 rate tracks the
expected bot prevalence on the balanced eval.

Properties:
* rank-preserving (a single additive bias) -> AP / ranking quality unchanged;
* improves the recall@0.5 term when benchmark-calibrated scores drift on live;
* gated on a minimum sample count, EMA-smoothed, and clamped so a wrong prior or
  noisy early traffic can't swing the output wildly;
* fully honest: uses only this node's own input score distribution + a prior, no
  validator labels.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional


def _quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.5
    q = min(1.0, max(0.0, q))
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


class LiveCalibrator:
    def __init__(
        self,
        state_path: Path,
        *,
        target_prevalence: float = 0.5,
        min_samples: int = 200,
        max_abs_bias: float = 0.30,
        ema_alpha: float = 0.20,
        recompute_every_s: float = 120.0,
        partial: float = 0.5,
    ) -> None:
        self.state_path = Path(state_path)
        self.target_prevalence = float(target_prevalence)
        self.min_samples = int(min_samples)
        self.max_abs_bias = float(max_abs_bias)
        self.ema_alpha = float(ema_alpha)
        self.recompute_every_s = float(recompute_every_s)
        self.partial = float(partial)  # nudge factor toward the target (0..1)
        self.bias = 0.0
        self.active = False
        self._last_recompute = 0.0
        self._load()

    def _load(self) -> None:
        if self.state_path.exists():
            try:
                d = json.loads(self.state_path.read_text())
                self.bias = float(d.get("bias", 0.0))
                self.active = bool(d.get("active", False))
            except Exception:  # noqa: BLE001
                pass

    def _save(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps({
                "bias": round(self.bias, 6),
                "active": self.active,
                "target_prevalence": self.target_prevalence,
                "updated": round(time.time(), 1),
            }))
        except Exception:  # noqa: BLE001
            pass

    def maybe_update(self, scores_snapshot: List[float], *, now: Optional[float] = None) -> bool:
        """Recompute the bias from accumulated live scores if it's time. Returns True if updated."""
        now = time.time() if now is None else now
        if now - self._last_recompute < self.recompute_every_s:
            return False
        self._last_recompute = now
        if len(scores_snapshot) < self.min_samples:
            return False
        sv = sorted(float(s) for s in scores_snapshot)
        # bias that would place the (1 - prevalence) quantile exactly at 0.5
        target_anchor = _quantile(sv, 1.0 - self.target_prevalence)
        raw_bias = 0.5 - target_anchor
        # apply only a fraction (conservative), clamp, then EMA-smooth
        raw_bias = max(-self.max_abs_bias, min(self.max_abs_bias, raw_bias * self.partial))
        self.bias = (1 - self.ema_alpha) * self.bias + self.ema_alpha * raw_bias
        self.active = True
        self._save()
        return True

    def apply(self, score: float) -> float:
        if not self.active:
            return float(max(0.0, min(1.0, score)))
        return float(max(0.0, min(1.0, score + self.bias)))

    def info(self) -> dict:
        return {"active": self.active, "bias": round(self.bias, 4),
                "target_prevalence": self.target_prevalence}
