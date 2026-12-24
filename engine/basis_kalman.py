"""Strictly causal 1D Kalman Filter tracking the Indian physical bullion basis (IBJA - landed parity)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASIS_STATE_PATH = PROJECT_ROOT / "data" / "basis_state.json"

DEFAULT_PROCESS_VAR_Q: float = 120.0 ** 2
DEFAULT_OBS_VAR_R: float = 250.0 ** 2
MAX_INNOVATION_CLIP_INR: float = 1500.0


@dataclass
class BasisKalmanFilter:
    """1D Kalman Filter on Indian 24K/10g excl.-GST basis (IBJA - landed parity)."""

    b_hat: float = 0.0
    p_var: float = 250.0 ** 2
    n_obs: int = 0
    q_var: float = DEFAULT_PROCESS_VAR_Q
    r_var: float = DEFAULT_OBS_VAR_R
    innovation_clip: float = MAX_INNOVATION_CLIP_INR
    last_updated_date: str | None = None

    @property
    def effective_basis_inr(self) -> float:
        """Warm-up shrinkage: b_hat * (n_obs / (n_obs + 5.0)), exactly 0.0 at cold start."""
        if self.n_obs <= 0 or not math.isfinite(self.b_hat):
            return 0.0
        return float(self.b_hat * (self.n_obs / (self.n_obs + 5.0)))

    def update(self, observed_basis_inr: float, obs_date: str | None = None) -> dict[str, float]:
        """Run one predict-and-update Kalman step with innovation clamped to [-1500, +1500] INR."""
        if not math.isfinite(observed_basis_inr):
            return {
                "b_hat": self.b_hat,
                "effective_basis": self.effective_basis_inr,
                "p_var": self.p_var,
                "n_obs": float(self.n_obs),
            }

        # Avoid double-counting the same trading date if re-run
        if obs_date and self.last_updated_date == obs_date:
            return {
                "b_hat": self.b_hat,
                "effective_basis": self.effective_basis_inr,
                "p_var": self.p_var,
                "n_obs": float(self.n_obs),
            }

        p_pred = self.p_var + self.q_var
        raw_innov = float(observed_basis_inr) - self.b_hat
        innov = max(-self.innovation_clip, min(self.innovation_clip, raw_innov))

        gain = p_pred / (p_pred + self.r_var)
        self.b_hat = float(self.b_hat + gain * innov)
        self.p_var = float((1.0 - gain) * p_pred)
        self.n_obs += 1
        if obs_date:
            self.last_updated_date = obs_date

        return {
            "b_hat": self.b_hat,
            "effective_basis": self.effective_basis_inr,
            "p_var": self.p_var,
            "n_obs": float(self.n_obs),
            "kalman_gain": gain,
            "clamped_innovation": innov,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "b_hat": round(float(self.b_hat), 4),
            "effective_basis_inr": round(float(self.effective_basis_inr), 2),
            "p_var": round(float(self.p_var), 4),
            "n_obs": int(self.n_obs),
            "q_var": float(self.q_var),
            "r_var": float(self.r_var),
            "last_updated_date": self.last_updated_date,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BasisKalmanFilter:
        return cls(
            b_hat=float(data.get("b_hat", 0.0)),
            p_var=float(data.get("p_var", DEFAULT_OBS_VAR_R)),
            n_obs=int(data.get("n_obs", 0)),
            q_var=float(data.get("q_var", DEFAULT_PROCESS_VAR_Q)),
            r_var=float(data.get("r_var", DEFAULT_OBS_VAR_R)),
            last_updated_date=data.get("last_updated_date"),
        )


def load_or_bootstrap_basis_filter(
    ledger_entries: list[dict[str, Any]] | None = None,
    state_path: Path = DEFAULT_BASIS_STATE_PATH,
) -> BasisKalmanFilter:
    """Load persisted basis_state.json or bootstrap causally from resolved ledger entries."""
    if state_path.exists():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            return BasisKalmanFilter.from_dict(data)
        except Exception:
            pass

    kf = BasisKalmanFilter()
    if ledger_entries:
        for entry in ledger_entries:
            if not entry.get("resolved"):
                continue
            ibja_val = entry.get("ibja_24k_10g")
            actual_parity = entry.get("actual_24k_10g")
            if ibja_val is not None and actual_parity is not None:
                kf.update(float(ibja_val) - float(actual_parity), obs_date=str(entry.get("target_date") or ""))
    return kf


def save_basis_state(kf: BasisKalmanFilter, state_path: Path = DEFAULT_BASIS_STATE_PATH) -> None:
    """Persist Kalman basis filter state to JSON."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(kf.to_dict(), indent=2), encoding="utf-8")
