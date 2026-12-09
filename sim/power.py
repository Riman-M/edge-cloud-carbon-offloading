"""Host power from a SPECpower_ssj2008 load-decile curve."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HostType:
    name: str
    cores: int
    ssj_ops_100: float
    load: np.ndarray   # fractions 0.0 to 1.0, increasing
    watts: np.ndarray  # power at each load point

    def __post_init__(self):
        if len(self.load) != len(self.watts) or len(self.load) < 2:
            raise ValueError(f"{self.name}: power curve needs matching load and watt points")
        if self.load[0] != 0.0 or self.load[-1] != 1.0 or np.any(np.diff(self.load) <= 0):
            raise ValueError(f"{self.name}: load points must rise from 0 to 1")

    @property
    def idle_watts(self) -> float:
        return float(self.watts[0])

    @property
    def ops_per_core(self) -> float:
        return self.ssj_ops_100 / self.cores

    def power(self, utilisation) -> np.ndarray:
        """Power in watts at a utilisation in [0, 1], linear between deciles."""
        u = np.asarray(utilisation, dtype=float)
        if np.any(u < 0) or np.any(u > 1 + 1e-9):
            raise ValueError(f"{self.name}: utilisation outside [0, 1]")
        return np.interp(np.clip(u, 0.0, 1.0), self.load, self.watts)

    def marginal_watts_per_core(self) -> float:
        """Average dynamic power of one busy core: (P(100%) - P(idle)) / cores."""
        return (float(self.watts[-1]) - self.idle_watts) / self.cores


def load_host_types(meta, curves) -> dict:
    """Build HostType objects from the host-types and specpower-curves tables."""
    out = {}
    for row in meta.itertuples():
        c = curves[curves["host_type"] == row.host_type].sort_values("load_pct")
        if c.empty:
            raise ValueError(f"no power curve for host type {row.host_type}")
        out[row.host_type] = HostType(
            name=row.host_type,
            cores=int(row.cores),
            ssj_ops_100=float(row.ssj_ops_100),
            load=c["load_pct"].to_numpy(dtype=float) / 100.0,
            watts=c["watts"].to_numpy(dtype=float),
        )
    return out
