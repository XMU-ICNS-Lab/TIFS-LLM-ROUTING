"""Runtime settings for one RLLUR UAV client."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RLLURConfig:
    """RLLUR hyperparameters."""

    max_neighbors: int = 2
    power_levels_mw: tuple[int, ...] = (50, 75, 100)
    max_parallel_relays: int = 2
    discount_factor: float = 0.5
    learning_rate: float = 3e-5
    batch_size: int = 64
    replay_capacity: int = 256
    trust_alpha: float = 0.8
    trust_success_threshold: float = 0.7
    trust_down: float = 0.5
    trust_up: float = 0.5
    trust_min: float = 0.0
    trust_max: float = 1.0
    latency_limit_s: float = 0.8
    pdr_limit: float = 0.5
    latency_penalty: float = 0.5
    pdr_penalty: float = 0.5
    utility_pdr_weight: float = 5.0
    utility_latency_weight: float = 10.0
    utility_energy_weight: float = 0.001
    utility_bias: float = 10.0

    @property
    def state_size(self) -> int:
        # [n, (relative location, speed, gain, trust) * N,
        #  RSS_J, battery, phi, zeta, hop, PDR, latency]
        return 4 * self.max_neighbors + 8
