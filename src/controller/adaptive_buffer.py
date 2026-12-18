"""Client-side reactive playout-buffer and barge-in controller for BabelFish.

Implements the reactive target playout buffer formula:

    B*(t) = clip( z * sqrt(sigma_net^2 + sigma_gpu^2) - lam * p_barge * C_waste,
                  B_min, B_max )

- Passive listening (p_barge ~ 0): allows 1-2 ticks of faster-than-real-time
  lookahead so the GPU scheduler can coalesce batches and absorb WAN jitter.
- Rising interruption probability (p_barge up): collapses B* toward B_min
  (1 tick), which gates late-binding video rendering during barge-in storms.

Units: milliseconds of playout lookahead throughout (B_min / B_max default to
one and two 80 ms ticks per design §2). ``lam``, ``C_waste`` and ``z`` have no
frozen numeric values in the pre-registration; the defaults chosen here are
recorded in the program report for owner review. The formula itself is
byte-for-byte design §2.

Pure Python 3.12 standard library only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AdaptiveBufferConfig:
    """Controller constants. Defaults: z=2.0 (z_alpha), lam=1.0, C_waste=1000 ms,
    B_min=80 ms (1 x 80 ms tick), B_max=160 ms (2 x 80 ms tick) per design §2."""

    z: float = 2.0
    lam: float = 1.0
    c_waste_ms: float = 1000.0
    b_min_ms: float = 80.0
    b_max_ms: float = 160.0

    def __post_init__(self) -> None:
        if self.z < 0:
            raise ValueError("z must be non-negative")
        if self.lam < 0:
            raise ValueError("lam must be non-negative")
        if self.c_waste_ms < 0:
            raise ValueError("c_waste_ms must be non-negative")
        if self.b_min_ms < 0 or self.b_max_ms < self.b_min_ms:
            raise ValueError("require 0 <= b_min_ms <= b_max_ms")


DEFAULT_CONFIG = AdaptiveBufferConfig()


def clip(x: float, lo: float, hi: float) -> float:
    """clamp x into [lo, hi]."""
    return lo if x < lo else (hi if x > hi else x)


def target_buffer_ms(
    sigma_net_ms: float,
    sigma_gpu_ms: float,
    p_barge: float,
    config: AdaptiveBufferConfig = DEFAULT_CONFIG,
) -> float:
    """B*(t) = clip(z*sqrt(sigma_net^2 + sigma_gpu^2) - lam*p_barge*C_waste, B_min, B_max).

    Exactly design §2. Non-strictly increasing in both sigmas, non-strictly
    decreasing in p_barge, always within [B_min, B_max].
    """
    if sigma_net_ms < 0 or sigma_gpu_ms < 0:
        raise ValueError("sigmas must be non-negative")
    if not 0.0 <= p_barge <= 1.0:
        raise ValueError("p_barge must be in [0, 1]")
    lookahead = config.z * math.sqrt(sigma_net_ms**2 + sigma_gpu_ms**2)
    barge_penalty = config.lam * p_barge * config.c_waste_ms
    return clip(lookahead - barge_penalty, config.b_min_ms, config.b_max_ms)


class AdaptiveBuffer:
    """Closed-loop per-session controller consuming (sigma_net, sigma_gpu, p_barge).

    Keeps the GPU jitter estimate as closed-loop state (updated by the operator
    from tick-timing telemetry) so ``update()`` matches the design's B_i*(t)
    signature of consuming live transport + GPU telemetry each tick.
    """

    def __init__(self, session_id: str, config: AdaptiveBufferConfig = DEFAULT_CONFIG) -> None:
        self.session_id = session_id
        self.config = config
        self.sigma_gpu_ms: float = 0.0
        self.p_barge: float = 0.0
        self.sigma_net_ms: float = 0.0

    def observe_gpu_jitter(self, sigma_gpu_ms: float) -> None:
        if sigma_gpu_ms < 0:
            raise ValueError("sigma_gpu_ms must be non-negative")
        self.sigma_gpu_ms = sigma_gpu_ms

    def update(self, sigma_net_ms: float, p_barge: float) -> float:
        """One controller tick: store telemetry, return B*(t) in ms."""
        if sigma_net_ms < 0:
            raise ValueError("sigma_net_ms must be non-negative")
        if not 0.0 <= p_barge <= 1.0:
            raise ValueError("p_barge must be in [0, 1]")
        self.sigma_net_ms = sigma_net_ms
        self.p_barge = p_barge
        return target_buffer_ms(sigma_net_ms, self.sigma_gpu_ms, p_barge, self.config)
