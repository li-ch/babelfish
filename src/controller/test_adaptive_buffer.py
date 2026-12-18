"""Frozen Step-5/6 pytest suite for the adaptive buffer controller (A4, stage 1).

Covers the frozen stage-1 assertions: clip bounds and a monotone response to
p_barge, against the exact design §2 formula
B*(t) = clip(z*sqrt(sigma_net^2 + sigma_gpu^2) - lam*p_barge*C_waste, B_min, B_max).
"""

import math
import random

import pytest

from adaptive_buffer import (
    AdaptiveBuffer,
    AdaptiveBufferConfig,
    target_buffer_ms,
)


def test_clip_bounds_and_exact_formula():
    cfg = AdaptiveBufferConfig(
        z=2.0, lam=1.0, c_waste_ms=1000.0, b_min_ms=80.0, b_max_ms=160.0
    )
    rng = random.Random(7)
    for _ in range(200):
        s_net = rng.uniform(0.0, 200.0)
        s_gpu = rng.uniform(0.0, 200.0)
        p = rng.random()
        b = target_buffer_ms(s_net, s_gpu, p, cfg)
        assert cfg.b_min_ms <= b <= cfg.b_max_ms

    # Exact-formula spot checks (the formula is byte-for-byte design §2):
    # 2*sqrt(30^2 + 40^2) = 2*50 = 100 -> inside the window.
    assert target_buffer_ms(30.0, 40.0, 0.0, cfg) == pytest.approx(100.0)
    # 100 - 1*1*1000 -> far below B_min -> clipped to 80.
    assert target_buffer_ms(30.0, 40.0, 1.0, cfg) == cfg.b_min_ms
    # 2*sqrt(100^2+100^2) = 282.8 -> far above B_max -> clipped to 160.
    assert target_buffer_ms(100.0, 100.0, 0.0, cfg) == cfg.b_max_ms
    assert target_buffer_ms(100.0, 100.0, 0.0, cfg) == pytest.approx(
        min(2.0 * math.sqrt(2.0) * 100.0, 160.0)
    )
    # Zero-sigma floor case.
    assert target_buffer_ms(0.0, 0.0, 0.0, cfg) == cfg.b_min_ms


def test_monotone_response_to_p_barge():
    cfg = AdaptiveBufferConfig(
        z=2.0, lam=1.0, c_waste_ms=500.0, b_min_ms=40.0, b_max_ms=200.0
    )
    p_grid = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
    for s_net, s_gpu in ((40.0, 40.0), (50.0, 0.0), (0.0, 120.0), (80.0, 30.0)):
        vals = [target_buffer_ms(s_net, s_gpu, p, cfg) for p in p_grid]
        # Non-increasing everywhere as interruption probability rises...
        assert all(a >= b for a, b in zip(vals, vals[1:])), (s_net, s_gpu, vals)
        # ...with a strict collapse well before p_barge = 1.
        assert vals[0] > vals[-1]
    # At p_barge = 1 the buffer is pinned to B_min for every telemetry point.
    assert all(
        target_buffer_ms(s, g, 1.0, cfg) == cfg.b_min_ms
        for s, g in ((40.0, 40.0), (50.0, 0.0), (0.0, 120.0), (80.0, 30.0))
    )

    # Default (design) bounds B_min=80 / B_max=160 ms: passive listening holds
    # the 1-2 tick lookahead, rising p_barge collapses it toward 1 tick.
    dflt = AdaptiveBufferConfig()
    vals = [target_buffer_ms(60.0, 60.0, p, dflt) for p in p_grid]
    assert vals[0] == dflt.b_max_ms
    assert vals[-1] == dflt.b_min_ms
    assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_closed_loop_controller_matches_pure_formula():
    cfg = AdaptiveBufferConfig()
    ab = AdaptiveBuffer("sess-1", cfg)
    ab.observe_gpu_jitter(40.0)
    assert ab.update(30.0, 0.0) == pytest.approx(target_buffer_ms(30.0, 40.0, 0.0, cfg))
    # One tick later: rising p_barge collapses the buffer through the same path.
    b_star = ab.update(30.0, 0.5)
    assert b_star == pytest.approx(target_buffer_ms(30.0, 40.0, 0.5, cfg))
    assert b_star == cfg.b_min_ms
    # Telemetry state is retained for the next tick.
    assert (ab.sigma_net_ms, ab.sigma_gpu_ms, ab.p_barge) == (30.0, 40.0, 0.5)


def test_input_validation():
    with pytest.raises(ValueError):
        target_buffer_ms(-1.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        target_buffer_ms(0.0, -0.5, 0.0)
    with pytest.raises(ValueError):
        target_buffer_ms(0.0, 0.0, 1.5)
    with pytest.raises(ValueError):
        target_buffer_ms(0.0, 0.0, -0.1)
    with pytest.raises(ValueError):
        AdaptiveBufferConfig(b_min_ms=160.0, b_max_ms=80.0)
    with pytest.raises(ValueError):
        AdaptiveBufferConfig(lam=-1.0)
    controller = AdaptiveBuffer("x")
    with pytest.raises(ValueError):
        controller.update(0.0, -0.5)
    with pytest.raises(ValueError):
        controller.observe_gpu_jitter(-1.0)
