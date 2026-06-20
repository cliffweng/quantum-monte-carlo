import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from classical_mc import (
    estimate_pi,
    pi_convergence,
    price_european_call_mc,
    black_scholes_call,
    simulate_gbm_paths,
)


def test_pi_estimate_rough():
    pi_est, *_ = estimate_pi(50_000)
    assert abs(pi_est - np.pi) < 0.05, f"Pi estimate too far off: {pi_est}"


def test_pi_estimate_deterministic():
    a, *_ = estimate_pi(1000, seed=7)
    b, *_ = estimate_pi(1000, seed=7)
    assert a == b


def test_pi_convergence_shape():
    ns, ests = pi_convergence(max_samples=5000, steps=20)
    assert len(ns) == len(ests)
    assert ns[0] >= 10
    assert ns[-1] <= 5000


def test_bs_call_atm():
    # At-the-money, short-dated: price should be ~0.08*S0 for σ=0.20, T=1
    price = black_scholes_call(100, 100, 0.05, 0.20, 1.0)
    assert 5 < price < 15, f"BS price out of range: {price}"


def test_bs_call_intrinsic_floor():
    # Deep in-the-money: price >= intrinsic (S - K*e^{-rT})
    S0, K, r, sigma, T = 150, 100, 0.05, 0.2, 1.0
    price = black_scholes_call(S0, K, r, sigma, T)
    intrinsic = S0 - K * np.exp(-r * T)
    assert price >= intrinsic - 1e-9


def test_mc_price_vs_bs():
    S0, K, r, sigma, T = 100, 105, 0.05, 0.20, 1.0
    bs = black_scholes_call(S0, K, r, sigma, T)
    mc_price, se, *_ = price_european_call_mc(S0, K, r, sigma, T, n_paths=100_000)
    assert abs(mc_price - bs) < 5 * se, (
        f"MC price {mc_price:.4f} too far from BS {bs:.4f} (se={se:.4f})"
    )


def test_mc_payoff_nonneg():
    _, _, _, payoffs = price_european_call_mc(100, 100, 0.05, 0.20, 1.0, n_paths=1000)
    assert np.all(payoffs >= 0)


def test_gbm_paths_shape():
    paths = simulate_gbm_paths(100, 0.05, 0.20, 1.0, n_paths=50, n_steps=252)
    assert paths.shape == (50, 253)
    assert np.all(paths > 0), "All stock prices must be positive"


def test_gbm_paths_start():
    paths = simulate_gbm_paths(100, 0.05, 0.20, 1.0, n_paths=100, n_steps=50)
    assert np.allclose(paths[:, 0], 100.0)
