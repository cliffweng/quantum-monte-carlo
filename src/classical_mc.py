import numpy as np
from scipy.stats import norm


def estimate_pi(n_samples: int, seed: int = 42):
    """Estimate π by sampling random points in the unit square."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n_samples)
    y = rng.uniform(0, 1, n_samples)
    inside = (x**2 + y**2) <= 1.0
    pi_estimate = 4.0 * np.sum(inside) / n_samples
    return pi_estimate, x, y, inside


def pi_convergence(max_samples: int = 10_000, steps: int = 60, seed: int = 42):
    """Return (sample_counts, pi_estimates) showing convergence toward π."""
    rng = np.random.default_rng(seed)
    ns = np.unique(np.geomspace(10, max_samples, steps).astype(int))
    x = rng.uniform(0, 1, max_samples)
    y = rng.uniform(0, 1, max_samples)
    inside = (x**2 + y**2) <= 1.0
    cumsum = np.cumsum(inside)
    estimates = 4.0 * cumsum[ns - 1] / ns
    return ns, estimates


def price_european_mc(
    S0: float, K: float, r: float, sigma: float, T: float,
    n_paths: int, option_type: str = "call", seed: int = 42,
):
    """Price a European call or put using Monte Carlo under GBM."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_paths)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    payoffs = np.maximum(ST - K, 0.0) if option_type == "call" else np.maximum(K - ST, 0.0)
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    std_err = discount * np.std(payoffs, ddof=1) / np.sqrt(n_paths)
    return price, std_err, ST, payoffs


def price_european_call_mc(S0: float, K: float, r: float, sigma: float, T: float,
                            n_paths: int, seed: int = 42):
    """Price a European call using Monte Carlo under GBM."""
    return price_european_mc(S0, K, r, sigma, T, n_paths, option_type="call", seed=seed)


def simulate_gbm_paths(S0: float, r: float, sigma: float, T: float,
                        n_paths: int, n_steps: int = 252, seed: int = 42):
    """Simulate GBM price paths (shape: n_paths x n_steps+1)."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    increments = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1)
    return S0 * np.exp(log_paths)


def binomial_tree_data(
    S0: float, K: float, r: float, sigma: float, T: float,
    n_vis_steps: int = 8, option_type: str = "put",
):
    """
    Build the full binomial tree for visualization (small n_vis_steps).

    Returns (stock_tree, value_tree, exercise_tree, dt, u, d, p) where each
    *_tree is a list of lists: tree[i][j] = value at step i with j up-moves.
    exercise_tree[i][j] = True  →  early exercise is optimal at that node.
    """
    dt = T / n_vis_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(r * dt) - d) / (u - d)
    df_step = np.exp(-r * dt)
    is_put = option_type == "put"

    stock_tree = [[S0 * u ** j * d ** (i - j) for j in range(i + 1)]
                  for i in range(n_vis_steps + 1)]

    V_term = [max(K - s, 0.0) if is_put else max(s - K, 0.0) for s in stock_tree[-1]]
    value_tree = [None] * (n_vis_steps + 1)
    exercise_tree = [None] * (n_vis_steps + 1)
    value_tree[n_vis_steps] = V_term[:]
    exercise_tree[n_vis_steps] = [v > 0 for v in V_term]

    for i in range(n_vis_steps - 1, -1, -1):
        V_next = value_tree[i + 1]
        V_row, ex_row = [], []
        for j in range(i + 1):
            cont = df_step * (p * V_next[j + 1] + (1 - p) * V_next[j])
            intr = (max(K - stock_tree[i][j], 0.0) if is_put
                    else max(stock_tree[i][j] - K, 0.0))
            V_row.append(max(cont, intr))
            ex_row.append(intr > cont and intr > 0)
        value_tree[i] = V_row
        exercise_tree[i] = ex_row

    return stock_tree, value_tree, exercise_tree, dt, u, d, p


def price_american_binomial(
    S0: float, K: float, r: float, sigma: float, T: float,
    n_steps: int = 500, option_type: str = "put",
) -> float:
    """
    Cox-Ross-Rubinstein binomial tree price for an American call or put.

    With n_steps=500 this is effectively exact and serves as a benchmark
    comparable to Black-Scholes for European options.
    """
    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(r * dt) - d) / (u - d)
    df = np.exp(-r * dt)
    is_put = option_type == "put"

    # Terminal stock prices: index j = number of up-moves (0 → n_steps)
    j = np.arange(n_steps + 1)
    ST = S0 * u ** j * d ** (n_steps - j)

    V = np.maximum(K - ST, 0.0) if is_put else np.maximum(ST - K, 0.0)

    for i in range(n_steps - 1, -1, -1):
        j_i = np.arange(i + 1)
        S_i = S0 * u ** j_i * d ** (i - j_i)
        V = df * (p * V[1:i + 2] + (1 - p) * V[0:i + 1])
        intrinsic = np.maximum(K - S_i, 0.0) if is_put else np.maximum(S_i - K, 0.0)
        V = np.maximum(V, intrinsic)

    return float(V[0])


def black_scholes_call(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    """Closed-form Black-Scholes price for a European call."""
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def black_scholes_put(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    """Closed-form Black-Scholes price for a European put."""
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


def price_american_lsm(
    S0: float, K: float, r: float, sigma: float, T: float,
    n_paths: int, n_steps: int = 50, option_type: str = "put", seed: int = 42,
):
    """
    Longstaff-Schwartz LSM for American call or put.

    Returns (price, std_err, paths, exercise_step) where exercise_step[i] is the
    time-step index at which path i exercises (n_steps = held to expiry).
    """
    dt = T / n_steps
    df = np.exp(-r * dt)
    is_put = option_type == "put"

    paths = simulate_gbm_paths(S0, r, sigma, T, n_paths=n_paths, n_steps=n_steps, seed=seed)

    cashflow = (np.maximum(K - paths[:, -1], 0.0) if is_put
                else np.maximum(paths[:, -1] - K, 0.0))
    exercise_step = np.full(n_paths, n_steps, dtype=int)

    for t in range(n_steps - 1, 0, -1):
        S_t = paths[:, t]
        itm = np.where(S_t < K)[0] if is_put else np.where(S_t > K)[0]
        if len(itm) < 5:
            continue

        S_itm = S_t[itm]
        disc_cf = cashflow[itm] * df ** (exercise_step[itm] - t)

        X = np.column_stack([np.ones_like(S_itm), S_itm, S_itm ** 2])
        coeffs, _, _, _ = np.linalg.lstsq(X, disc_cf, rcond=None)
        continuation = X @ coeffs

        exercise_val = (K - S_itm) if is_put else (S_itm - K)
        exercise_now = exercise_val > np.maximum(continuation, 0.0)

        idx_ex = itm[exercise_now]
        cashflow[idx_ex] = exercise_val[exercise_now]
        exercise_step[idx_ex] = t

    discounted = cashflow * df ** exercise_step
    price = float(np.mean(discounted))
    std_err = float(np.std(discounted, ddof=1) / np.sqrt(n_paths))
    return price, std_err, paths, exercise_step


def price_american_put_lsm(
    S0: float, K: float, r: float, sigma: float, T: float,
    n_paths: int, n_steps: int = 50, seed: int = 42,
):
    """Backward-compat wrapper — use price_american_lsm with option_type='put'."""
    return price_american_lsm(S0, K, r, sigma, T, n_paths, n_steps, option_type="put", seed=seed)
