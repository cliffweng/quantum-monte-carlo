"""
Quantum Monte Carlo using Qiskit's Quantum Amplitude Estimation (QAE).

Key idea: Classical MC converges as O(1/√N) shots → ε accuracy needs N ∝ 1/ε² shots.
          QAE converges as O(1/N) queries  → ε accuracy needs N ∝ 1/ε  queries.
          Quadratic speedup in query complexity.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class QAEResult:
    price: float
    conf_int: tuple[float, float]
    num_oracle_queries: int
    epsilon_target: float
    circuit_depth: Optional[int]
    circuit_qubits: Optional[int]
    circuit_diagram: Optional[str]
    success: bool
    error: str = ""


def _check_imports() -> tuple[bool, str]:
    try:
        import qiskit  # noqa: F401
        import qiskit_aer  # noqa: F401
        import qiskit_algorithms  # noqa: F401
        import qiskit_finance  # noqa: F401
        return True, ""
    except ImportError as e:
        return False, str(e)


def quantum_option_price(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    num_uncertainty_qubits: int = 3,
    epsilon: float = 0.01,
    alpha: float = 0.05,
    option_type: str = "call",
) -> QAEResult:
    """
    Price a European call or put via Iterative Quantum Amplitude Estimation.

    Call: uses LogNormalDistribution + EuropeanCallPricingObjective directly.
    Put:  prices the call via QAE, then applies put-call parity (P = C − S₀ + K·e^{−rT}).
    """
    ok, err = _check_imports()
    if not ok:
        return QAEResult(
            price=0, conf_int=(0, 0), num_oracle_queries=0,
            epsilon_target=epsilon, circuit_depth=None, circuit_qubits=None,
            circuit_diagram=None, success=False,
            error=f"Missing Qiskit packages: {err}"
        )

    try:
        from qiskit_finance.circuit.library import (
            LogNormalDistribution,
            EuropeanCallPricingObjective,
        )
        from qiskit_algorithms import IterativeAmplitudeEstimation, EstimationProblem
        from qiskit.primitives import StatevectorSampler

        # --- Log-normal parameters for S_T ---
        mu_ln = (r - 0.5 * sigma**2) * T + np.log(S0)
        sigma_ln = sigma * np.sqrt(T)
        low = np.exp(mu_ln - 3 * sigma_ln)
        high = np.exp(mu_ln + 3 * sigma_ln)

        # Rescaling factor maps expected payoff into [0, 1] for amplitude encoding
        # Choose c_approx so that max(S_T - K, 0) / (high - K) * c_approx ≤ 1
        c_approx = min(0.25, 1.0 / (high - K + 1e-9)) if high > K else 0.25

        # --- Quantum circuits ---
        uncertainty_model = LogNormalDistribution(
            num_uncertainty_qubits,
            mu=mu_ln,
            sigma=sigma_ln**2,
            bounds=(low, high),
        )

        european_call = EuropeanCallPricingObjective(
            num_state_qubits=num_uncertainty_qubits,
            strike_price=K,
            rescaling_factor=c_approx,
            bounds=(low, high),
        )

        # Compose: uncertainty loads first, then payoff marks ancilla
        full_circuit = european_call.compose(uncertainty_model, front=True)

        # --- Estimation problem ---
        problem = EstimationProblem(
            state_preparation=full_circuit,
            objective_qubits=[num_uncertainty_qubits],
            post_processing=european_call.post_processing,
        )

        # --- Run IAE on Aer statevector simulator ---
        sampler = StatevectorSampler()
        iae = IterativeAmplitudeEstimation(
            epsilon_target=epsilon,
            alpha=alpha,
            sampler=sampler,
        )
        result = iae.estimate(problem)

        # Post-processing: IAE returns amplitude; post_processing maps to expected payoff
        # Discount to present value
        discount = np.exp(-r * T)
        ci_raw = result.confidence_interval_processed
        call_price = result.estimation_processed * discount
        call_ci = (ci_raw[0] * discount, ci_raw[1] * discount)

        if option_type == "put":
            # Put-call parity: P = C - S₀ + K·e^{-rT}  (exact for European options)
            parity_adj = -S0 + K * discount
            price = call_price + parity_adj
            conf_int = (call_ci[0] + parity_adj, call_ci[1] + parity_adj)
        else:
            price = call_price
            conf_int = call_ci

        # Circuit info
        depth = full_circuit.depth()
        n_qubits = full_circuit.num_qubits
        try:
            diagram = full_circuit.draw(output="text", fold=80).__str__()
        except Exception:
            diagram = None

        return QAEResult(
            price=price,
            conf_int=conf_int,
            num_oracle_queries=result.num_oracle_queries,
            epsilon_target=epsilon,
            circuit_depth=depth,
            circuit_qubits=n_qubits,
            circuit_diagram=diagram,
            success=True,
        )

    except Exception as exc:
        return QAEResult(
            price=0, conf_int=(0, 0), num_oracle_queries=0,
            epsilon_target=epsilon, circuit_depth=None, circuit_qubits=None,
            circuit_diagram=None, success=False, error=str(exc)
        )


@dataclass
class QPiResult:
    pi_estimate: float
    conf_int: tuple[float, float]
    num_oracle_queries: int
    grid_n: int
    grid_pi_approx: float
    circuit_depth: Optional[int]
    circuit_qubits: Optional[int]
    success: bool
    error: str = ""


def quantum_pi_estimate(
    num_qubits_per_axis: int = 3,
    epsilon: float = 0.05,
    alpha: float = 0.05,
) -> QPiResult:
    """
    Estimate π via QAE on a 2D grid oracle.

    Encodes a uniform 2^n × 2^n grid in superposition.
    Marks states inside the quarter unit circle with an MCX oracle.
    QAE estimates P(inside) = π/4  →  π = 4 × estimation.
    """
    ok, err = _check_imports()
    if not ok:
        return QPiResult(
            pi_estimate=0, conf_int=(0, 0), num_oracle_queries=0,
            grid_n=num_qubits_per_axis, grid_pi_approx=0,
            circuit_depth=None, circuit_qubits=None,
            success=False, error=f"Missing Qiskit packages: {err}",
        )

    try:
        from qiskit import QuantumCircuit
        from qiskit_algorithms import IterativeAmplitudeEstimation, EstimationProblem
        from qiskit.primitives import StatevectorSampler

        n = num_qubits_per_axis
        N = 2 ** n
        total_qubits = 2 * n  # n qubits for x, n for y

        # Midpoint rule: grid point (i,j) → (x,y) = ((i+0.5)/N, (j+0.5)/N)
        good_states = [
            (i, j)
            for i in range(N)
            for j in range(N)
            if ((i + 0.5) / N) ** 2 + ((j + 0.5) / N) ** 2 <= 1.0
        ]
        grid_pi_approx = 4 * len(good_states) / (N * N)

        # Build circuit: uniform superposition + oracle marking good states
        qc = QuantumCircuit(total_qubits + 1)
        qc.h(range(total_qubits))

        for i, j in good_states:
            i_bits = format(i, f'0{n}b')[::-1]  # LSB-first
            j_bits = format(j, f'0{n}b')[::-1]
            # X on 0-bits so MCX fires only for this (i,j) state
            flips = [k for k, b in enumerate(i_bits) if b == '0'] + \
                    [n + k for k, b in enumerate(j_bits) if b == '0']
            if flips:
                qc.x(flips)
            qc.mcx(list(range(total_qubits)), total_qubits)
            if flips:
                qc.x(flips)

        problem = EstimationProblem(
            state_preparation=qc,
            objective_qubits=[total_qubits],
        )

        iae = IterativeAmplitudeEstimation(
            epsilon_target=epsilon, alpha=alpha, sampler=StatevectorSampler()
        )
        result = iae.estimate(problem)

        # P(ancilla=|1⟩) = π/4  →  π = 4 × estimation
        pi_est = 4 * result.estimation
        ci = (4 * result.confidence_interval[0], 4 * result.confidence_interval[1])

        return QPiResult(
            pi_estimate=pi_est,
            conf_int=ci,
            num_oracle_queries=result.num_oracle_queries,
            grid_n=n,
            grid_pi_approx=grid_pi_approx,
            circuit_depth=qc.depth(),
            circuit_qubits=qc.num_qubits,
            success=True,
        )

    except Exception as exc:
        return QPiResult(
            pi_estimate=0, conf_int=(0, 0), num_oracle_queries=0,
            grid_n=num_qubits_per_axis, grid_pi_approx=0,
            circuit_depth=None, circuit_qubits=None,
            success=False, error=str(exc),
        )


@dataclass
class QAmericanResult:
    price: float
    conf_int: tuple[float, float]
    num_oracle_queries: int
    n_steps_used: int
    exercise_boundary: list  # [(t, critical_S), ...]
    circuit_depth: Optional[int]
    circuit_qubits: Optional[int]
    success: bool
    error: str = ""


def _qae_expectation(
    mu: float,
    sigma_sq: float,
    low: float,
    high: float,
    f_values: np.ndarray,
    n_qubits: int,
    epsilon: float,
    alpha: float,
):
    """
    QAE estimate of E_{S~LogNormal(mu,sigma_sq,[low,high])}[f(S)].

    f_values: array length 2^n_qubits — f evaluated at N uniform points in [low,high].
    Uses LogNormalDistribution state prep + multi-controlled-RY value oracle.
    """
    from qiskit_finance.circuit.library import LogNormalDistribution
    from qiskit_algorithms import IterativeAmplitudeEstimation, EstimationProblem
    from qiskit.primitives import StatevectorSampler
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import RYGate

    N = 2 ** n_qubits
    f_max = float(np.max(f_values))

    class _R:
        def __init__(self, val, depth=0, qubits=None):
            self.estimation = val
            self.num_oracle_queries = 0
            self.circuit_depth = depth
            self.circuit_qubits = qubits or (n_qubits + 1)

    if f_max < 1e-12:
        return _R(0.0)

    f_norm = np.clip(f_values / f_max, 0.0, 1.0)

    lognormal = LogNormalDistribution(n_qubits, mu=mu, sigma=sigma_sq, bounds=(low, high))

    # Value oracle: |j>|0> -> |j>(sqrt(1-f_j)|0> + sqrt(f_j)|1>)
    val_oracle = QuantumCircuit(n_qubits + 1)
    for j in range(N):
        f_j = float(f_norm[j])
        if f_j < 1e-12:
            continue
        angle = 2.0 * np.arcsin(np.sqrt(min(f_j, 1.0)))
        j_bits = format(j, f"0{n_qubits}b")[::-1]  # LSB-first
        zero_bits = [k for k, b in enumerate(j_bits) if b == "0"]
        if zero_bits:
            val_oracle.x(zero_bits)
        if n_qubits == 1:
            val_oracle.cry(angle, 0, 1)
        else:
            val_oracle.append(
                RYGate(angle).control(n_qubits),
                list(range(n_qubits)) + [n_qubits],
            )
        if zero_bits:
            val_oracle.x(zero_bits)

    full_circuit = QuantumCircuit(n_qubits + 1)
    full_circuit.compose(lognormal, qubits=list(range(n_qubits)), inplace=True)
    full_circuit.compose(val_oracle, inplace=True)

    problem = EstimationProblem(
        state_preparation=full_circuit,
        objective_qubits=[n_qubits],
        post_processing=lambda a: a * f_max,
    )

    iae = IterativeAmplitudeEstimation(
        epsilon_target=epsilon,
        alpha=alpha,
        sampler=StatevectorSampler(),
    )
    res = iae.estimate(problem)

    r = _R(res.estimation_processed, full_circuit.depth(), full_circuit.num_qubits)
    r.num_oracle_queries = res.num_oracle_queries
    return r


def quantum_american_put_price(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int = 5,
    num_uncertainty_qubits: int = 3,
    epsilon: float = 0.05,
    alpha: float = 0.05,
    option_type: str = "put",
) -> QAmericanResult:
    """
    American put or call via quantum-assisted backward induction (Bermuda approximation).

    At each of the n_steps exercise dates, QAE estimates
        E[V_{t+dt}(S_{t+dt}) | S_t = s_i]
    for every node s_i on a 2^n-point price grid, using a LogNormal state-prep
    circuit + a multi-controlled-RY value oracle.  The exercise boundary is then
    determined classically.

    Quantum advantage: each conditional expectation costs O(1/ε) oracle queries
    (vs O(1/ε²) classical samples), giving quadratic speedup in total query count.
    """
    ok, err = _check_imports()
    if not ok:
        return QAmericanResult(
            price=0, conf_int=(0, 0), num_oracle_queries=0, n_steps_used=n_steps,
            exercise_boundary=[], circuit_depth=None, circuit_qubits=None,
            success=False, error=f"Missing Qiskit packages: {err}",
        )

    try:
        N = 2 ** num_uncertainty_qubits
        dt = T / n_steps

        # Fixed price grid spanning ±3σ of the terminal log-normal
        mu_T = np.log(S0) + (r - 0.5 * sigma ** 2) * T
        sigma_T = sigma * np.sqrt(T)
        low_g = np.exp(mu_T - 3 * sigma_T)
        high_g = np.exp(mu_T + 3 * sigma_T)
        prices = np.linspace(low_g, high_g, N)

        is_put = option_type == "put"

        def _payoff(s):
            return np.maximum(K - s, 0.0) if is_put else np.maximum(s - K, 0.0)

        V = _payoff(prices)  # value at expiry

        exercise_boundary = []
        total_oracle_queries = 0
        first_depth = None
        first_qubits = None

        for step in range(n_steps - 1, 0, -1):
            t = step * dt
            V_cont = np.zeros(N)

            for i, s_i in enumerate(prices):
                mu_i = np.log(s_i) + (r - 0.5 * sigma ** 2) * dt
                sigma_sq_i = sigma ** 2 * dt
                sig_i = np.sqrt(sigma_sq_i)
                low_i = np.exp(mu_i - 3 * sig_i)
                high_i = np.exp(mu_i + 3 * sig_i)

                # Interpolate V onto the one-step-ahead grid
                grid_i = np.linspace(low_i, high_i, N)
                left_val = float(V[0]) if is_put else 0.0
                right_val = 0.0 if is_put else float(V[-1])
                V_i = np.interp(grid_i, prices, V, left=left_val, right=right_val)

                qr = _qae_expectation(
                    mu=mu_i, sigma_sq=sigma_sq_i,
                    low=low_i, high=high_i,
                    f_values=V_i,
                    n_qubits=num_uncertainty_qubits,
                    epsilon=epsilon, alpha=alpha,
                )
                V_cont[i] = qr.estimation * np.exp(-r * dt)
                total_oracle_queries += qr.num_oracle_queries
                if first_depth is None:
                    first_depth = qr.circuit_depth
                    first_qubits = qr.circuit_qubits

            exercise = _payoff(prices)
            V = np.where(exercise > V_cont, exercise, V_cont)

            itm = (prices < K) if is_put else (prices > K)
            ex_flag = (exercise > V_cont) & itm
            if np.any(ex_flag):
                boundary_s = float(prices[ex_flag].max() if is_put else prices[ex_flag].min())
                exercise_boundary.append((t, boundary_s))

        # One final QAE from the known S0 to get t=0 price
        mu_0 = np.log(S0) + (r - 0.5 * sigma ** 2) * dt
        sig_sq_0 = sigma ** 2 * dt
        sig_0 = np.sqrt(sig_sq_0)
        low_0 = np.exp(mu_0 - 3 * sig_0)
        high_0 = np.exp(mu_0 + 3 * sig_0)
        grid_0 = np.linspace(low_0, high_0, N)
        left_val_0 = float(V[0]) if is_put else 0.0
        right_val_0 = 0.0 if is_put else float(V[-1])
        V_0 = np.interp(grid_0, prices, V, left=left_val_0, right=right_val_0)

        qr0 = _qae_expectation(
            mu=mu_0, sigma_sq=sig_sq_0,
            low=low_0, high=high_0,
            f_values=V_0,
            n_qubits=num_uncertainty_qubits,
            epsilon=epsilon, alpha=alpha,
        )
        cont_at_0 = qr0.estimation * np.exp(-r * dt)
        intrinsic_at_0 = float(_payoff(np.array([S0]))[0])
        price = float(max(intrinsic_at_0, cont_at_0))
        total_oracle_queries += qr0.num_oracle_queries

        half_ci = epsilon * K * 0.5
        return QAmericanResult(
            price=price,
            conf_int=(max(0.0, price - half_ci), price + half_ci),
            num_oracle_queries=total_oracle_queries,
            n_steps_used=n_steps,
            exercise_boundary=sorted(exercise_boundary),
            circuit_depth=first_depth,
            circuit_qubits=first_qubits,
            success=True,
        )

    except Exception as exc:
        import traceback
        return QAmericanResult(
            price=0, conf_int=(0, 0), num_oracle_queries=0, n_steps_used=n_steps,
            exercise_boundary=[], circuit_depth=None, circuit_qubits=None,
            success=False, error=f"{exc}\n{traceback.format_exc()}",
        )


def qae_convergence_comparison(
    max_queries: int = 500,
    steps: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Theoretical comparison of Classical MC vs QAE error scaling.

    Classical MC error ∝ 1/√N
    QAE error         ∝ 1/N

    Returns (n_queries, classical_error, quantum_error).
    """
    n = np.unique(np.geomspace(1, max_queries, steps).astype(int))
    classical_error = 1.0 / np.sqrt(n)
    quantum_error = 1.0 / n
    # Normalize so both start at 1 (relative error)
    classical_error /= classical_error[0]
    quantum_error /= quantum_error[0]
    return n, classical_error, quantum_error
