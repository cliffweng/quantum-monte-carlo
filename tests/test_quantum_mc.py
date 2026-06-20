import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from quantum_mc import qae_convergence_comparison, _check_imports

QISKIT_AVAILABLE, _ = _check_imports()


def test_convergence_comparison_shape():
    n, classical, quantum = qae_convergence_comparison(max_queries=500, steps=20)
    assert len(n) == len(classical) == len(quantum)
    assert n[0] >= 1
    assert n[-1] <= 500


def test_convergence_quantum_faster():
    n, classical, quantum = qae_convergence_comparison(max_queries=1000, steps=50)
    # After first point (both normalised to 1), quantum should decay faster
    assert np.all(quantum[1:] <= classical[1:] + 1e-9)


@pytest.mark.skipif(not QISKIT_AVAILABLE, reason="Qiskit not installed")
def test_qae_option_price_close_to_bs():
    from quantum_mc import quantum_option_price
    from classical_mc import black_scholes_call

    S0, K, r, sigma, T = 100, 105, 0.05, 0.20, 1.0
    bs = black_scholes_call(S0, K, r, sigma, T)
    result = quantum_option_price(S0, K, r, sigma, T, num_uncertainty_qubits=3, epsilon=0.03)
    assert result.success, f"QAE failed: {result.error}"
    assert abs(result.price - bs) < 2.0, (
        f"QAE price {result.price:.4f} too far from BS {bs:.4f}"
    )


@pytest.mark.skipif(not QISKIT_AVAILABLE, reason="Qiskit not installed")
def test_qae_result_fields():
    from quantum_mc import quantum_option_price
    result = quantum_option_price(100, 105, 0.05, 0.20, 1.0, num_uncertainty_qubits=2, epsilon=0.05)
    assert result.success
    assert result.num_oracle_queries > 0
    assert result.conf_int[0] <= result.price <= result.conf_int[1]


def test_import_check_returns_bool():
    ok, msg = _check_imports()
    assert isinstance(ok, bool)
    assert isinstance(msg, str)
