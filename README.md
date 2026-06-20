# Quantum Monte Carlo Explorer

An interactive Streamlit app that compares **Classical Monte Carlo** with **Quantum Amplitude Estimation (QAE)** for financial derivatives pricing.

## What it does

Four interactive sections:

| Section | Description |
|---|---|
| 🎲 Classical MC — π Estimation | Visualise Monte Carlo convergence (1/√N) via π approximation |
| 📈 Classical MC — Option Pricing | Price European calls via GBM simulation, benchmarked against Black-Scholes |
| 🔬 Quantum MC — Option Pricing | Price the same option via Iterative QAE on Qiskit Aer simulator |
| ⚡ Classical vs Quantum: Speedup | Log-log comparison of O(1/√N) vs O(1/N) query complexity |

## Quickstart

```bash
# Activate the virtual environment
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

# Run the app
streamlit run src/app.py
```

## Project structure

```
quantum-monte-carlo/
├── src/
│   ├── app.py            # Streamlit UI (4 pages)
│   ├── classical_mc.py   # GBM simulation, Black-Scholes, π estimation
│   └── quantum_mc.py     # QAE via qiskit-finance + qiskit-algorithms
├── tests/
│   ├── test_classical_mc.py
│   └── test_quantum_mc.py
├── requirements.txt
└── .venv/
```

## Requirements

```
streamlit>=1.32
numpy>=1.26
scipy>=1.12
plotly>=5.20
qiskit>=1.0
qiskit-aer>=0.14
qiskit-algorithms>=0.3
qiskit-finance>=0.4
```

Install: `pip install -r requirements.txt`

## How the quantum pricing works

1. **State loading** — `LogNormalDistribution` encodes the risk-neutral stock price distribution into qubit amplitudes
2. **Payoff oracle** — `EuropeanCallExpectedValue` rotates an ancilla qubit proportional to max(S_T − K, 0)
3. **IAE** — Iterative Amplitude Estimation extracts the expected payoff using **O(1/ε)** oracle queries, versus classical MC's **O(1/ε²)** paths — a quadratic speedup

The quantum section falls back gracefully to theory-only mode if Qiskit is not installed.

## References

- Brassard et al. (2002) — *Quantum amplitude amplification and estimation*
- Stamatopoulos et al. (2020) — *Option Pricing using Quantum Computers*
- Woerner & Egger (2019) — *Quantum risk analysis*
