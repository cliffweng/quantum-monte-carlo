# Quantum Monte Carlo Explorer

> **Created by Cliff Weng.**
> If you use, adapt, or build on this project — in research, teaching, or products — please credit the original author:
> **"Quantum Monte Carlo Explorer by Cliff Weng"** with a link to this repository.

An interactive **educational Streamlit application** comparing Classical Monte Carlo methods with Quantum Amplitude Estimation (QAE) for financial derivatives pricing. Covers European and American options, binomial trees, Least-Squares Monte Carlo, and quantum backward induction — all with interactive visualisations, tooltips, and in-app explanations.

---

## Pages at a glance

| # | Page | What you learn |
|---|------|----------------|
| 1 | 🎲 Classical MC — π Estimation | Monte Carlo convergence (1/√N) via the circle-area method |
| 2 | 🌀 Quantum MC — π Estimation | Quantum Amplitude Estimation grid oracle; O(1/N) query scaling |
| 3 | 📈 Classical MC — Option Pricing | European call/put via GBM simulation; benchmarked against Black-Scholes |
| 4 | 🔬 Quantum MC — Option Pricing | Same European option priced via Iterative QAE; put via put-call parity |
| 5 | 🎯 Classical MC — American Options | Longstaff-Schwartz LSM; Binomial Tree (CRR) benchmark; interactive lattice diagram |
| 6 | ⚛ Quantum MC — American Options | Quantum backward induction (QAE per node per step); Bermuda approximation |
| 7 | ⚡ Classical vs Quantum: Speedup | Log-log comparison of O(1/√N) vs O(1/N) query complexity |

---

## Quickstart

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run src/app.py
```

The app runs without Qiskit — quantum pages degrade gracefully to theory-only mode with install instructions.

---

## Project structure

```
quantum-monte-carlo/
├── src/
│   ├── app.py              # Streamlit UI — all 7 pages
│   ├── classical_mc.py     # GBM paths, Black-Scholes, LSM, CRR binomial tree
│   └── quantum_mc.py       # QAE via qiskit-finance + qiskit-algorithms
├── tests/
│   ├── test_classical_mc.py
│   └── test_quantum_mc.py
├── requirements.txt
└── .venv/
```

---

## Requirements

```
streamlit>=1.32
numpy>=1.26
scipy>=1.12
plotly>=5.20
pandas>=2.0
```

**Optional — quantum simulation (pages 2, 4, 6):**
```
qiskit>=1.0
qiskit-aer>=0.14
qiskit-algorithms>=0.3
qiskit-finance>=0.4
```

Install everything: `pip install -r requirements.txt`

---

## Algorithms implemented

### Classical methods

#### Monte Carlo π estimation
Scatter N uniform random points in [0,1]². The fraction landing inside the quarter-circle converges to π/4. Error ∝ 1/√N.

#### European option pricing (GBM / Black-Scholes)
Simulate S_T = S₀ exp[(r−σ²/2)T + σ√T Z], Z∼N(0,1). Price = e^{−rT} · E[payoff(S_T)].  
Benchmarked against the exact Black-Scholes-Merton (1973) formula.

#### American option pricing — Least-Squares Monte Carlo (LSM)
Longstaff & Schwartz (2001). Simulate N GBM paths, then work backward:  
for each exercise date, regress discounted future cashflows on polynomial basis functions [1, S, S²] to estimate the **continuation value**. Exercise where intrinsic value > continuation value.

#### American option pricing — CRR Binomial Tree
Cox, Ross & Rubinstein (1979). Build a recombining N-step lattice with up-factor u = exp(σ√Δt), risk-neutral probability p = (e^{rΔt}−d)/(u−d). Backward induction gives exact American option values. Used as ground-truth benchmark (500 steps ≈ exact).

The interactive **Binomial Tree tab** visualises a smaller lattice (5–12 steps) with nodes colour-coded: 🟠 exercise early · 🔵 hold · ⚫ at expiry.

---

### Quantum methods

#### Quantum π estimation (QAE grid oracle)
Encode a 2ⁿ×2ⁿ uniform grid in superposition; mark states inside the quarter-circle with an MCX oracle; run Iterative Amplitude Estimation (IAE) to estimate P(inside) = π/4. Error ∝ 1/N_queries — quadratic speedup over classical.

#### Quantum European option pricing
1. `LogNormalDistribution(n)` prepares Σᵢ √pᵢ |i⟩ — the discretised risk-neutral stock price distribution.
2. `EuropeanCallPricingObjective` rotates an ancilla qubit by arcsin(√(f(Sᵢ)/f_max)) proportional to the payoff.
3. `IterativeAmplitudeEstimation` estimates P(ancilla=|1⟩) = E[f/f_max] in **O(1/ε)** oracle queries.

Put pricing applies exact put-call parity (P = C − S₀ + Ke^{−rT}) to the QAE call estimate.

#### Quantum American option pricing (backward induction)
At each of n_steps Bermuda exercise dates, for every node sᵢ on a 2ⁿ price grid:
- `LogNormalDistribution` prepares the one-step GBM transition from sᵢ.
- A multi-controlled-RY oracle encodes the previous-step value function V as rotation angles.
- IAE estimates E[V(S_{t+Δt}) | S_t = sᵢ] in **O(1/ε)** queries.

Total query complexity: **O(N · n_steps / ε)** vs O(N · n_steps / ε²) classical samples — a quadratic speedup in each conditional expectation.

---

## Running the tests

```bash
pytest tests/
# or just the classical suite (no Qiskit needed):
pytest tests/test_classical_mc.py
```

---

## References

| Paper | Relevance |
|-------|-----------|
| Black & Scholes (1973); Merton (1973) | European option closed-form formula |
| Cox, Ross & Rubinstein (1979) | Binomial tree model |
| Longstaff & Schwartz (2001) | Least-Squares Monte Carlo for American options |
| Brassard et al. (2002) | Quantum amplitude amplification and estimation |
| Woerner & Egger (2019) | Quantum risk analysis |
| Stamatopoulos et al. (2020) | Option pricing using quantum computers |
| Montanaro (2015) | Quantum speedup of Monte Carlo methods |

---

## Credit & licence

**Author:** Cliff Weng

This project is provided for educational and research purposes.  
If you use, adapt, or reference this work — in papers, courses, presentations, or software — please include the following attribution:

> *Quantum Monte Carlo Explorer* by Cliff Weng.

Pull requests and issue reports are welcome.
