"""
Quantum Monte Carlo Explorer
Compare Classical Monte Carlo with Quantum Amplitude Estimation (Qiskit).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

from classical_mc import (
    estimate_pi,
    pi_convergence,
    price_european_call_mc,
    price_european_mc,
    simulate_gbm_paths,
    black_scholes_call,
    black_scholes_put,
    price_american_lsm,
    price_american_put_lsm,
)
from quantum_mc import (
    quantum_option_price,
    quantum_pi_estimate,
    qae_convergence_comparison,
    quantum_american_put_price,
    _check_imports,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Quantum Monte Carlo Explorer",
    page_icon="⚛",
    layout="wide",
    initial_sidebar_state="expanded",
)

QISKIT_AVAILABLE, QISKIT_ERR = _check_imports()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚛ QMC Explorer")
    page = st.radio(
        "Section",
        [
            "🎲 Classical MC — π Estimation",
            "🌀 Quantum MC — π Estimation",
            "📈 Classical MC — Option Pricing",
            "🔬 Quantum MC — Option Pricing",
            "🎯 Classical MC — American Options",
            "⚛ Quantum MC — American Options",
            "⚡ Classical vs Quantum: Speedup",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    if QISKIT_AVAILABLE:
        st.success("Qiskit ✓ ready")
    else:
        st.warning("Qiskit not found — quantum section shows theory only.")
        with st.expander("Install"):
            st.code("pip install qiskit qiskit-aer qiskit-algorithms qiskit-finance")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Classical MC π Estimation
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🎲 Classical MC — π Estimation":
    st.title("Classical Monte Carlo: Estimating π")

    st.markdown("""
**How it works:** Scatter random points uniformly in the unit square [0,1]².
The fraction that fall inside the quarter-circle (x²+y²≤1) converges to **π/4**.

$$\\hat{\\pi} = 4 \\cdot \\frac{\\text{points inside circle}}{\\text{total points}}$$

Error shrinks as **1/√N** — doubling accuracy needs **4× more samples**.
""")

    col1, col2 = st.columns([1, 2])
    with col1:
        n_samples = st.slider("Number of samples", 100, 20_000, 2_000, step=100)
        seed = st.number_input("Random seed", value=42, step=1)

    pi_est, x, y, inside = estimate_pi(n_samples, seed=int(seed))

    with col2:
        error = abs(pi_est - np.pi)
        c1, c2, c3 = st.columns(3)
        c1.metric("π estimate", f"{pi_est:.5f}")
        c2.metric("True π", f"{np.pi:.5f}")
        c3.metric("Absolute error", f"{error:.5f}")

    col_a, col_b = st.columns(2)

    # Scatter plot
    with col_a:
        st.subheader("Random points")
        fig = go.Figure()
        # Points inside
        fig.add_trace(go.Scatter(
            x=x[inside], y=y[inside], mode="markers",
            marker=dict(color="#4CAF50", size=3, opacity=0.6),
            name="Inside (x²+y²≤1)",
        ))
        # Points outside
        fig.add_trace(go.Scatter(
            x=x[~inside], y=y[~inside], mode="markers",
            marker=dict(color="#f44336", size=3, opacity=0.6),
            name="Outside",
        ))
        # Quarter-circle arc
        theta = np.linspace(0, np.pi / 2, 300)
        fig.add_trace(go.Scatter(
            x=np.cos(theta), y=np.sin(theta),
            mode="lines", line=dict(color="white", width=2),
            name="Quarter-circle", showlegend=False,
        ))
        fig.update_layout(
            template="plotly_dark",
            xaxis=dict(range=[0, 1], title="x", scaleanchor="y"),
            yaxis=dict(range=[0, 1], title="y"),
            legend=dict(x=0.01, y=0.99),
            margin=dict(t=20, b=40),
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Convergence plot
    with col_b:
        st.subheader("Convergence to π")
        ns, estimates = pi_convergence(max_samples=n_samples, seed=int(seed))

        fig2 = go.Figure()
        fig2.add_hline(y=np.pi, line_dash="dash", line_color="yellow",
                       annotation_text="True π", annotation_position="right")
        fig2.add_trace(go.Scatter(
            x=ns, y=estimates, mode="lines",
            line=dict(color="#2196F3", width=2),
            name="MC estimate",
        ))
        # Confidence band: ±2σ = ±2/√N * 4 * √(π/4 * (1-π/4)) ≈ ±2*1.64/√N
        ci = 2 * 1.64 / np.sqrt(ns)
        fig2.add_trace(go.Scatter(
            x=np.concatenate([ns, ns[::-1]]),
            y=np.concatenate([np.pi + ci, (np.pi - ci)[::-1]]),
            fill="toself", fillcolor="rgba(33,150,243,0.15)",
            line=dict(color="rgba(0,0,0,0)"), name="95% CI",
        ))
        fig2.update_layout(
            template="plotly_dark",
            xaxis=dict(type="log", title="Samples (N)"),
            yaxis=dict(title="π estimate"),
            legend=dict(x=0.01, y=0.99),
            margin=dict(t=20, b=40),
            height=400,
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.info(f"With {n_samples:,} samples, error = **{error:.5f}** "
            f"(theory predicts ≈ {1.64/np.sqrt(n_samples):.5f} at 95% CI)")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Quantum MC π Estimation
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🌀 Quantum MC — π Estimation":
    st.title("Quantum Monte Carlo: Estimating π via QAE")

    st.markdown("""
Same problem as Page 1 — but solved with **Quantum Amplitude Estimation**.

**Algorithm:**
1. **Superposition** — apply Hadamard gates to create a uniform superposition over all
   **2ⁿ × 2ⁿ** grid points simultaneously (each basis state |i,j⟩ represents one point)
2. **Oracle** — mark states inside the quarter circle (x²+y²≤1) by flipping an ancilla qubit
3. **IAE** — estimate the amplitude of marked states → P(inside) ≈ π/4 → **π = 4 × P(inside)**

$$\\pi \\approx 4 \\cdot \\hat{a}, \\quad \\hat{a} = \\text{QAE}\\bigl(\\Pr[x^2+y^2 \\le 1]\\bigr)$$

Error shrinks as **O(1/N)** oracle queries vs classical **O(1/√N)** samples.
""")

    with st.sidebar:
        st.subheader("QAE Parameters")
        n_qubits_pi = st.slider(
            "Qubits per axis", 2, 4, 3,
            help="Grid: 2ⁿ×2ⁿ points. n=2→4×4=16 pts, n=3→8×8=64 pts, n=4→16×16=256 pts",
            key="pi_nq",
        )
        epsilon_pi = st.select_slider(
            "Target error ε", [0.1, 0.05, 0.02, 0.01], value=0.05, key="pi_eps"
        )

    N_pi = 2 ** n_qubits_pi
    good_count = sum(
        1 for i in range(N_pi) for j in range(N_pi)
        if ((i + 0.5) / N_pi) ** 2 + ((j + 0.5) / N_pi) ** 2 <= 1.0
    )
    grid_approx = 4 * good_count / (N_pi * N_pi)

    st.info(
        f"Grid: **{N_pi}×{N_pi}** = {N_pi*N_pi} points | "
        f"Grid-count π ≈ **{grid_approx:.4f}** | Target ε = **{epsilon_pi}**"
    )

    run_pi = st.button("▶ Run QAE for π", type="primary", disabled=not QISKIT_AVAILABLE)

    if not QISKIT_AVAILABLE:
        st.warning(f"Qiskit not installed ({QISKIT_ERR}).")
    else:
        cache_key = f"pi_qae_{n_qubits_pi}_{epsilon_pi}"
        if run_pi or cache_key not in st.session_state:
            with st.spinner(f"Running QAE on {N_pi}×{N_pi} grid…"):
                pi_res = quantum_pi_estimate(
                    num_qubits_per_axis=n_qubits_pi,
                    epsilon=epsilon_pi,
                )
            st.session_state[cache_key] = pi_res

        pi_res = st.session_state.get(cache_key)

        if pi_res and pi_res.success:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("QAE π estimate", f"{pi_res.pi_estimate:.5f}")
            m2.metric("True π", f"{np.pi:.5f}")
            m3.metric("Grid-count π", f"{pi_res.grid_pi_approx:.5f}")
            m4.metric("Oracle queries", f"{pi_res.num_oracle_queries:,}")

            qae_err = abs(pi_res.pi_estimate - np.pi)
            classical_needed = int((1.96 / qae_err) ** 2) if qae_err > 1e-9 else 0

            st.success(
                f"QAE error vs true π: **{qae_err:.5f}**  |  "
                f"Classical MC would need ≈ **{classical_needed:,} samples** for same accuracy"
            )

            if pi_res.circuit_depth:
                ci1, ci2 = st.columns(2)
                ci1.metric("Circuit qubits", pi_res.circuit_qubits)
                ci2.metric("Circuit depth", pi_res.circuit_depth)

            # Visualise the grid
            st.subheader("Grid oracle — which points are marked?")
            xs_in, ys_in, xs_out, ys_out = [], [], [], []
            for i in range(N_pi):
                for j in range(N_pi):
                    x = (i + 0.5) / N_pi
                    y = (j + 0.5) / N_pi
                    if x**2 + y**2 <= 1.0:
                        xs_in.append(x); ys_in.append(y)
                    else:
                        xs_out.append(x); ys_out.append(y)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=xs_in, y=ys_in, mode="markers",
                marker=dict(color="#4CAF50", size=12, symbol="square"),
                name="Inside (oracle = |1⟩)",
            ))
            fig.add_trace(go.Scatter(
                x=xs_out, y=ys_out, mode="markers",
                marker=dict(color="#f44336", size=12, symbol="square"),
                name="Outside (oracle = |0⟩)",
            ))
            theta = np.linspace(0, np.pi / 2, 300)
            fig.add_trace(go.Scatter(
                x=np.cos(theta), y=np.sin(theta),
                mode="lines", line=dict(color="white", width=2),
                showlegend=False,
            ))
            fig.update_layout(
                template="plotly_dark",
                xaxis=dict(range=[0, 1], title="x", scaleanchor="y"),
                yaxis=dict(range=[0, 1], title="y"),
                height=420, margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

        elif pi_res and not pi_res.success:
            st.error(f"QAE failed: {pi_res.error}")

    st.subheader("Classical vs Quantum approach")
    st.markdown("""
| | Classical MC | Quantum QAE |
|---|---|---|
| Samples / queries for ε accuracy | O(1/ε²) | O(1/ε) |
| Randomness | Random points | Quantum superposition |
| Grid resolution | Continuous | Discretised to 2ⁿ×2ⁿ |
| Accuracy limit | Statistical noise | Grid discretisation error |

The **QAE error has two sources**: (1) IAE statistical error ≤ ε, and (2) grid discretisation
bias (the difference between grid-count π and true π). Finer grids (larger n) reduce the bias
but increase circuit depth.
""")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Classical MC Option Pricing
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Classical MC — Option Pricing":
    with st.sidebar:
        st.subheader("Option Parameters")
        eu_opt_type = st.radio("Option type", ["Call", "Put"], horizontal=True, key="eu_ot")
        S0    = st.slider("Spot price S₀",     50.0, 200.0, 100.0, 1.0,   key="eu_s0")
        K     = st.slider("Strike K",          50.0, 200.0, 105.0, 1.0,   key="eu_k")
        r     = st.slider("Risk-free rate r",  0.0,  0.15,  0.05, 0.005,  format="%.3f", key="eu_r")
        sigma = st.slider("Volatility σ",      0.05, 0.80,  0.20, 0.01,   format="%.2f", key="eu_sig")
        T     = st.slider("Expiry T (years)",  0.1,  3.0,   1.0,  0.1,    key="eu_T")
        n_paths = st.select_slider(
            "MC paths", options=[1_000, 5_000, 10_000, 50_000, 100_000], value=10_000, key="eu_np"
        )

    _ot = eu_opt_type.lower()
    _payoff_formula = (r"$$C_0 = e^{-rT}\,\mathbb{E}[\max(S_T - K,\,0)]$$"
                       if _ot == "call" else
                       r"$$P_0 = e^{-rT}\,\mathbb{E}[\max(K - S_T,\,0)]$$")

    st.title(f"Classical Monte Carlo: European {eu_opt_type} Option")
    st.markdown(f"""
Price a European {_ot} using **Geometric Brownian Motion** (GBM) simulation.

$$S_T = S_0 \\exp\\!\\left[(r - \\tfrac{{\\sigma^2}}{{2}})T + \\sigma\\sqrt{{T}}\\,Z\\right], \\quad Z \\sim \\mathcal{{N}}(0,1)$$

{_payoff_formula}
""")

    @st.cache_data
    def _run_mc(S0, K, r, sigma, T, n_paths, ot):
        price, se, ST, payoffs = price_european_mc(S0, K, r, sigma, T, n_paths, option_type=ot)
        bs = black_scholes_call(S0, K, r, sigma, T) if ot == "call" else black_scholes_put(S0, K, r, sigma, T)
        paths = simulate_gbm_paths(S0, r, sigma, T, n_paths=min(200, n_paths), n_steps=100)
        return price, se, ST, payoffs, bs, paths

    price, se, ST, payoffs, bs_price, paths = _run_mc(S0, K, r, sigma, T, n_paths, _ot)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MC Price", f"${price:.4f}")
    m2.metric(f"Black-Scholes ({eu_opt_type})", f"${bs_price:.4f}")
    m3.metric("Std Error", f"${se:.4f}")
    m4.metric("95% CI", f"[${price-1.96*se:.3f}, ${price+1.96*se:.3f}]")

    tab1, tab2, tab3 = st.tabs(["Price Paths", "Terminal Distribution", "Payoff Distribution"])

    with tab1:
        fig = go.Figure()
        t_grid = np.linspace(0, T, paths.shape[1])
        for i in range(min(50, paths.shape[0])):
            fig.add_trace(go.Scatter(
                x=t_grid, y=paths[i], mode="lines",
                line=dict(color="rgba(33,150,243,0.25)", width=1),
                showlegend=False,
            ))
        fig.add_hline(y=K, line_dash="dash", line_color="orange",
                      annotation_text=f"Strike K={K}", annotation_position="right")
        fig.add_hline(y=S0, line_dash="dot", line_color="grey",
                      annotation_text=f"S₀={S0}", annotation_position="right")
        fig.update_layout(
            template="plotly_dark", height=400,
            xaxis_title="Time (years)", yaxis_title="Stock price",
            margin=dict(t=20, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        _itm_label = f"S_T > K={K}" if _ot == "call" else f"S_T < K={K}"
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=ST, nbinsx=80, name="Simulated S_T",
            marker_color="#2196F3", opacity=0.7,
        ))
        fig.add_vline(x=K, line_dash="dash", line_color="orange",
                      annotation_text=f"Strike K={K}")
        fig.update_layout(
            template="plotly_dark", height=380,
            xaxis_title="S_T", yaxis_title="Count",
            margin=dict(t=20, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        itm = payoffs[payoffs > 0]
        fig = make_subplots(rows=1, cols=2, subplot_titles=["All payoffs", "In-the-money only"])
        fig.add_trace(go.Histogram(x=payoffs, nbinsx=60,
                                   marker_color="#4CAF50", opacity=0.7, name="Payoff"), row=1, col=1)
        fig.add_trace(go.Histogram(x=itm, nbinsx=60,
                                   marker_color="#FF9800", opacity=0.7, name="ITM payoff"), row=1, col=2)
        fig.update_layout(template="plotly_dark", height=360,
                          showlegend=False, margin=dict(t=40, b=40))
        st.plotly_chart(fig, use_container_width=True)
        itm_pct = 100 * len(itm) / len(payoffs)
        _itm_cond = f"S_T > K = {K}" if _ot == "call" else f"S_T < K = {K}"
        st.caption(f"{itm_pct:.1f}% of paths finish in-the-money ({_itm_cond})")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Quantum MC Option Pricing
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Quantum MC — Option Pricing":
    with st.sidebar:
        st.subheader("Option Parameters")
        qeu_opt_type = st.radio("Option type", ["Call", "Put"], horizontal=True, key="qeu_ot")
        S0q    = st.slider("Spot price S₀",    50.0, 200.0, 100.0, 1.0,   key="qs0")
        Kq     = st.slider("Strike K",          50.0, 200.0, 105.0, 1.0,   key="qk")
        rq     = st.slider("Risk-free rate r",  0.0,  0.15,  0.05,  0.005, key="qr",  format="%.3f")
        sigmaq = st.slider("Volatility σ",      0.05, 0.80,  0.20,  0.01,  key="qsig",format="%.2f")
        Tq     = st.slider("Expiry T (years)",  0.1,  3.0,   1.0,  0.1,    key="qt")
        st.subheader("QAE Parameters")
        n_qubits = st.slider("Uncertainty qubits", 2, 5, 3,
                             help="2ⁿ discretised price levels (3→8, 4→16, 5→32)", key="qeu_nq")
        epsilon  = st.select_slider("Target error ε", [0.05, 0.02, 0.01, 0.005], value=0.02, key="qeu_eps")

    _qot = qeu_opt_type.lower()
    st.title(f"Quantum Monte Carlo: European {qeu_opt_type} via QAE")

    _put_note = ""
    if _qot == "put":
        _put_note = (
            "> **Put pricing method:** QAE prices the call, then applies exact **put-call parity**  \n"
            "> P = C − S₀ + K·e^{−rT}.  The same oracle queries are used; confidence interval shifts rigidly.\n\n"
        )

    st.markdown(f"""
**Quantum Amplitude Estimation (QAE)** encodes the option payoff expectation as a quantum
amplitude and estimates it with **quadratic fewer queries** than classical MC.

**Algorithm sketch:**
1. **State loading** — `LogNormalDistribution` circuit encodes p(Sᵢ) into amplitudes:
   $|\\psi\\rangle = \\sum_i \\sqrt{{p_i}}\\,|i\\rangle$
2. **Payoff oracle** — `EuropeanCallExpectedValue` rotates an ancilla qubit:
   $|\\psi\\rangle|0\\rangle \\xrightarrow{{\\mathcal{{F}}}} \\sum_i \\sqrt{{p_i}}|i\\rangle\\bigl(\\sqrt{{1-f_i}}|0\\rangle + \\sqrt{{f_i}}|1\\rangle\\bigr)$
3. **IAE** — Iterative Amplitude Estimation achieves error **ε** in **O(1/ε)** shots vs classical **O(1/ε²)**.

{_put_note}""")

    bs_ref = (black_scholes_call(S0q, Kq, rq, sigmaq, Tq) if _qot == "call"
              else black_scholes_put(S0q, Kq, rq, sigmaq, Tq))

    col_info, col_run = st.columns([3, 1])
    with col_info:
        st.info(f"Black-Scholes {qeu_opt_type} reference: **${bs_ref:.4f}**  |  "
                f"Using **{2**n_qubits}** discrete price levels  |  "
                f"Target precision: **ε = {epsilon}**")
    with col_run:
        run_qae = st.button("▶ Run QAE", type="primary", disabled=not QISKIT_AVAILABLE)

    qae_cache_key = f"qae_result_{_qot}_{S0q}_{Kq}_{rq}_{sigmaq}_{Tq}_{n_qubits}_{epsilon}"

    if not QISKIT_AVAILABLE:
        st.warning(f"Qiskit packages not installed ({QISKIT_ERR}). "
                   "Install them to run the actual quantum simulation.")
        st.markdown("### What you would see")
        st.markdown(f"""
- Quantum circuit diagram (LogNormalDistribution ∘ European{qeu_opt_type}ExpectedValue)
- IAE convergence: estimated price narrowing toward Black-Scholes with each Grover iteration
- Confidence interval shrinking as **O(1/oracle_queries)** instead of O(1/√N)
- Number of oracle queries typically **10–50×** fewer than classical MC for the same accuracy
""")
    else:
        if run_qae or qae_cache_key not in st.session_state:
            with st.spinner(f"Running QAE for European {qeu_opt_type} on Aer simulator…"):
                result = quantum_option_price(
                    S0q, Kq, rq, sigmaq, Tq,
                    num_uncertainty_qubits=n_qubits,
                    epsilon=epsilon,
                    option_type=_qot,
                )
            st.session_state[qae_cache_key] = result

        result = st.session_state.get(qae_cache_key)

        if result and result.success:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"QAE {qeu_opt_type} Price", f"${result.price:.4f}")
            m2.metric(f"Black-Scholes ({qeu_opt_type})", f"${bs_ref:.4f}")
            m3.metric("Oracle queries", f"{result.num_oracle_queries:,}")
            m4.metric("95% CI", f"[${result.conf_int[0]:.3f}, ${result.conf_int[1]:.3f}]")

            error_q = abs(result.price - bs_ref)
            classical_equiv = int((1.96 / error_q) ** 2) if error_q > 1e-9 else 0

            st.success(
                f"QAE error vs Black-Scholes: **${error_q:.4f}**  |  "
                f"Classical MC would need ≈ **{classical_equiv:,} paths** for the same accuracy"
            )

            if result.circuit_qubits:
                ci1, ci2 = st.columns(2)
                ci1.metric("Circuit qubits", result.circuit_qubits)
                ci2.metric("Circuit depth", result.circuit_depth)

            if result.circuit_diagram:
                with st.expander("Quantum circuit (text diagram)"):
                    st.code(result.circuit_diagram, language=None)

        elif result and not result.success:
            st.error(f"QAE failed: {result.error}")

    # Architecture diagram (always show)
    st.subheader("Circuit Architecture")
    st.markdown("""
```
┌─────────────────────────────────────────────────────┐
│                Quantum Option Pricer                 │
│                                                      │
│  ┌──────────────────┐   ┌────────────────────────┐  │
│  │  LogNormal       │   │ EuropeanCallExpected   │  │
│  │  Distribution    │──▶│ Value (Payoff Oracle)  │  │
│  │  (n qubits)      │   │ (n+1 qubits)           │  │
│  └──────────────────┘   └────────────────────────┘  │
│         ↓                           ↓                │
│  Encodes S_T ~ LN(μ,σ²)   Ancilla rotated by f(S_T) │
│  as quantum amplitudes     ∝ max(S_T - K, 0)        │
│                                                      │
│  ┌──────────────────────────────────────────────┐   │
│  │  Iterative Amplitude Estimation (IAE)         │   │
│  │  Grover iterations: amplitude → option price  │   │
│  └──────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
```
""")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Classical MC American Options (LSM)
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Classical MC — American Options":
    with st.sidebar:
        st.subheader("Option Parameters")
        am_opt_type = st.radio("Option type", ["Put", "Call"], horizontal=True, key="am_ot")
        am_S0    = st.slider("Spot S₀",           50.0, 200.0, 100.0, 1.0,   key="am_s0")
        am_K     = st.slider("Strike K",           50.0, 200.0, 105.0, 1.0,   key="am_k")
        am_r     = st.slider("Risk-free rate r",   0.0,  0.15,  0.05,  0.005, key="am_r", format="%.3f")
        am_sigma = st.slider("Volatility σ",       0.05, 0.80,  0.20,  0.01,  key="am_sig", format="%.2f")
        am_T     = st.slider("Expiry T (years)",   0.25, 3.0,   1.0,   0.25,  key="am_T")
        am_paths = st.select_slider(
            "MC paths", options=[5_000, 10_000, 50_000, 100_000], value=10_000, key="am_paths"
        )
        am_steps = st.select_slider(
            "Time steps", options=[20, 50, 100, 200], value=50, key="am_steps"
        )

    _am_ot = am_opt_type.lower()
    _is_call = _am_ot == "call"
    _exercise_expr = r"\max(S_t - K,\, 0)" if _is_call else r"\max(K - S_t,\, 0)"
    _eu_bs_fn = black_scholes_call if _is_call else black_scholes_put

    st.title(f"Classical MC: American {am_opt_type} via Least-Squares Monte Carlo")

    _call_note = ""
    if _is_call:
        _call_note = (
            "> **Note:** For a non-dividend-paying stock, it is **never optimal to exercise an American "
            "call early** (Merton 1973) — so the American call = European call and the early-exercise "
            "premium is zero. LSM with polynomial basis functions may show small spurious early-exercise "
            "due to regression extrapolation; any deviation from the Black-Scholes call is MC noise.\n\n"
        )

    st.markdown(f"""
**Longstaff-Schwartz (LSM)** prices American options by working *backward* through simulated paths.

At each exercise date, for in-the-money paths we regress discounted future cashflows on
polynomial basis functions of the current stock price to estimate the **continuation value**
$C(S_t)$. The holder exercises when:

$$\\text{{exercise value}} = {_exercise_expr} > \\hat{{C}}(S_t) = \\beta_0 + \\beta_1 S_t + \\beta_2 S_t^2$$

{_call_note}Early-exercise premium = American price − European {_am_ot} price (always ≥ 0).
""")

    @st.cache_data
    def _run_lsm(S0, K, r, sigma, T, n_paths, n_steps, ot):
        price, se, paths, ex_step = price_american_lsm(S0, K, r, sigma, T, n_paths, n_steps, option_type=ot)
        eu_price = (black_scholes_call(S0, K, r, sigma, T) if ot == "call"
                    else black_scholes_put(S0, K, r, sigma, T))
        return price, se, paths, ex_step, eu_price

    price, se, paths, ex_step, eu_price = _run_lsm(
        am_S0, am_K, am_r, am_sigma, am_T, am_paths, am_steps, _am_ot
    )
    premium = price - eu_price
    dt = am_T / am_steps

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"American {am_opt_type} (LSM)", f"${price:.4f}")
    m2.metric(f"European {am_opt_type} (BS)", f"${eu_price:.4f}")
    m3.metric("Early-exercise premium", f"${premium:.4f}")
    m4.metric("Std error", f"${se:.4f}")

    tab1, tab2, tab3 = st.tabs(["Price Paths & Exercise", "Exercise Boundary", "Regression Detail"])

    with tab1:
        st.subheader("GBM paths coloured by exercise timing")
        t_grid = np.linspace(0, am_T, paths.shape[1])
        n_show = min(200, paths.shape[0])

        fig = go.Figure()
        for i in range(n_show):
            color_val = ex_step[i] / am_steps
            r_c = int(244 * color_val)
            g_c = int(67 + (150 - 67) * (1 - color_val))
            color = f"rgba({r_c},{g_c},54,0.35)"
            fig.add_trace(go.Scatter(
                x=t_grid, y=paths[i], mode="lines",
                line=dict(color=color, width=0.8),
                showlegend=False,
            ))
        fig.add_hline(y=am_K, line_dash="dash", line_color="orange",
                      annotation_text=f"Strike K={am_K}")
        fig.update_layout(
            template="plotly_dark", height=420,
            xaxis_title="Time (years)", yaxis_title="Stock price",
            margin=dict(t=20, b=40),
            title="Green→early exercise  |  Red→exercise at maturity",
        )
        st.plotly_chart(fig, use_container_width=True)

        ex_count = np.sum(ex_step < am_steps)
        st.caption(
            f"{ex_count:,} of {am_paths:,} paths ({100*ex_count/am_paths:.1f}%) exercise early. "
            f"Remaining {am_paths-ex_count:,} paths hold to maturity."
        )

    with tab2:
        st.subheader("Exercise boundary: critical stock price vs time")
        boundary_t, boundary_s = [], []
        for t_idx in range(1, am_steps):
            exercised_here = (ex_step == t_idx)
            if np.any(exercised_here):
                boundary_t.append(t_idx * dt)
                # For put: highest S exercised = boundary. For call: lowest S exercised.
                s_vals = paths[exercised_here, t_idx]
                boundary_s.append(float(s_vals.max() if _is_call else s_vals.max()))

        if boundary_t:
            _bnd_label = "Lowest S*(t) — exercise call above" if _is_call else "Highest S*(t) — exercise put below"
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=boundary_t, y=boundary_s, mode="lines+markers",
                line=dict(color="#FF9800", width=2),
                marker=dict(size=5),
                name="Exercise boundary S*(t)",
            ))
            fig2.add_hline(y=am_K, line_dash="dash", line_color="white",
                           annotation_text=f"Strike K={am_K}")
            fig2.update_layout(
                template="plotly_dark", height=380,
                xaxis_title="Time (years)", yaxis_title="Critical stock price S*(t)",
                margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig2, use_container_width=True)
            _exer_note = ("Above S*(t): exercise call.  Below S*(t): hold." if _is_call
                          else "Below S*(t): exercise put.  Above S*(t): hold.")
            st.info(_exer_note)
        else:
            st.info(f"No early exercise detected — American {_am_ot} = European {_am_ot} for these parameters.")

    with tab3:
        st.subheader("LSM regression at a single time step")
        t_show = st.slider("Time step to inspect", 1, am_steps - 1, am_steps // 2, key="am_tshow")
        S_t = paths[:, t_show]
        itm_mask = (S_t > am_K) if _is_call else (S_t < am_K)
        if np.sum(itm_mask) > 10:
            S_itm = S_t[itm_mask]
            df_step = np.exp(-am_r * dt)
            terminal = (np.maximum(paths[itm_mask, -1] - am_K, 0.0) if _is_call
                        else np.maximum(am_K - paths[itm_mask, -1], 0.0))
            disc_cf = terminal * df_step ** (am_steps - t_show)

            S_plot = np.linspace(S_itm.min(), S_itm.max(), 200)
            X_fit = np.column_stack([np.ones(len(S_itm)), S_itm, S_itm**2])
            coeffs, _, _, _ = np.linalg.lstsq(X_fit, disc_cf, rcond=None)
            cont_line = coeffs[0] + coeffs[1] * S_plot + coeffs[2] * S_plot**2
            exercise_line = (np.maximum(S_plot - am_K, 0.0) if _is_call
                             else np.maximum(am_K - S_plot, 0.0))
            _ex_label = "Immediate exercise S−K" if _is_call else "Immediate exercise K−S"

            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(
                x=S_itm, y=disc_cf, mode="markers",
                marker=dict(color="rgba(33,150,243,0.4)", size=4),
                name="Discounted future cashflows",
            ))
            fig3.add_trace(go.Scatter(
                x=S_plot, y=cont_line, mode="lines",
                line=dict(color="#4CAF50", width=2.5),
                name="Fitted continuation C(S)",
            ))
            fig3.add_trace(go.Scatter(
                x=S_plot, y=exercise_line, mode="lines",
                line=dict(color="#FF9800", width=2.5, dash="dash"),
                name=_ex_label,
            ))
            fig3.update_layout(
                template="plotly_dark", height=380,
                xaxis_title="S_t", yaxis_title="Value",
                margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig3, use_container_width=True)
            st.caption(
                f"At t={t_show*dt:.2f}y — {np.sum(itm_mask):,} ITM paths. "
                "Exercise where orange line (payoff) is above green line (continuation)."
            )
        else:
            st.info("Too few ITM paths at this time step.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — Quantum MC American Options
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚛ Quantum MC — American Options":
    with st.sidebar:
        st.subheader("Option Parameters")
        qa_opt_type = st.radio("Option type", ["Put", "Call"], horizontal=True, key="qa_ot")
        qa_S0    = st.slider("Spot S₀",          50.0, 200.0, 100.0, 1.0,   key="qa_s0")
        qa_K     = st.slider("Strike K",          50.0, 200.0, 105.0, 1.0,   key="qa_k")
        qa_r     = st.slider("Risk-free rate r",  0.0,  0.15,  0.05,  0.005, key="qa_r", format="%.3f")
        qa_sigma = st.slider("Volatility σ",      0.05, 0.80,  0.20,  0.01,  key="qa_sig", format="%.2f")
        qa_T     = st.slider("Expiry T (years)",  0.25, 2.0,   1.0,   0.25,  key="qa_T")
        st.subheader("QAE Parameters")
        qa_nq    = st.slider("Price grid qubits n", 2, 4, 2,
                             help="N=2ⁿ price levels. n=2→4, n=3→8, n=4→16. Larger = slower.",
                             key="qa_nq")
        qa_steps = st.select_slider(
            "Exercise dates (Bermuda steps)",
            options=[3, 5, 7], value=3, key="qa_steps",
        )
        qa_eps   = st.select_slider(
            "QAE target ε (amplitude)", [0.1, 0.05, 0.02], value=0.05, key="qa_eps"
        )

    _qa_ot = qa_opt_type.lower()
    _qa_is_call = _qa_ot == "call"
    _qa_payoff_expr = r"max(S − K, 0)" if _qa_is_call else r"max(K − s, 0)"

    st.title(f"Quantum MC: American {qa_opt_type} via QAE Backward Induction")

    _qa_call_note = ""
    if _qa_is_call:
        _qa_call_note = (
            "> **American call on non-dividend stock:** Early exercise is never optimal "
            "(Merton 1973), so the quantum backward induction will find no early-exercise "
            "boundary and price = European call via QAE (put-call parity).\n\n"
        )

    st.markdown(f"""
**Can quantum computing price American options?**  Yes — with a quadratic speedup in
the sample complexity of each conditional expectation.

**Algorithm (quantum backward induction):**
1. Discretise the stock price into **N = 2ⁿ** levels on a fixed grid.
2. At expiry: V(s) = {_qa_payoff_expr}  *(classical, exact)*
3. At each backward step t = T−dt, T−2dt, …, dt: for every grid node sᵢ,

$$\\hat{{C}}(s_i,t) = e^{{-r\\,\\delta t}}\\cdot \\underbrace{{\\text{{QAE}}\\!\\left(\\mathbb{{E}}\\left[V(S_{{t+\\delta t}}) \\mid S_t = s_i\\right]\\right)}}_{{\\text{{quadratic speedup here}}}}$$

4. Exercise rule: V(sᵢ, t) = max({_qa_payoff_expr},  Ĉ(sᵢ, t))
5. At t = 0: one final QAE from the known S₀.

{_qa_call_note}**Speedup:** O(N · n_steps / ε)  query complexity vs O(N · n_steps / ε²) classical samples.
""")

    N_q = 2 ** qa_nq
    n_qae_calls = N_q * qa_steps + 1
    eu_bs_ref = (black_scholes_call(qa_S0, qa_K, qa_r, qa_sigma, qa_T) if _qa_is_call
                 else black_scholes_put(qa_S0, qa_K, qa_r, qa_sigma, qa_T))
    lsm_ref, _, _, _ = price_american_lsm(
        qa_S0, qa_K, qa_r, qa_sigma, qa_T, n_paths=20_000, n_steps=50, option_type=_qa_ot
    )

    st.info(
        f"Grid: **{N_q}** price levels  |  "
        f"**{qa_steps}** exercise dates  |  "
        f"**{n_qae_calls}** QAE calls total  |  "
        f"European {_qa_ot} (BS): **${eu_bs_ref:.3f}**  |  "
        f"Classical LSM reference: **${lsm_ref:.3f}**"
    )

    if not QISKIT_AVAILABLE:
        st.warning(f"Qiskit not installed ({QISKIT_ERR}). Install to run the quantum simulation.")
        st.markdown(f"""
**What you would see if Qiskit were installed:**
- QAE-estimated American {_qa_ot} price alongside the classical LSM reference
- Exercise boundary recovered from quantum backward induction
- Total oracle queries vs equivalent classical paths
- Circuit diagram for the value oracle at one grid node
""")
    else:
        cache_key = f"qam_{_qa_ot}_{qa_S0}_{qa_K}_{qa_r}_{qa_sigma}_{qa_T}_{qa_nq}_{qa_steps}_{qa_eps}"
        run_qam = st.button("▶ Run Quantum Backward Induction", type="primary")

        if run_qam or cache_key not in st.session_state:
            prog = st.progress(0, text=f"Running {n_qae_calls} QAE calls…")
            with st.spinner("Quantum backward induction in progress…"):
                result = quantum_american_put_price(
                    qa_S0, qa_K, qa_r, qa_sigma, qa_T,
                    n_steps=qa_steps,
                    num_uncertainty_qubits=qa_nq,
                    epsilon=qa_eps,
                    option_type=_qa_ot,
                )
            prog.empty()
            st.session_state[cache_key] = result

        result = st.session_state.get(cache_key)

        if result and result.success:
            premium_q = result.price - eu_bs_ref

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"QAE American {qa_opt_type}", f"${result.price:.4f}")
            m2.metric("Classical LSM", f"${lsm_ref:.4f}")
            m3.metric("Early-ex premium", f"${premium_q:.4f}")
            m4.metric("Oracle queries", f"{result.num_oracle_queries:,}")

            st.success(
                f"QAE vs LSM: **${abs(result.price - lsm_ref):.4f}** difference  |  "
                f"Oracle queries: **{result.num_oracle_queries:,}**  |  "
                f"Equivalent classical paths for same ε: ≈ **{int(result.num_oracle_queries/qa_eps):,}**"
            )

            if result.circuit_depth:
                ci1, ci2 = st.columns(2)
                ci1.metric("Circuit qubits (per node)", result.circuit_qubits)
                ci2.metric("Circuit depth (per node)", result.circuit_depth)

            if result.exercise_boundary:
                st.subheader("Exercise boundary from quantum backward induction")
                t_eb = [tb for tb, _ in result.exercise_boundary]
                s_eb = [sb for _, sb in result.exercise_boundary]
                _eb_note = ("Highest S*(t) — exercise put below" if not _qa_is_call
                            else "Lowest S*(t) — exercise call above")
                fig_eb = go.Figure()
                fig_eb.add_trace(go.Scatter(
                    x=t_eb, y=s_eb, mode="lines+markers",
                    line=dict(color="#FF9800", width=2.5),
                    marker=dict(size=8, symbol="circle"),
                    name=f"Critical S*(t) — QAE {qa_opt_type}",
                ))
                fig_eb.add_hline(y=qa_K, line_dash="dash", line_color="white",
                                 annotation_text=f"Strike K={qa_K}")
                fig_eb.update_layout(
                    template="plotly_dark", height=360,
                    xaxis_title="Time (years)", yaxis_title="Critical stock price S*(t)",
                    margin=dict(t=20, b=40),
                )
                st.plotly_chart(fig_eb, use_container_width=True)
                st.caption(
                    f"Each orange point is the critical price node from quantum backward "
                    f"induction at that date. ({_eb_note}.)"
                )
            else:
                st.info(f"No early exercise detected — American {_qa_ot} = European {_qa_ot} for these parameters.")

        elif result and not result.success:
            st.error(f"Quantum pricing failed:\n\n```\n{result.error}\n```")

    st.subheader("Algorithm comparison")
    st.markdown(f"""
| | Classical LSM | Quantum Backward Induction |
|---|---|---|
| Path / state count | N paths | N = 2ⁿ grid nodes |
| Expectation method | OLS regression | QAE (IAE on Aer) |
| Error ε per E[·] | O(1/√paths) | O(1/oracle_queries) |
| Total complexity | O(N·steps/ε²) | **O(N·steps/ε)** |
| Circuit depth | — | O(N) per node |
| NISQ-ready? | ✓ classical | ✗ needs fault-tolerant QAE |

**Discretisation note:** the grid has {N_q} nodes — coarser than LSM's {20_000:,} paths.
Increase n to improve accuracy; each extra qubit doubles the grid but adds circuit depth.

> **Reference:** Stamatopoulos et al. (2020); Woerner & Egger (2019);
> Montanaro (2015) *"Quantum speedup of Monte Carlo methods"*.
""")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 7 — Classical vs Quantum Speedup
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚡ Classical vs Quantum: Speedup":
    st.title("Classical MC vs Quantum MC: The Speedup")

    st.markdown("""
## Why does quantum help?

| Method | Error ε requires… | Speedup |
|--------|-------------------|---------|
| Classical MC | **O(1/ε²)** samples | baseline |
| Quantum QAE | **O(1/ε)** oracle queries | **quadratic ✓** |

This is provably optimal for quantum amplitude estimation (Brassard et al., 2002).
""")

    n_q, classical_err, quantum_err = qae_convergence_comparison(max_queries=1000, steps=50)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=n_q, y=classical_err, mode="lines",
        name="Classical MC  (∝ 1/√N)",
        line=dict(color="#f44336", width=2.5),
    ))
    fig.add_trace(go.Scatter(
        x=n_q, y=quantum_err, mode="lines",
        name="Quantum QAE  (∝ 1/N)",
        line=dict(color="#4CAF50", width=2.5),
    ))
    # Crossover annotation
    crossover_n = n_q[np.argmin(np.abs(classical_err - 2 * quantum_err))]
    fig.add_vline(x=crossover_n, line_dash="dot", line_color="grey",
                  annotation_text="Quantum wins here", annotation_position="top right")
    fig.update_layout(
        template="plotly_dark",
        xaxis=dict(type="log", title="Number of queries / shots (N)"),
        yaxis=dict(type="log", title="Relative error (normalised)"),
        height=420,
        legend=dict(x=0.01, y=0.15),
        margin=dict(t=30, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
## Accuracy needed → resource comparison

Below: how many **classical shots** (blue) vs **quantum oracle queries** (green) achieve a given ε.
""")

    epsilons = np.logspace(-1, -3, 60)
    classical_n = (1 / epsilons) ** 2
    quantum_n   = 1 / epsilons

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=epsilons, y=classical_n, mode="lines",
        name="Classical MC shots", line=dict(color="#f44336", width=2),
    ))
    fig2.add_trace(go.Scatter(
        x=epsilons, y=quantum_n, mode="lines",
        name="Quantum oracle queries", line=dict(color="#4CAF50", width=2),
    ))
    fig2.add_trace(go.Scatter(
        x=epsilons, y=quantum_n,
        fill="tonexty", fillcolor="rgba(76,175,80,0.15)",
        line=dict(color="rgba(0,0,0,0)"), showlegend=False,
        name="Quantum savings",
    ))
    fig2.update_layout(
        template="plotly_dark",
        xaxis=dict(type="log", autorange="reversed", title="Target error ε"),
        yaxis=dict(type="log", title="Resources required"),
        height=400,
        legend=dict(x=0.6, y=0.15),
        margin=dict(t=30, b=50),
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""
## Current limitations (NISQ era)

- **Circuit depth** — quantum circuits for distribution loading add overhead; today's noisy
  hardware limits the number of Grover iterations before errors dominate.
- **Error correction** — fault-tolerant QAE needs logical qubits; not yet available at scale.
- **Practical crossover** — estimates suggest quantum advantage for finance emerges at
  ~O(10⁶) amplitude queries, requiring ~1,000 logical qubits.

> **Today's demo** runs on Qiskit's **Aer statevector simulator** (noise-free).
> On real hardware the advantage would be diminished until fault-tolerant devices arrive.

## References
- Brassard et al. (2002) — *Quantum amplitude amplification and estimation*
- Stamatopoulos et al. (2020) — *Option Pricing using Quantum Computers*
- Woerner & Egger (2019) — *Quantum risk analysis*
""")

    # Sample size comparison table
    st.subheader("Quick Reference: Classical vs Quantum Resources")
    rows = []
    for eps in [0.1, 0.05, 0.02, 0.01, 0.005, 0.001]:
        rows.append({
            "Target error ε": eps,
            "Classical MC shots (1/ε²)": f"{int(1/eps**2):,}",
            "Quantum queries (1/ε)": f"{int(1/eps):,}",
            "Speedup factor": f"{int(1/eps):.0f}×",
        })
    import pandas as pd
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
