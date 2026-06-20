# quantum-monte-carlo

Streamlit app comparing Classical vs Quantum Monte Carlo simulation.

## Stack
- Python 3.10+
- Streamlit (UI)
- Qiskit 1.x + qiskit-finance + qiskit-algorithms + qiskit-aer (quantum backend)
- Plotly (charts)

## Structure
- `src/app.py` — main Streamlit entry point
- `src/classical_mc.py` — classical Monte Carlo (π estimate, option pricing, GBM paths)
- `src/quantum_mc.py` — quantum amplitude estimation via Qiskit
- `tests/` — pytest tests for both modules

## Run
```bash
streamlit run src/app.py
```

## Test
```bash
pytest tests/
```

## Notes
- Quantum section degrades gracefully if qiskit packages are missing.
- All expensive computations use `@st.cache_data`.
- IAE runs on Aer statevector simulator (no real hardware needed).
