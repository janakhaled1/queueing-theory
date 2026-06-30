# Queueing Theory & Markov Chain Models

Implements 6 queueing and Markov chain models in Python.

## Models

| Model | Description |
|-------|-------------|
| M/M/1 | Single server, infinite capacity, Poisson arrivals |
| M/M/1/K | Finite capacity — blocking probability |
| Birth-Death | General state-dependent rates |
| Signal Markov Chain | 3-state chain with steady-state convergence |
| Supermarket Queue | Multi-lane M/M/1 comparison |
| Shoeshine Shop | Two-stage tandem (Jackson network) |

## Run

```bash
pip install numpy matplotlib
python models.py
```

## Output

- Per-model CSVs with state probabilities and performance metrics
- Dark-theme plots for each model
- Metrics: L, Lq, W, Wq, rho, P(n), steady-state probabilities

## One-Line Summary

> Implements M/M/1, M/M/1/K, Birth-Death, Signal Markov Chain, Supermarket, and Shoeshine Shop queueing models with steady-state analysis, performance metrics, and dark-theme visualizations.
