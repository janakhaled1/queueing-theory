"""
Queueing Theory & Markov Chain Models
========================================
Implements:
  1. M/M/1 Queue
  2. M/M/1/K Queue (finite capacity)
  3. Birth-Death Process
  4. Signal Strength Markov Chain
  5. Supermarket Queue Model
  6. Shoeshine Shop Model

Features:
  - Steady-state probabilities
  - Performance metrics (Lq, Wq, L, W, rho)
  - State transition diagrams
  - CSV export + dark-theme plots
"""

import os
import csv
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BG      = "#0d0d0d"
CARD    = "#1a1a2e"
ACCENT  = "#00D4FF"
ACCENT2 = "#FF6B6B"
ACCENT3 = "#4ECDC4"
ACCENT4 = "#FFE66D"
plt.style.use("dark_background")


def _save_csv(filename, headers, rows):
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    print(f"  [OK] CSV  -> {path}")


def _save_plot(fig, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)
    print(f"  [OK] Plot -> {path}")


def _header(title):
    print("\n" + "=" * 65)
    print(f"  MODEL: {title}")
    print("=" * 65)


# ─────────────────────────────────────────
#  1. M/M/1 Queue
# ─────────────────────────────────────────

def mm1(lam, mu, max_states=15):
    """
    M/M/1 Queue
    ────────────
    Single server, Poisson arrivals (rate lambda),
    exponential service (rate mu). Infinite capacity.

    rho = lambda/mu  (must be < 1 for stability)
    P(n) = (1-rho) * rho^n
    L = rho/(1-rho)    Lq = rho^2/(1-rho)
    W = 1/(mu-lambda)  Wq = rho/(mu-lambda)
    """
    _header("M/M/1 Queue")
    rho = lam / mu
    print(f"  lambda={lam}  mu={mu}  rho={rho:.4f}")

    if rho >= 1:
        print("  [!] System unstable (rho >= 1)")
        return

    L   = rho / (1 - rho)
    Lq  = rho**2 / (1 - rho)
    W   = 1 / (mu - lam)
    Wq  = rho / (mu - lam)
    P0  = 1 - rho

    print(f"\n  Performance Metrics:")
    print(f"  P(0)  = {P0:.4f}  (prob system empty)")
    print(f"  L     = {L:.4f}  (avg customers in system)")
    print(f"  Lq    = {Lq:.4f}  (avg customers in queue)")
    print(f"  W     = {W:.4f}  (avg time in system)")
    print(f"  Wq    = {Wq:.4f}  (avg waiting time)")
    print(f"  rho   = {rho:.4f}  (server utilization)")

    # State probabilities
    states = list(range(max_states + 1))
    probs  = [(1 - rho) * (rho**n) for n in states]
    rows   = [[n, f"{p:.6f}"] for n, p in zip(states, probs)]
    _save_csv("mm1_state_probs.csv", ["State n", "P(n)"], rows)

    # Summary CSV
    _save_csv("mm1_metrics.csv",
              ["Metric", "Value"],
              [["lambda", lam], ["mu", mu], ["rho", f"{rho:.4f}"],
               ["P(0)", f"{P0:.4f}"], ["L", f"{L:.4f}"], ["Lq", f"{Lq:.4f}"],
               ["W", f"{W:.4f}"], ["Wq", f"{Wq:.4f}"]])

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG)
    for ax in [ax1, ax2]:
        ax.set_facecolor(BG)
        ax.tick_params(colors="gray")
        ax.spines[:].set_color("#333")
        ax.grid(alpha=0.3, color="#2a2a2a")

    ax1.bar(states, probs, color=ACCENT, alpha=0.8, width=0.6)
    ax1.set_title("M/M/1 — State Probabilities P(n)", color="white", fontweight="bold")
    ax1.set_xlabel("Number in System (n)", color="white")
    ax1.set_ylabel("P(n)", color="white")

    rho_vals = np.linspace(0.1, 0.95, 100)
    L_vals   = rho_vals / (1 - rho_vals)
    ax2.plot(rho_vals, L_vals, color=ACCENT2, linewidth=2, label="L (avg in system)")
    ax2.axvline(rho, color=ACCENT4, linestyle="--", linewidth=1.5, label=f"rho={rho:.2f}")
    ax2.scatter([rho], [L], color=ACCENT4, s=80, zorder=5)
    ax2.set_title("M/M/1 — L vs Utilization (rho)", color="white", fontweight="bold")
    ax2.set_xlabel("rho", color="white")
    ax2.set_ylabel("L", color="white")
    ax2.legend(fontsize=9)

    _save_plot(fig, "mm1.png")
    return {"L": L, "Lq": Lq, "W": W, "Wq": Wq, "rho": rho}


# ─────────────────────────────────────────
#  2. M/M/1/K Queue
# ─────────────────────────────────────────

def mm1k(lam, mu, K):
    """
    M/M/1/K Queue (Finite Capacity)
    ─────────────────────────────────
    Like M/M/1 but maximum K customers allowed (including in service).
    Customers arriving when system is full are turned away (lost).

    P(n) = rho^n * P(0)
    P(0) = 1/(sum_{n=0}^{K} rho^n)
    """
    _header(f"M/M/1/{K} Queue (Finite Capacity)")
    rho = lam / mu
    print(f"  lambda={lam}  mu={mu}  K={K}  rho={rho:.4f}")

    if rho == 1:
        P0 = 1 / (K + 1)
    else:
        P0 = (1 - rho) / (1 - rho**(K + 1))

    probs = [P0 * rho**n for n in range(K + 1)]
    PK    = probs[K]
    lam_eff = lam * (1 - PK)

    L  = sum(n * probs[n] for n in range(K + 1))
    Lq = sum((n - 1) * probs[n] for n in range(1, K + 1))
    W  = L / lam_eff if lam_eff > 0 else float("inf")
    Wq = Lq / lam_eff if lam_eff > 0 else float("inf")

    print(f"\n  P(0)        = {P0:.4f}")
    print(f"  P(K={K})     = {PK:.4f}  (blocking probability)")
    print(f"  lambda_eff  = {lam_eff:.4f}")
    print(f"  L           = {L:.4f}")
    print(f"  Lq          = {Lq:.4f}")
    print(f"  W           = {W:.4f}")
    print(f"  Wq          = {Wq:.4f}")

    rows = [[n, f"{p:.6f}"] for n, p in enumerate(probs)]
    _save_csv("mm1k_state_probs.csv", ["State n", "P(n)"], rows)
    _save_csv("mm1k_metrics.csv",
              ["Metric", "Value"],
              [["lambda", lam], ["mu", mu], ["K", K], ["rho", f"{rho:.4f}"],
               ["P(0)", f"{P0:.4f}"], [f"P({K})", f"{PK:.4f}"],
               ["L", f"{L:.4f}"], ["Lq", f"{Lq:.4f}"],
               ["W", f"{W:.4f}"], ["Wq", f"{Wq:.4f}"]])

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors="gray")
    ax.spines[:].set_color("#333")
    ax.grid(alpha=0.3, color="#2a2a2a")
    colors_bar = [ACCENT2 if n == K else ACCENT for n in range(K + 1)]
    ax.bar(range(K + 1), probs, color=colors_bar, alpha=0.85, width=0.6)
    ax.set_title(f"M/M/1/{K} — State Probabilities (red = blocking state)",
                 color="white", fontweight="bold")
    ax.set_xlabel("Number in System (n)", color="white")
    ax.set_ylabel("P(n)", color="white")
    _save_plot(fig, "mm1k.png")
    return {"L": L, "Lq": Lq, "W": W, "Wq": Wq, "PK": PK}


# ─────────────────────────────────────────
#  3. Birth-Death Process
# ─────────────────────────────────────────

def birth_death(lambdas, mus):
    """
    General Birth-Death Process
    ─────────────────────────────
    lambdas[i] = birth rate in state i
    mus[i]     = death rate in state i (mus[0] unused)

    Steady-state: P(n) = P(0) * product_{i=0}^{n-1} (lambda_i / mu_{i+1})
    """
    _header("Birth-Death Process")
    n = len(lambdas)
    print(f"  States: 0..{n}")
    print(f"  Birth rates (lambda): {lambdas}")
    print(f"  Death rates (mu):     {mus}\n")

    # Compute products
    products = [1.0]
    for i in range(n):
        products.append(products[-1] * lambdas[i] / mus[i + 1])

    P0    = 1.0 / sum(products)
    probs = [P0 * p for p in products]

    print(f"  {'State':>6}  {'P(n)':>10}  {'lambda_n':>10}  {'mu_n':>10}")
    print("  " + "-" * 42)
    rows = []
    for i, p in enumerate(probs):
        ln = lambdas[i] if i < len(lambdas) else "-"
        mn = mus[i]     if i > 0 else "-"
        print(f"  {i:>6}  {p:>10.4f}  {str(ln):>10}  {str(mn):>10}")
        rows.append([i, f"{p:.6f}", str(ln), str(mn)])

    _save_csv("birth_death_probs.csv",
              ["State", "P(n)", "lambda_n", "mu_n"], rows)

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors="gray")
    ax.spines[:].set_color("#333")
    ax.grid(alpha=0.3, color="#2a2a2a")
    ax.bar(range(len(probs)), probs, color=ACCENT3, alpha=0.85, width=0.5)
    ax.set_title("Birth-Death Process — Steady-State Probabilities",
                 color="white", fontweight="bold")
    ax.set_xlabel("State", color="white")
    ax.set_ylabel("P(n)", color="white")
    _save_plot(fig, "birth_death.png")
    return probs


# ─────────────────────────────────────────
#  4. Signal Strength Markov Chain
# ─────────────────────────────────────────

def signal_markov():
    """
    Signal Strength Markov Chain
    ─────────────────────────────
    3 states: Strong (0), Weak (1), No Signal (2)
    Transition matrix P.
    Steady-state: pi * P = pi,  sum(pi) = 1
    """
    _header("Signal Strength Markov Chain")

    states = ["Strong", "Weak", "No Signal"]
    P = np.array([
        [0.7, 0.2, 0.1],
        [0.3, 0.5, 0.2],
        [0.1, 0.4, 0.5],
    ])

    print("  Transition Matrix P:")
    print(f"  {'':>12}" + "".join(f"  {s:>10}" for s in states))
    for i, row in enumerate(P):
        print(f"  {states[i]:>12}" + "".join(f"  {v:>10.2f}" for v in row))

    # Steady-state via linear algebra
    n   = len(states)
    A   = (P.T - np.eye(n))
    A   = np.vstack([A, np.ones(n)])
    b   = np.zeros(n + 1)
    b[-1] = 1
    pi, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

    print(f"\n  Steady-State Probabilities:")
    rows = []
    for s, p in zip(states, pi):
        print(f"  {s:<12} = {p:.4f}")
        rows.append([s, f"{p:.6f}"])
    _save_csv("signal_markov.csv", ["State", "Steady-State Prob"], rows)

    # Multi-step analysis
    steps = [1, 2, 5, 10, 20]
    step_rows = []
    for k in steps:
        Pk = np.linalg.matrix_power(P, k)
        step_rows.append([k] + [f"{v:.4f}" for v in Pk[0]])
    _save_csv("signal_markov_steps.csv",
              ["Step k"] + states, step_rows)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG)
    for ax in [ax1, ax2]:
        ax.set_facecolor(BG)
        ax.tick_params(colors="gray")
        ax.spines[:].set_color("#333")

    ax1.bar(states, pi, color=[ACCENT, ACCENT3, ACCENT2], alpha=0.85)
    ax1.set_title("Signal Markov Chain — Steady-State", color="white", fontweight="bold")
    ax1.set_ylabel("Probability", color="white")

    # Convergence from state 0
    init = np.array([1.0, 0.0, 0.0])
    conv = [init]
    Pk   = np.eye(n)
    for _ in range(30):
        Pk = Pk @ P
        conv.append(init @ Pk)
    conv = np.array(conv)
    for i, (s, c) in enumerate(zip(states, [ACCENT, ACCENT3, ACCENT2])):
        ax2.plot(conv[:, i], color=c, linewidth=2, label=s)
    ax2.set_title("Convergence to Steady-State", color="white", fontweight="bold")
    ax2.set_xlabel("Step k", color="white")
    ax2.set_ylabel("P(state)", color="white")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3, color="#2a2a2a")
    _save_plot(fig, "signal_markov.png")
    return pi


# ─────────────────────────────────────────
#  5. Supermarket Queue
# ─────────────────────────────────────────

def supermarket_queue(lam=3.0, mus=[1.5, 2.0, 1.8], K=10):
    """
    Supermarket Queue — M/M/c model approximation
    ───────────────────────────────────────────────
    Multiple checkout lanes (servers), each with its own rate.
    Compares individual lane performance.
    """
    _header("Supermarket Queue (Multi-Server)")
    c = len(mus)
    print(f"  Arrival rate lambda={lam}  Lanes (servers)={c}  Capacity K={K}")
    print(f"  Service rates per lane: {mus}\n")

    rows = []
    print(f"  {'Lane':>5}  {'mu':>6}  {'rho':>6}  {'L':>8}  {'Lq':>8}  {'W':>8}  {'Wq':>8}")
    print("  " + "-" * 55)
    for i, mu in enumerate(mus):
        rho = lam / mu
        if rho < 1:
            L  = rho / (1 - rho)
            Lq = rho**2 / (1 - rho)
            W  = 1 / (mu - lam)
            Wq = rho / (mu - lam)
        else:
            L = Lq = W = Wq = float("inf")
        print(f"  {i+1:>5}  {mu:>6.2f}  {rho:>6.3f}  {L:>8.3f}  {Lq:>8.3f}  {W:>8.3f}  {Wq:>8.3f}")
        rows.append([i+1, mu, f"{rho:.3f}", f"{L:.3f}", f"{Lq:.3f}", f"{W:.3f}", f"{Wq:.3f}"])

    _save_csv("supermarket_queue.csv",
              ["Lane", "mu", "rho", "L", "Lq", "W", "Wq"], rows)

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors="gray")
    ax.spines[:].set_color("#333")
    ax.grid(alpha=0.3, color="#2a2a2a")
    lane_names = [f"Lane {i+1}" for i in range(c)]
    rhos = [lam/mu for mu in mus]
    ax.bar(lane_names, rhos, color=ACCENT4, alpha=0.85, width=0.4)
    ax.axhline(1.0, color=ACCENT2, linestyle="--", linewidth=1.5, label="Stability limit (rho=1)")
    ax.set_title("Supermarket Queue — Server Utilization per Lane",
                 color="white", fontweight="bold")
    ax.set_ylabel("Utilization (rho)", color="white")
    ax.legend(fontsize=9)
    _save_plot(fig, "supermarket_queue.png")


# ─────────────────────────────────────────
#  6. Shoeshine Shop
# ─────────────────────────────────────────

def shoeshine_shop(lam=2.0, mu1=3.0, mu2=4.0):
    """
    Shoeshine Shop — Two-Stage Tandem Queue
    ─────────────────────────────────────────
    Two sequential servers:
      Stage 1: Cleaning  (rate mu1)
      Stage 2: Polishing (rate mu2)
    By Jackson's theorem for open networks:
      Each stage is an independent M/M/1 queue.
    """
    _header("Shoeshine Shop (Two-Stage Tandem Queue)")
    print(f"  Arrival rate lambda={lam}")
    print(f"  Stage 1 (Cleaning)  mu1={mu1}")
    print(f"  Stage 2 (Polishing) mu2={mu2}\n")

    stages = [("Cleaning",  mu1), ("Polishing", mu2)]
    rows   = []
    total_L = total_W = 0

    for name, mu in stages:
        rho = lam / mu
        if rho >= 1:
            print(f"  {name}: UNSTABLE (rho={rho:.2f})")
            continue
        L  = rho / (1 - rho)
        Lq = rho**2 / (1 - rho)
        W  = 1 / (mu - lam)
        Wq = rho / (mu - lam)
        total_L += L
        total_W += W
        print(f"  {name}: rho={rho:.3f}  L={L:.3f}  Lq={Lq:.3f}  W={W:.4f}  Wq={Wq:.4f}")
        rows.append([name, mu, f"{rho:.3f}", f"{L:.3f}", f"{Lq:.3f}", f"{W:.4f}", f"{Wq:.4f}"])

    print(f"\n  Total L (system) = {total_L:.3f}")
    print(f"  Total W (system) = {total_W:.4f}")
    rows.append(["TOTAL", "-", "-", f"{total_L:.3f}", "-", f"{total_W:.4f}", "-"])
    _save_csv("shoeshine_shop.csv",
              ["Stage", "mu", "rho", "L", "Lq", "W", "Wq"], rows)

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors="gray")
    ax.spines[:].set_color("#333")
    ax.grid(alpha=0.3, color="#2a2a2a")
    metrics = ["L", "Lq", "W", "Wq"]
    s1 = [lam/mu1/(1-lam/mu1), (lam/mu1)**2/(1-lam/mu1),
          1/(mu1-lam), (lam/mu1)/(mu1-lam)]
    s2 = [lam/mu2/(1-lam/mu2), (lam/mu2)**2/(1-lam/mu2),
          1/(mu2-lam), (lam/mu2)/(mu2-lam)]
    x = np.arange(len(metrics))
    ax.bar(x - 0.2, s1, 0.35, label="Stage 1 (Cleaning)",  color=ACCENT,  alpha=0.85)
    ax.bar(x + 0.2, s2, 0.35, label="Stage 2 (Polishing)", color=ACCENT3, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(metrics, color="white")
    ax.set_title("Shoeshine Shop — Performance Metrics per Stage",
                 color="white", fontweight="bold")
    ax.legend(fontsize=9)
    _save_plot(fig, "shoeshine_shop.png")


# ─────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────

def main():
    print("\n" + "#" * 65)
    print("  QUEUEING THEORY & MARKOV CHAIN MODELS")
    print("#" * 65)

    mm1(lam=3, mu=5)
    mm1k(lam=4, mu=5, K=3)
    birth_death(
        lambdas=[2, 3, 2, 1],
        mus    =[0, 1, 2, 3, 2]
    )
    signal_markov()
    supermarket_queue(lam=1.2, mus=[1.5, 2.0, 1.8])
    shoeshine_shop(lam=2.0, mu1=3.0, mu2=4.0)

    print("\n" + "=" * 65)
    print("  [OK] All done. Outputs saved to output/")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
