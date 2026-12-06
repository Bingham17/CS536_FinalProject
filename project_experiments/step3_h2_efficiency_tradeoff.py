"""Step 3 - Hypothesis 2: Wall-Clock Efficiency, speed() Mode, & Time-Budgeted Accuracy.

Hypothesis 2:
  Disabling the symbolic branch via model.speed() reduces KAN training time by >= 25%,
  yet KAN remains > 3x slower per step than an iso-parameter MLP; nevertheless, under
  equal wall-clock time budgets on smooth compositional functions, LBFGS-trained KANs
  achieve lower test RMSE than both LBFGS-trained and Adam-trained MLPs.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Repository root added to sys.path so the local kan package resolves directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kan import KAN, create_dataset
from kan.MLP import MLP

from project_experiments.utils import (
    FIGURES_DIR,
    RESULTS_DIR,
    configure_torch,
    count_kan_params,
    count_mlp_params,
    ensure_output_dirs,
    eval_rmse,
    safe_refine,
    save_csv,
    save_json,
    set_seed,
)


def eval_2d_exp_sin(x: torch.Tensor) -> torch.Tensor:
    """Compute the 2D target exp(sin(pi*x_0) + x_1^2)."""
    return torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)


def eval_4d_comp(x: torch.Tensor) -> torch.Tensor:
    """Compute the 4D compositional target exp(0.5 * (sin(pi*(x0^2+x1^2)) + sin(pi*(x2^2+x3^2))))."""
    # First 2D radial sinusoidal term
    left_term = torch.sin(torch.pi * (x[:, [0]] ** 2 + x[:, [1]] ** 2))
    # Second 2D radial sinusoidal term
    right_term = torch.sin(torch.pi * (x[:, [2]] ** 2 + x[:, [3]] ** 2))
    return torch.exp(0.5 * (left_term + right_term))


def unpack_trace(trace: list[tuple[float, float]]) -> tuple[list[float], list[float]]:
    """Split a list of (elapsed_seconds, rmse) points into two parallel lists."""
    # Wall-clock timestamps in seconds
    times: list[float] = []
    # Corresponding test RMSE values
    rmses: list[float] = []
    for elapsed_sec, rmse_val in trace:
        times.append(elapsed_sec)
        rmses.append(rmse_val)
    return times, rmses


def best_within(trace: list[tuple[float, float]], budget_sec: float) -> float:
    """Return the lowest RMSE observed at or before `budget_sec` seconds."""
    # Running minimum RMSE observed within the budget
    best_rmse = float("inf")
    # Flag tracking whether at least one checkpoint finished within budget_sec
    found = False
    for elapsed_sec, rmse_val in trace:
        if elapsed_sec <= budget_sec:
            found = True
            if rmse_val < best_rmse:
                best_rmse = rmse_val
    if not found:
        return float(trace[0][1])
    return float(best_rmse)


def benchmark_speedup_and_step_cost(device: torch.device) -> list[dict]:
    """Compare per-step runtime across Default KAN, KAN.speed(), MLP(LBFGS), MLP(Adam)."""
    print("\n=== Benchmark 2A: Default KAN vs KAN.speed() vs Iso-Parameter MLPs ===")
    # Shared 2D dataset across all timing runs
    ds = create_dataset(eval_2d_exp_sin, n_var=2, train_num=1000, test_num=1000, device=device, seed=0)

    # Three parameter-matched scale regimes pairing KAN grid size with MLP hidden width
    configs = [
        {"scale": "Small (~150 params)", "grid": 5, "mlp_w": 10},
        {"scale": "Medium (~400 params)", "grid": 20, "mlp_w": 18},
        {"scale": "Large (~1550 params)", "grid": 100, "mlp_w": 38},
    ]
    # Per-scale runtime and accuracy summary rows
    rows: list[dict] = []
    # Fixed LBFGS step count used to measure step overhead
    n_steps = 40
    # Fixed Adam step count for comparison
    n_adam_steps = 400

    for cfg in configs:
        # Grid interval count G for KAN [2,5,1]
        g = cfg["grid"]
        # Hidden layer width for iso-parameter MLP [2, w, w, 1]
        w = cfg["mlp_w"]

        # 1. Default KAN (symbolic_enabled=True)
        set_seed(0)
        k_def = KAN(width=[2, 5, 1], grid=g, k=3, seed=0, device=device, auto_save=False)
        t0 = time.perf_counter()
        k_def.fit(ds, opt="LBFGS", steps=n_steps, log=n_steps)
        # Elapsed seconds for Default KAN
        t_def = time.perf_counter() - t0
        # Active spline parameters and post-fit test RMSE for Default KAN
        p_kan = count_kan_params(k_def)["paper_spline_params"]
        rmse_def = eval_rmse(k_def, ds["test_input"], ds["test_label"])

        # 2. KAN.speed() (symbolic_enabled=False, save_act=False)
        set_seed(0)
        k_spd = KAN(width=[2, 5, 1], grid=g, k=3, seed=0, device=device, auto_save=False).speed()
        t0 = time.perf_counter()
        k_spd.fit(ds, opt="LBFGS", steps=n_steps, log=n_steps)
        # Elapsed seconds and RMSE for KAN.speed()
        t_spd = time.perf_counter() - t0
        rmse_spd = eval_rmse(k_spd, ds["test_input"], ds["test_label"])

        # 3. Iso-parameter MLP trained with LBFGS
        set_seed(0)
        mlp_lbfgs = MLP(width=[2, w, w, 1], seed=0, device=device)
        p_mlp = count_mlp_params(mlp_lbfgs)
        t0 = time.perf_counter()
        mlp_lbfgs.fit(ds, opt="LBFGS", steps=n_steps, log=n_steps)
        # Elapsed seconds and RMSE for LBFGS MLP
        t_mlp_lbfgs = time.perf_counter() - t0
        rmse_mlp_lbfgs = eval_rmse(mlp_lbfgs, ds["test_input"], ds["test_label"])

        # 4. Iso-parameter MLP trained with 400 Adam steps
        set_seed(0)
        mlp_adam = MLP(width=[2, w, w, 1], seed=0, device=device)
        t0 = time.perf_counter()
        mlp_adam.fit(ds, opt="Adam", lr=1e-2, steps=n_adam_steps, log=n_adam_steps)
        # Elapsed seconds and RMSE for Adam MLP
        t_mlp_adam = time.perf_counter() - t0
        rmse_mlp_adam = eval_rmse(mlp_adam, ds["test_input"], ds["test_label"])

        # Relative runtime savings (%) from enabling KAN.speed()
        speedup_pct = (t_def - t_spd) / t_def * 100.0
        # Per-step runtime multiplier of KAN.speed() relative to LBFGS MLP
        slowdown_vs_mlp = (t_spd / n_steps) / (t_mlp_lbfgs / n_steps)

        # Consolidated runtime record for this parameter scale
        row = {
            "scale": cfg["scale"],
            "kan_grid": g,
            "kan_params": p_kan,
            "mlp_arch": f"[2,{w},{w},1]",
            "mlp_params": p_mlp,
            "kan_default_sec": t_def,
            "kan_speed_sec": t_spd,
            "speedup_pct": speedup_pct,
            "kan_speed_ms_per_step": (t_spd / n_steps) * 1000.0,
            "mlp_lbfgs_sec": t_mlp_lbfgs,
            "mlp_lbfgs_ms_per_step": (t_mlp_lbfgs / n_steps) * 1000.0,
            "kan_vs_mlp_step_slowdown": slowdown_vs_mlp,
            "mlp_adam_400_sec": t_mlp_adam,
            "kan_default_rmse": rmse_def,
            "kan_speed_rmse": rmse_spd,
            "mlp_lbfgs_rmse": rmse_mlp_lbfgs,
            "mlp_adam_rmse": rmse_mlp_adam,
        }
        rows.append(row)
        print(
            f"  {cfg['scale']} | Default KAN={t_def:.2f}s | Speed KAN={t_spd:.2f}s "
            f"(-{speedup_pct:.1f}%) | MLP(LBFGS)={t_mlp_lbfgs:.2f}s ({slowdown_vs_mlp:.1f}x slower)"
        )
    return rows


def run_time_budget_trajectory(
    ds: dict,
    kan_width: list[int],
    mlp_width: list[int],
    time_budgets: list[float],
    task_name: str,
    device: torch.device,
) -> tuple[list[dict], dict[str, list[tuple[float, float]]]]:
    """Track test RMSE as a function of cumulative wall-clock time across optimizers."""
    print(f"\n=== Benchmark 2B: Equal Wall-Clock Budget ({task_name}) ===")
    # Stop each optimizer once wall-clock time reaches max_budget
    max_budget = max(time_budgets)
    # Summary rows evaluating each optimizer at each requested time budget
    results: list[dict] = []

    # 1) KAN.speed() with LBFGS and progressive grid refinement every 40 steps
    set_seed(0)
    # Coarse-to-fine grid sizes triggered every 4 chunks (40 steps)
    grid_schedule = [3, 5, 10, 20, 50]
    model = KAN(width=kan_width, grid=grid_schedule[0], k=3, seed=0, device=device, auto_save=False).speed()
    # Wall-clock start time for KAN (LBFGS)
    start_t = time.perf_counter()
    # Trajectory of (elapsed_sec, test_rmse) tuples for KAN (LBFGS)
    kan_lbfgs_trace: list[tuple[float, float]] = []
    # Index tracking current refinement target in grid_schedule
    stage_idx = 0
    # Steps per timing checkpoint chunk
    chunk = 10
    while (time.perf_counter() - start_t) < max_budget:
        if stage_idx > 0 and stage_idx < len(grid_schedule) and len(kan_lbfgs_trace) % 4 == 0:
            model = safe_refine(model, grid_schedule[stage_idx], ds["train_input"]).speed()
        model.fit(ds, opt="LBFGS", steps=chunk, log=chunk)
        elapsed = time.perf_counter() - start_t
        rmse_val = eval_rmse(model, ds["test_input"], ds["test_label"])
        kan_lbfgs_trace.append((elapsed, rmse_val))
        if len(kan_lbfgs_trace) % 4 == 0:
            stage_idx += 1

    # 2) KAN.speed() trained with Adam
    set_seed(0)
    k_adam = KAN(width=kan_width, grid=10, k=3, seed=0, device=device, auto_save=False).speed()
    start_t = time.perf_counter()
    # Trajectory of (elapsed_sec, test_rmse) tuples for KAN (Adam)
    kan_adam_trace: list[tuple[float, float]] = []
    while (time.perf_counter() - start_t) < max_budget:
        k_adam.fit(ds, opt="Adam", lr=1e-2, steps=50, log=50)
        elapsed = time.perf_counter() - start_t
        rmse_val = eval_rmse(k_adam, ds["test_input"], ds["test_label"])
        kan_adam_trace.append((elapsed, rmse_val))

    # 3) MLP trained with LBFGS
    set_seed(0)
    m_lbfgs = MLP(width=mlp_width, seed=0, device=device)
    start_t = time.perf_counter()
    # Trajectory of (elapsed_sec, test_rmse) tuples for MLP (LBFGS)
    mlp_lbfgs_trace: list[tuple[float, float]] = []
    while (time.perf_counter() - start_t) < max_budget:
        m_lbfgs.fit(ds, opt="LBFGS", steps=25, log=25)
        elapsed = time.perf_counter() - start_t
        rmse_val = eval_rmse(m_lbfgs, ds["test_input"], ds["test_label"])
        mlp_lbfgs_trace.append((elapsed, rmse_val))

    # 4) MLP trained with Adam
    set_seed(0)
    m_adam = MLP(width=mlp_width, seed=0, device=device)
    start_t = time.perf_counter()
    # Trajectory of (elapsed_sec, test_rmse) tuples for MLP (Adam)
    mlp_adam_trace: list[tuple[float, float]] = []
    while (time.perf_counter() - start_t) < max_budget:
        m_adam.fit(ds, opt="Adam", lr=1e-2, steps=100, log=100)
        elapsed = time.perf_counter() - start_t
        rmse_val = eval_rmse(m_adam, ds["test_input"], ds["test_label"])
        mlp_adam_trace.append((elapsed, rmse_val))

    for b in time_budgets:
        # Best RMSE achieved by each optimizer within budget b seconds
        row = {
            "task": task_name,
            "budget_sec": b,
            "kan_lbfgs_rmse": best_within(kan_lbfgs_trace, b),
            "kan_adam_rmse": best_within(kan_adam_trace, b),
            "mlp_lbfgs_rmse": best_within(mlp_lbfgs_trace, b),
            "mlp_adam_rmse": best_within(mlp_adam_trace, b),
        }
        results.append(row)
        print(
            f"  Budget={b:4.1f}s | KAN(LBFGS)={row['kan_lbfgs_rmse']:.2e} | "
            f"KAN(Adam)={row['kan_adam_rmse']:.2e} | MLP(LBFGS)={row['mlp_lbfgs_rmse']:.2e} | "
            f"MLP(Adam)={row['mlp_adam_rmse']:.2e}"
        )

    # Full raw traces mapped by legend label
    traces_by_label = {
        "KAN.speed() (LBFGS)": kan_lbfgs_trace,
        "KAN.speed() (Adam)": kan_adam_trace,
        "MLP (LBFGS)": mlp_lbfgs_trace,
        "MLP (Adam)": mlp_adam_trace,
    }
    return results, traces_by_label


def main() -> None:
    """Execute per-step overhead and equal time-budget benchmarks and plot H2 figure."""
    ensure_output_dirs()
    # Active PyTorch compute device
    device = configure_torch()

    # Run Benchmark 2A: per-step LBFGS timing overhead
    bench_rows = benchmark_speedup_and_step_cost(device)

    # Run Benchmark 2B on 2D exp_sin function
    ds2d = create_dataset(eval_2d_exp_sin, n_var=2, train_num=1000, test_num=1000, device=device, seed=0)
    budgets_2d = [1.0, 2.0, 4.0, 8.0, 12.0]
    res2d, traces2d = run_time_budget_trajectory(
        ds2d, kan_width=[2, 5, 1], mlp_width=[2, 20, 20, 1], time_budgets=budgets_2d, task_name="2D exp_sin", device=device
    )

    # Run Benchmark 2B on 4D compositional function
    ds4d = create_dataset(eval_4d_comp, n_var=4, train_num=1000, test_num=1000, device=device, seed=0)
    budgets_4d = [2.0, 4.0, 8.0, 12.0]
    res4d, traces4d = run_time_budget_trajectory(
        ds4d, kan_width=[4, 2, 2, 1], mlp_width=[4, 20, 20, 1], time_budgets=budgets_4d, task_name="4D comp", device=device
    )

    # Plot 3-panel H2 summary figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # Panel 1: Per-step ms cost for Default KAN, KAN.speed(), and MLP (LBFGS)
    ax0 = axes[0]
    # Collect ms/step bar heights across the three parameter scales
    kan_def_ms: list[float] = []
    kan_spd_ms: list[float] = []
    mlp_lbfgs_ms: list[float] = []
    for row in bench_rows:
        kan_def_ms.append(row["kan_default_sec"] / 40.0 * 1000.0)
        kan_spd_ms.append(row["kan_speed_ms_per_step"])
        mlp_lbfgs_ms.append(row["mlp_lbfgs_ms_per_step"])

    # Grouped bar positions and width
    x_idx = np.arange(len(bench_rows))
    bw = 0.25
    ax0.bar(x_idx - bw, kan_def_ms, width=bw, label="KAN (default)")
    ax0.bar(x_idx, kan_spd_ms, width=bw, label="KAN.speed()")
    ax0.bar(x_idx + bw, mlp_lbfgs_ms, width=bw, label="MLP (LBFGS)")
    ax0.set_yscale("log")
    ax0.set_xticks(x_idx)
    ax0.set_xticklabels(["~150p", "~400p", "~1550p"])
    ax0.set_ylabel("ms / LBFGS step (log)")
    ax0.set_title("H2: Per-Step Runtime Overhead")
    ax0.legend(fontsize=8)

    # Panel 2: 2D wall-clock accuracy curves
    ax1 = axes[1]
    for label, tr in traces2d.items():
        ts, rs = unpack_trace(tr)
        ax1.plot(ts, rs, marker=".", label=label)
    ax1.set_yscale("log")
    ax1.set_xlabel("Wall-clock time (s)")
    ax1.set_ylabel("Test RMSE (log)")
    ax1.set_title("H2: 2D Function (Equal Time Budget)")
    ax1.legend(fontsize=8)

    # Panel 3: 4D wall-clock accuracy curves
    ax2 = axes[2]
    for label, tr in traces4d.items():
        ts, rs = unpack_trace(tr)
        ax2.plot(ts, rs, marker=".", label=label)
    ax2.set_yscale("log")
    ax2.set_xlabel("Wall-clock time (s)")
    ax2.set_ylabel("Test RMSE (log)")
    ax2.set_title("H2: 4D Function (Equal Time Budget)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "h2_efficiency_tradeoff.png", dpi=180)
    plt.close(fig)

    save_csv(bench_rows, RESULTS_DIR / "step3_h2_step_benchmark.csv")
    save_csv(res2d + res4d, RESULTS_DIR / "step3_h2_time_budget.csv")
    save_json({"step_benchmark": bench_rows, "time_budget": res2d + res4d}, RESULTS_DIR / "step3_h2_efficiency_tradeoff.json")
    print("\nSaved H2 efficiency results and figure.")


if __name__ == "__main__":
    main()
