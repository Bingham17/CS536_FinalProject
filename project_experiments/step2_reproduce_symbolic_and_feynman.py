"""Step 2B: Baseline Reproduction of Fig. 2.4 (Symbolic Discovery) & Table 2 (Feynman Subset).

Reproduces:
  - Fig. 2.4: Sparsification -> Pruning -> Symbolic Snapping -> Formula recovery
    for f(x, y) = exp(sin(pi*x) + y^2).
  - Table 2 subset: Unpruned KAN vs Pruned KAN vs MLP (test RMSE and parameter count)
    on 6 Feynman equations using kan.feynman.get_feynman_dataset & Eq. (3.1).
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
from kan.feynman import get_feynman_dataset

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


def eval_fig2_4_target(x: torch.Tensor) -> torch.Tensor:
    """Compute f(x, y) = exp(sin(pi*x) + y^2) for Fig. 2.4 symbolic discovery."""
    return torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)


def eval_eq3_1_target(x: torch.Tensor) -> torch.Tensor:
    """Compute dimensionless relativistic velocity addition (u + v) / (1 + u*v)."""
    return (x[:, [0]] + x[:, [1]]) / (1.0 + x[:, [0]] * x[:, [1]])


def reproduce_fig2_4_symbolic(device: torch.device) -> dict:
    """Reproduce Fig. 2.4 symbolic regression workflow on exp(sin(pi*x) + y^2)."""
    print("\n=== Reproducing Fig. 2.4: Sparsification, Pruning & Symbolic Regression ===")
    # 2D training and evaluation splits on [-1, 1]^2
    ds = create_dataset(eval_fig2_4_target, n_var=2, train_num=1000, test_num=1000, device=device, seed=0)

    set_seed(42)
    # Initial [2,5,1] KAN trained with sparsity regularization
    model = KAN(width=[2, 5, 1], grid=5, k=3, seed=42, device=device, auto_save=False)
    model.fit(ds, opt="LBFGS", steps=50, lamb=0.01, lamb_entropy=2.0, log=50)
    # Test RMSE and parameter count before pruning
    rmse_sparse = eval_rmse(model, ds["test_input"], ds["test_label"])
    params_sparse = count_kan_params(model)

    # Pruned subnetwork keeping only significant nodes and spline edges
    pruned = model.prune(node_th=1e-2, edge_th=3e-2)
    # Layer widths of the pruned network stored as plain Python ints
    pruned_width: list[int] = []
    for width_val in pruned.width_in:
        pruned_width.append(int(width_val))
    pruned.fit(ds, opt="LBFGS", steps=50, log=50)
    # Test RMSE and parameter count after pruning and retraining
    rmse_pruned = eval_rmse(pruned, ds["test_input"], ds["test_label"])
    params_pruned = count_kan_params(pruned)

    # Save pruned KAN architecture diagram
    pruned.plot(beta=3, scale=0.8)
    plt.title(f"Pruned KAN {pruned_width} | Test RMSE={rmse_pruned:.2e}")
    plt.savefig(FIGURES_DIR / "fig2_4_pruned_kan.png", dpi=180, bbox_inches="tight")
    plt.close("all")

    # Snap spline activations to symbolic library functions and fine-tune affines
    pruned.auto_symbolic(lib=["x", "x^2", "sin", "cos", "exp", "log"], verbose=1)
    pruned.fit(ds, opt="LBFGS", steps=50, log=50)
    # Test RMSE after symbolic snapping and affine fine-tuning
    rmse_sym = eval_rmse(pruned, ds["test_input"], ds["test_label"])
    # Extracted SymPy formula list (explicit var names needed under Python 3.14 PEP 667)
    formula_list = pruned.symbolic_formula(var=["x_1", "x_2"])[0]
    # String representation of the recovered output expression
    formula_str = str(formula_list[0]) if formula_list else "N/A"

    print(f"  Sparse [2,5,1] RMSE={rmse_sparse:.3e} | active_edges={params_sparse['active_edges']}")
    print(f"  Pruned {pruned_width} RMSE={rmse_pruned:.3e} | active_edges={params_pruned['active_edges']}")
    print(f"  Symbolic RMSE={rmse_sym:.3e} | Formula: {formula_str}")

    return {
        "sparse_rmse": rmse_sparse,
        "sparse_params": params_sparse,
        "pruned_width": pruned_width,
        "pruned_rmse": rmse_pruned,
        "pruned_params": params_pruned,
        "symbolic_rmse": rmse_sym,
        "symbolic_formula": formula_str,
    }


def reproduce_feynman_table2(device: torch.device) -> list[dict]:
    """Reproduce a 6-equation subset of Table 2 (Feynman dataset)."""
    print("\n=== Reproducing Table 2 Subset: Feynman Physics Equations ===")
    # Benchmark specifications for 5 Feynman equations plus dimensionless Eq. (3.1)
    eq_specs: list[dict] = []
    for eq_name in ["I.6.20", "I.12.11", "I.26.2", "I.29.16", "I.37.4"]:
        # Load variable symbols, SymPy formula, PyTorch callable, and input bounds
        symbol, expr, f_fn, ranges = get_feynman_dataset(eq_name)
        eq_specs.append({
            "name": eq_name,
            "n_var": len(symbol),
            "expr": str(expr),
            "f": f_fn,
            "ranges": ranges,
        })

    eq_specs.append({
        "name": "Eq.3.1 (I.16.6 dimless)",
        "n_var": 2,
        "expr": "(u + v)/(1 + u*v)",
        "f": eval_eq3_1_target,
        "ranges": [[-0.9, 0.9], [-0.9, 0.9]],
    })

    # Per-equation comparison results across Unpruned KAN, Pruned KAN, and MLP
    rows: list[dict] = []
    # Progressive spline grid sizes evaluated for KAN models
    grids = [3, 5, 10, 20, 50]
    # LBFGS optimization steps per grid refinement stage
    steps_per_grid = 40

    for spec in eq_specs:
        # Equation identifier string
        eq = spec["name"]
        # Input dimensionality
        n_var = spec["n_var"]
        # Input-normalized train/test dataset (raw output scale preserved)
        ds = create_dataset(
            spec["f"],
            n_var=n_var,
            ranges=spec["ranges"],
            train_num=1000,
            test_num=1000,
            normalize_input=True,
            normalize_label=False,
            device=device,
            seed=0,
        )

        # 1) Unpruned KAN [n_var, 5, 1] with progressive grid refinement
        best_unpruned_rmse = float("inf")
        best_unpruned_params = 0
        # Start timer for unpruned KAN sweep
        t0 = time.perf_counter()
        set_seed(0)
        # Single-hidden-layer KAN trained in fast spline mode
        m_unp = KAN(width=[n_var, 5, 1], grid=grids[0], k=3, seed=0, device=device, auto_save=False).speed()
        for i, g in enumerate(grids):
            if i > 0:
                m_unp = safe_refine(m_unp, g, ds["train_input"]).speed()
            m_unp.fit(ds, opt="LBFGS", steps=steps_per_grid, log=steps_per_grid)
            # Test RMSE achieved at grid size g
            te = eval_rmse(m_unp, ds["test_input"], ds["test_label"])
            if not np.isnan(te) and te < best_unpruned_rmse:
                best_unpruned_rmse = te
                best_unpruned_params = count_kan_params(m_unp)["paper_spline_params"]
        # Total runtime for the unpruned KAN
        unp_time = time.perf_counter() - t0

        # 2) Pruned KAN: start from [n_var, 5, 5, 1] -> sparsify -> prune -> refine
        best_pruned_rmse = float("inf")
        best_pruned_params = 0
        # Layer widths of the pruned KAN
        pruned_shape: list[int] = []
        # Start timer for pruned KAN sweep
        t1 = time.perf_counter()
        set_seed(0)
        # Deeper initial KAN before structural pruning
        m_pr = KAN(width=[n_var, 5, 5, 1], grid=3, k=3, seed=0, device=device, auto_save=False)
        m_pr.fit(ds, opt="LBFGS", steps=50, lamb=1e-3, lamb_entropy=2.0, log=50)
        m_pr = m_pr.prune(node_th=1e-2, edge_th=3e-2).speed()
        for width_val in m_pr.width_in:
            pruned_shape.append(int(width_val))
        for g in [5, 10, 20, 50]:
            try:
                m_pr = safe_refine(m_pr, g, ds["train_input"]).speed()
                m_pr.fit(ds, opt="LBFGS", steps=steps_per_grid, update_grid=False, log=steps_per_grid)
                # Test RMSE after refining the pruned KAN to grid g
                te = eval_rmse(m_pr, ds["test_input"], ds["test_label"])
                if not np.isnan(te) and te < best_pruned_rmse:
                    best_pruned_rmse = te
                    best_pruned_params = count_kan_params(m_pr)["paper_spline_params"]
            except Exception as exc:
                print(f"    Warning: pruned {eq} at G={g} hit {exc}; stopping refinement.")
                break
        # Total runtime for the pruned KAN
        pr_time = time.perf_counter() - t1

        # 3) MLP baseline (best across widths {5, 20} and depths {2, 3})
        best_mlp_rmse = float("inf")
        best_mlp_params = 0
        # Architecture label of the best-performing MLP
        best_mlp_arch = ""
        # Start timer for MLP sweep
        t2 = time.perf_counter()
        for w in [5, 20]:
            for depth in [2, 3]:
                # Layer width specification for the current MLP
                arch = [n_var] + [w] * (depth - 1) + [1]
                set_seed(0)
                # Baseline SiLU MLP
                mlp = MLP(width=arch, seed=0, device=device)
                mlp.fit(ds, opt="LBFGS", steps=200, log=200)
                # Test RMSE of the trained MLP
                te = eval_rmse(mlp, ds["test_input"], ds["test_label"])
                if te < best_mlp_rmse:
                    best_mlp_rmse = te
                    best_mlp_params = count_mlp_params(mlp)
                    best_mlp_arch = str(arch)
        # Total runtime for the MLP sweep
        mlp_time = time.perf_counter() - t2

        # Consolidated comparison record for this Feynman equation
        row = {
            "equation": eq,
            "n_var": n_var,
            "expr": spec["expr"],
            "pruned_shape": str(pruned_shape),
            "pruned_kan_rmse": best_pruned_rmse,
            "pruned_kan_params": best_pruned_params,
            "unpruned_kan_rmse": best_unpruned_rmse,
            "unpruned_kan_params": best_unpruned_params,
            "mlp_best_arch": best_mlp_arch,
            "mlp_rmse": best_mlp_rmse,
            "mlp_params": best_mlp_params,
            "pruned_time_s": round(pr_time, 2),
            "unpruned_time_s": round(unp_time, 2),
            "mlp_time_s": round(mlp_time, 2),
        }
        rows.append(row)
        print(
            f"  {eq:22s} | pruned={pruned_shape} RMSE={best_pruned_rmse:.2e} | "
            f"unpruned={best_unpruned_rmse:.2e} | MLP({best_mlp_arch})={best_mlp_rmse:.2e}"
        )

    # Extract bar-chart series with explicit loops before plotting
    pruned_rmses: list[float] = []
    unpruned_rmses: list[float] = []
    mlp_rmses: list[float] = []
    equation_labels: list[str] = []
    for row in rows:
        pruned_rmses.append(row["pruned_kan_rmse"])
        unpruned_rmses.append(row["unpruned_kan_rmse"])
        mlp_rmses.append(row["mlp_rmse"])
        equation_labels.append(row["equation"])

    # Grouped bar plot comparing Table 2 test RMSE across equations
    fig, ax = plt.subplots(figsize=(10, 5))
    # X-axis positions for each equation group
    x = np.arange(len(rows))
    # Width of each individual model bar
    bw = 0.25
    ax.bar(x - bw, pruned_rmses, width=bw, label="Pruned KAN")
    ax.bar(x, unpruned_rmses, width=bw, label="Unpruned KAN")
    ax.bar(x + bw, mlp_rmses, width=bw, label="Best MLP (w=5,20)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(equation_labels, rotation=20, ha="right")
    ax.set_ylabel("Best Test RMSE (log scale)")
    ax.set_title("Reproduction of Table 2 Subset: Feynman Physics Equations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_table2_feynman_subset.png", dpi=180)
    plt.close(fig)

    return rows


def main() -> None:
    """Run Fig. 2.4 symbolic discovery and Table 2 Feynman reproductions."""
    ensure_output_dirs()
    # Active PyTorch compute device
    device = configure_torch()
    # Result dictionary from Fig. 2.4 reproduction
    fig2_4 = reproduce_fig2_4_symbolic(device)
    # Result rows from Table 2 Feynman equation subset
    feynman_rows = reproduce_feynman_table2(device)

    save_json({"fig2_4": fig2_4, "feynman_table2": feynman_rows}, RESULTS_DIR / "step2_symbolic_and_feynman.json")
    save_csv(feynman_rows, RESULTS_DIR / "step2_feynman_table2.csv")
    print("\nSaved Fig. 2.4 and Table 2 Feynman reproduction results.")


if __name__ == "__main__":
    main()
