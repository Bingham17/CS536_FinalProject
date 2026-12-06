"""Shared utilities for CS536 pykan reproduction and hypothesis experiments."""

from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

# Base directory containing all experiment scripts
PROJECT_DIR = Path(__file__).resolve().parent
# Output folder for JSON and CSV result tables
RESULTS_DIR = PROJECT_DIR / "results"
# Output folder for generated PNG figures
FIGURES_DIR = PROJECT_DIR / "figures"


def ensure_output_dirs() -> None:
    """Create results and figures directories if they do not exist."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_torch() -> torch.device:
    """Configure float64 precision (as recommended in pykan tutorials) and return device."""
    torch.set_default_dtype(torch.float64)
    # Use GPU if available, otherwise fall back to CPU
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_name)


def count_kan_params(model) -> dict[str, int]:
    """Count active KAN parameters excluding masked-out edges and unused symbolic affines.

    Returns a dict with:
      - paper_spline_params: active_edges * (G + k), matching paper Section 2.2/3.1
      - active_trainable_params: active spline coefs + scale_base + scale_sp + active symbolic affines
      - active_edges: number of active edges (mask > 0)
      - grid: spline grid intervals G
    """
    # Running total of non-pruned spline edges
    active_edges = 0
    # Running total of trainable parameters on active edges only
    active_trainable = 0
    # Spline coefficient parameter count matching the paper formula
    paper_spline = 0
    # Number of spline grid intervals G
    grid_g = int(model.grid) if hasattr(model, "grid") else 0
    # B-spline polynomial order k (typically cubic, k=3)
    k_order = int(model.k) if hasattr(model, "k") else 3

    for layer_idx, act in enumerate(model.act_fun):
        # Boolean mask identifying active spline edges in this layer
        spline_mask = act.mask > 0
        # Count of active spline edges in this layer
        n_sp = int(spline_mask.sum().item())
        active_edges += n_sp
        # Spline coefficients per edge equal (G + k)
        g_plus_k = act.coef.shape[-1]
        paper_spline += n_sp * g_plus_k
        # Add spline coefs plus scale_base and scale_sp weights per active edge
        active_trainable += n_sp * (g_plus_k + 2)

        if hasattr(model, "symbolic_fun") and layer_idx < len(model.symbolic_fun):
            # Symbolic function layer paired with this spline layer
            sym = model.symbolic_fun[layer_idx]
            # Count active symbolic edges; each holds 4 affine parameters (a, b, c, d)
            n_sym = int((sym.mask > 0).sum().item())
            active_trainable += n_sym * 4

    return {
        "paper_spline_params": paper_spline,
        "active_trainable_params": active_trainable,
        "active_edges": active_edges,
        "grid": grid_g,
        "k": k_order,
    }


def count_mlp_params(model) -> int:
    """Count trainable parameters of a pykan MLP."""
    # Sum element counts across all parameters that require gradients
    total_params = 0
    for param in model.parameters():
        if param.requires_grad:
            total_params += param.numel()
    return int(total_params)


@torch.no_grad()
def eval_rmse(model, x: torch.Tensor, y: torch.Tensor) -> float:
    """Evaluate Root Mean Squared Error (RMSE) without gradient tracking."""
    # Model forward predictions on evaluation inputs
    pred = model(x)
    # Mean squared error before square root
    mse = torch.mean((pred - y) ** 2)
    return float(torch.sqrt(mse).item())


@torch.no_grad()
def eval_median_rmse(model, x: torch.Tensor, y: torch.Tensor) -> float:
    """Evaluate sqrt(median of squared errors), as reported in paper Fig. 2.3."""
    # Model forward predictions on evaluation inputs
    pred = model(x)
    # Element-wise squared prediction errors
    sq_err = (pred - y) ** 2
    return float(torch.sqrt(torch.median(sq_err)).item())


def safe_refine(model, new_grid: int, x_sample: torch.Tensor):
    """Safely refine a KAN grid even when speed() disabled save_act."""
    model.save_act = True
    model.get_act(x_sample)
    return model.refine(new_grid)


def save_json(data: Any, path: Path) -> None:
    """Save JSON with clean indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_csv(rows: Iterable[dict[str, Any]], path: Path) -> None:
    """Save list of dictionaries to CSV using the union of keys across all rows."""
    # Materialize iterable once so we can inspect headers and write rows
    row_list = list(rows)
    if not row_list:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Ordered list of unique column names across all rows
    fieldnames: list[str] = []
    # Track seen keys to preserve first-appearance column order
    seen: set[str] = set()
    for row in row_list:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        # DictWriter fills any missing keys with an empty string
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(row_list)
