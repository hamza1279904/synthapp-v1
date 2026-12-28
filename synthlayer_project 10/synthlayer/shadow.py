"""Empirical shadow-model membership inference attack evaluation."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from synthlayer.profile import ColumnInfo


def _encode_for_distance(df: pd.DataFrame, profile: dict[str, ColumnInfo]) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    cols: list[np.ndarray] = []
    stats_map: dict[str, tuple[float, float]] = {}

    for c, info in profile.items():
        if c not in df.columns or info.kind not in ("numeric", "datetime", "categorical"):
            continue
        if info.kind == "numeric":
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            iqr = float(np.nanpercentile(v, 75) - np.nanpercentile(v, 25)) if np.isfinite(v).any() else 1.0
            scale = iqr if (np.isfinite(iqr) and iqr > 1e-9) else (float(np.nanstd(v)) or 1.0)
            stats_map[c] = (med, scale)
            cols.append(np.where(np.isfinite(v), (v - med) / scale, 0.0))
        elif info.kind == "datetime":
            dt = pd.to_datetime(df[c], errors="coerce", format="mixed")
            v = np.where(dt.notna(), dt.astype("int64") / 1e9, np.nan)
            med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            scale = float(np.nanstd(v)) if (np.isfinite(v).any() and np.nanstd(v) > 1e-9) else 1.0
            stats_map[c] = (med, scale)
            cols.append(np.where(np.isfinite(v), (v - med) / scale, 0.0))
        elif info.kind == "categorical":
            codes = pd.Categorical(df[c].astype(str)).codes.astype(float)
            scale = float(np.std(codes)) or 1.0
            stats_map[c] = (0.0, scale)
            cols.append(codes / scale)

    if not cols:
        return np.zeros((len(df), 1), dtype=float), stats_map
    return np.column_stack(cols), stats_map


def _apply_encoding(df: pd.DataFrame, profile: dict[str, ColumnInfo], stats_map: dict[str, tuple[float, float]]) -> np.ndarray:
    cols: list[np.ndarray] = []
    for c, info in profile.items():
        if c not in df.columns or c not in stats_map:
            continue
        med, scale = stats_map[c]
        if info.kind == "numeric":
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            cols.append(np.where(np.isfinite(v), (v - med) / scale, 0.0))
        elif info.kind == "datetime":
            dt = pd.to_datetime(df[c], errors="coerce", format="mixed")
            v = np.where(dt.notna(), dt.astype("int64") / 1e9, np.nan)
            cols.append(np.where(np.isfinite(v), (v - med) / scale, 0.0))
        elif info.kind == "categorical":
            codes = pd.Categorical(df[c].astype(str)).codes.astype(float)
            cols.append(codes / scale)
    if not cols:
        return np.zeros((len(df), 1), dtype=float)
    return np.column_stack(cols)


def _min_dists(targets: np.ndarray, pool: np.ndarray) -> np.ndarray:
    if len(pool) == 0:
        return np.ones(len(targets), dtype=float)
    out = np.empty(len(targets), dtype=float)
    pool_sq = np.sum(pool ** 2, axis=1)[None, :]
    for i in range(0, len(targets), 64):
        t_chunk = targets[i : i + 64]
        t_sq = np.sum(t_chunk ** 2, axis=1)[:, None]
        d2 = np.maximum(0.0, t_sq + pool_sq - 2.0 * (t_chunk @ pool.T))
        out[i : i + 64] = np.sqrt(np.min(d2, axis=1))
    return out


def run_shadow_attack(
    real_df: pd.DataFrame,
    make_synth_fn: Callable[[int], Any],
    profile: dict[str, ColumnInfo],
    n_targets: int = 120,
    n_shadow: int = 6,
    n_perm: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Run empirical shadow-model membership inference attack on random 50/50 splits."""
    rng = np.random.default_rng(seed)
    n = len(real_df)
    if n < 40:
        return {
            "tested": False,
            "mean_effect": 0.0,
            "p_value": 1.0,
            "risk": "untested",
            "reason": "Dataset too small for shadow-model split testing.",
        }

    X_all, stats_map = _encode_for_distance(real_df, profile)
    n_t = min(n_targets, n)
    target_idx = rng.choice(n, size=n_t, replace=False)
    X_targets = X_all[target_idx]

    in_dists: list[list[float]] = [[] for _ in range(n_t)]
    out_dists: list[list[float]] = [[] for _ in range(n_t)]

    for s_idx in range(n_shadow):
        perm = rng.permutation(n)
        half = n // 2
        in_set = set(perm[:half].tolist())
        train_df = real_df.iloc[perm[:half]].reset_index(drop=True)
        model = make_synth_fn(seed + 100 + s_idx)
        model.fit(train_df, profile)
        synth_df = model.sample(len(train_df), seed=seed + 200 + s_idx)
        X_synth = _apply_encoding(synth_df, profile, stats_map)
        dists = _min_dists(X_targets, X_synth)

        for j, orig_row in enumerate(target_idx):
            if int(orig_row) in in_set:
                in_dists[j].append(float(dists[j]))
            else:
                out_dists[j].append(float(dists[j]))

    diffs: list[float] = []
    for j in range(n_t):
        if in_dists[j] and out_dists[j]:
            diffs.append(float(np.mean(out_dists[j]) - np.mean(in_dists[j])))

    if not diffs:
        return {"tested": False, "mean_effect": 0.0, "p_value": 1.0, "risk": "untested"}

    diff_arr = np.array(diffs, dtype=float)
    mean_effect = float(np.mean(diff_arr))

    greater = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(diff_arr))
        if float(np.mean(diff_arr * signs)) >= mean_effect:
            greater += 1
    p_value = float((greater + 1) / (n_perm + 1))

    if mean_effect <= 0.04 or p_value > 0.10:
        risk = "none"
    elif mean_effect <= 0.12:
        risk = "low"
    elif mean_effect <= 0.25:
        risk = "moderate"
    else:
        risk = "high"

    return {
        "tested": True,
        "mean_effect": round(mean_effect, 4),
        "p_value": round(p_value, 4),
        "risk": risk,
        "n_targets": len(diffs),
        "n_shadow": n_shadow,
    }
