"""Holdout statistical fidelity and two-sample classifier evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from synthlayer.profile import ColumnInfo


def _feature_matrix(df: pd.DataFrame, profile: dict[str, ColumnInfo]) -> np.ndarray:
    cols: list[np.ndarray] = []
    for c, info in profile.items():
        if c not in df.columns:
            continue
        if info.kind == "numeric":
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            med = np.nanmedian(v) if np.isfinite(v).any() else 0.0
            cols.append(np.where(np.isfinite(v), v, med))
        elif info.kind == "datetime":
            dt = pd.to_datetime(df[c], errors="coerce", format="mixed")
            v = np.where(dt.notna(), dt.astype("int64") / 1e9, np.nan)
            med = np.nanmedian(v) if np.isfinite(v).any() else 0.0
            cols.append(np.where(np.isfinite(v), v, med))
        elif info.kind == "categorical":
            codes = pd.Categorical(df[c].astype(str)).codes.astype(float)
            cols.append(codes)
    if not cols:
        return np.zeros((len(df), 1), dtype=float)
    return np.column_stack(cols)


def evaluate_fidelity(
    real_holdout: pd.DataFrame,
    synth: pd.DataFrame,
    profile: dict[str, ColumnInfo],
    holdout_used: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare synthetic data against held-out real rows across marginals, correlations, queries, and C2ST."""
    rng = np.random.default_rng(seed)
    marginal_scores: list[float] = []
    num_cols: list[str] = []

    for c, info in profile.items():
        if c not in real_holdout.columns or c not in synth.columns:
            continue
        if info.kind == "numeric":
            r = pd.to_numeric(real_holdout[c], errors="coerce").dropna().to_numpy(dtype=float)
            s = pd.to_numeric(synth[c], errors="coerce").dropna().to_numpy(dtype=float)
            if len(r) >= 5 and len(s) >= 5:
                ks = float(stats.ks_2samp(r, s).statistic)
                marginal_scores.append(max(0.0, 1.0 - ks))
                num_cols.append(c)
        elif info.kind == "datetime":
            r_dt = pd.to_datetime(real_holdout[c], errors="coerce", format="mixed").dropna()
            s_dt = pd.to_datetime(synth[c], errors="coerce", format="mixed").dropna()
            if len(r_dt) >= 5 and len(s_dt) >= 5:
                ks = float(stats.ks_2samp(r_dt.astype("int64"), s_dt.astype("int64")).statistic)
                marginal_scores.append(max(0.0, 1.0 - ks))
        elif info.kind == "categorical":
            r_s = real_holdout[c].dropna().astype(str)
            s_s = synth[c].dropna().astype(str)
            if len(r_s) >= 5 and len(s_s) >= 5:
                r_p = r_s.value_counts(normalize=True)
                s_p = s_s.value_counts(normalize=True)
                all_k = r_p.index.union(s_p.index)
                tvd = 0.5 * float(np.abs(r_p.reindex(all_k, fill_value=0.0) - s_p.reindex(all_k, fill_value=0.0)).sum())
                marginal_scores.append(max(0.0, 1.0 - tvd))

    marginal_acc = float(np.mean(marginal_scores)) if marginal_scores else 0.85

    if len(num_cols) >= 2:
        r_num = real_holdout[num_cols].apply(pd.to_numeric, errors="coerce")
        s_num = synth[num_cols].apply(pd.to_numeric, errors="coerce")
        r_corr = r_num.corr().fillna(0.0).to_numpy()
        s_corr = s_num.corr().fillna(0.0).to_numpy()
        corr_diff = float(np.mean(np.abs(r_corr - s_corr)))
        corr_acc = max(0.0, 1.0 - corr_diff)
    else:
        corr_acc = marginal_acc

    within_hits = 0
    total_q = 0
    if num_cols:
        for _ in range(16):
            nc = str(rng.choice(num_cols))
            r_v = pd.to_numeric(real_holdout[nc], errors="coerce").dropna()
            s_v = pd.to_numeric(synth[nc], errors="coerce").dropna()
            if len(r_v) < 5 or len(s_v) < 5:
                continue
            r_med = float(r_v.median())
            s_med = float(s_v.median())
            iqr = float(r_v.quantile(0.75) - r_v.quantile(0.25))
            tol = max(abs(r_med) * 0.25, iqr * 0.35, 1e-6)
            total_q += 1
            if abs(r_med - s_med) <= tol:
                within_hits += 1
    within_tol = (within_hits / total_q) if total_q > 0 else marginal_acc

    n_c2st = min(len(real_holdout), len(synth), 600)
    if n_c2st >= 20:
        r_sub = real_holdout.sample(n=n_c2st, random_state=seed)
        s_sub = synth.sample(n=n_c2st, random_state=seed + 1)
        Xr = _feature_matrix(r_sub, profile)
        Xs = _feature_matrix(s_sub, profile)
        X = np.vstack([Xr, Xs])
        y = np.array([1] * n_c2st + [0] * n_c2st)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        aucs: list[float] = []
        for tr, te in skf.split(X, y):
            clf = RandomForestClassifier(n_estimators=40, max_depth=5, random_state=seed)
            clf.fit(X[tr], y[tr])
            preds = clf.predict_proba(X[te])[:, 1]
            aucs.append(float(roc_auc_score(y[te], preds)))
        c2st_auc = float(np.mean(aucs))
    else:
        c2st_auc = 0.5

    c2st_bonus = max(0.0, 1.0 - max(0.0, c2st_auc - 0.5) * 1.5)
    overall = round(100.0 * (0.40 * marginal_acc + 0.25 * corr_acc + 0.20 * within_tol + 0.15 * c2st_bonus), 1)

    disclaimer = (
        "Not a privacy guarantee; no differential privacy. All attacks are empirical and can miss leakage. "
        "A 2025 benchmark (Du & Li) found the best-fidelity generators leak most and published attacks are often weak: "
        "this is why selection weighs both. Do not call the output \"anonymous\" or \"GDPR compliant\" "
        "without independent testing and legal advice."
    )

    return {
        "holdout": holdout_used,
        "overall": overall,
        "marginal": round(marginal_acc * 100.0, 1),
        "correlation": round(corr_acc * 100.0, 1),
        "query": {"within_tol": round(within_tol, 3), "checked": total_q},
        "c2st_auc": round(c2st_auc, 3),
        "disclaimer": disclaimer,
    }
