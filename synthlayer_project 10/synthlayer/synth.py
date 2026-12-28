"""Gaussian Copula tabular synthesizer and configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from synthlayer.profile import ColumnInfo


@dataclass
class SynthConfig:
    min_category_count: int = 10
    purpose: str = "ai"  # "ai" | "share"
    backend: str = "auto"  # "auto" | "copula" | "tree"
    seed: int = 42
    privacy_weight_ai: float = 5.0
    privacy_weight_share: float = 40.0


def _collapse_rare(series: pd.Series, min_count: int) -> pd.Series:
    s = series.astype(str)
    vc = s.value_counts()
    rare = set(vc[vc < min_count].index)
    if not rare:
        return s
    return s.map(lambda v: "OTHER" if v in rare else v)


class CopulaSynthesizer:
    """Fast Gaussian Copula synthesizer preserving marginals, correlations, nulls, and dtypes."""

    def __init__(self, config: SynthConfig | None = None):
        self.config = config or SynthConfig()
        self.columns_: list[str] = []
        self.profile_: dict[str, ColumnInfo] = {}
        self.meta_: dict[str, dict[str, Any]] = {}
        self.corr_: np.ndarray | None = None
        self.n_fit_: int = 0

    def fit(self, df: pd.DataFrame, profile: dict[str, ColumnInfo]) -> "CopulaSynthesizer":
        self.columns_ = list(df.columns)
        self.profile_ = profile
        self.n_fit_ = len(df)
        self.meta_ = {}

        if len(df) == 0:
            self.corr_ = np.zeros((0, 0))
            return self

        rng = np.random.default_rng(self.config.seed)
        latent_cols: list[np.ndarray] = []

        for col in self.columns_:
            info = profile[col]
            s = df[col]
            null_rate = float(s.isna().mean())
            nonnull = s.dropna()

            if info.kind in ("identifier", "text") or len(nonnull) == 0:
                self.meta_[col] = {
                    "kind": info.kind,
                    "null_rate": null_rate,
                    "all_null": len(nonnull) == 0,
                }
                continue

            if info.kind == "numeric":
                vals = pd.to_numeric(nonnull, errors="coerce").dropna().to_numpy(dtype=float)
                if len(vals) == 0:
                    self.meta_[col] = {"kind": "numeric", "null_rate": 1.0, "all_null": True}
                    continue
                is_int = pd.api.types.is_integer_dtype(s) or (
                    pd.api.types.is_float_dtype(s) and np.all(np.isclose(vals, np.round(vals)))
                )
                nonneg = bool(np.min(vals) >= 0)
                sorted_vals = np.sort(vals)

                full_num = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
                valid = np.isfinite(full_num)
                u = np.full(len(df), 0.5)
                if valid.any():
                    ranks = stats.rankdata(full_num[valid], method="average")
                    u[valid] = np.clip(ranks / (valid.sum() + 1.0), 1e-4, 1.0 - 1e-4)
                z = stats.norm.ppf(u)
                z[~valid] = rng.normal(0, 1, size=(~valid).sum())
                latent_cols.append(z)

                self.meta_[col] = {
                    "kind": "numeric",
                    "null_rate": null_rate,
                    "all_null": False,
                    "sorted_vals": sorted_vals,
                    "is_int": is_int,
                    "nonneg": nonneg,
                    "orig_dtype": str(s.dtype),
                }

            elif info.kind == "datetime":
                dt = pd.to_datetime(nonnull, errors="coerce", format="mixed").dropna()
                if len(dt) == 0:
                    self.meta_[col] = {"kind": "datetime", "null_rate": 1.0, "all_null": True}
                    continue
                secs = dt.astype("int64").to_numpy(dtype=float) / 1e9
                sorted_secs = np.sort(secs)

                full_dt = pd.to_datetime(s, errors="coerce", format="mixed")
                valid = full_dt.notna().to_numpy()
                u = np.full(len(df), 0.5)
                if valid.any():
                    s_valid = full_dt[valid].astype("int64").to_numpy(dtype=float) / 1e9
                    ranks = stats.rankdata(s_valid, method="average")
                    u[valid] = np.clip(ranks / (valid.sum() + 1.0), 1e-4, 1.0 - 1e-4)
                z = stats.norm.ppf(u)
                z[~valid] = rng.normal(0, 1, size=(~valid).sum())
                latent_cols.append(z)

                self.meta_[col] = {
                    "kind": "datetime",
                    "null_rate": null_rate,
                    "all_null": False,
                    "sorted_secs": sorted_secs,
                }

            elif info.kind == "categorical":
                is_bool = pd.api.types.is_bool_dtype(s)
                is_num_cat = pd.api.types.is_numeric_dtype(s) and not is_bool
                if is_bool or is_num_cat:
                    collapsed = nonnull
                    vc = collapsed.value_counts(normalize=True)
                else:
                    collapsed = _collapse_rare(nonnull, self.config.min_category_count)
                    vc = collapsed.value_counts(normalize=True)

                cats = vc.index.tolist()
                probs = vc.to_numpy(dtype=float)
                probs = probs / probs.sum()
                cum_probs = np.cumsum(probs)

                cat_to_interval = {}
                prev = 0.0
                for cat, cp in zip(cats, cum_probs):
                    cat_to_interval[cat] = (prev, float(cp))
                    prev = float(cp)

                if is_bool or is_num_cat:
                    full_cat = s
                else:
                    full_cat = s.map(lambda v: v if pd.isna(v) else ("OTHER" if str(v) not in cat_to_interval else str(v)))

                u = np.empty(len(df), dtype=float)
                for i, val in enumerate(full_cat):
                    if pd.isna(val) or val not in cat_to_interval:
                        u[i] = rng.uniform(0.01, 0.99)
                    else:
                        lo, hi = cat_to_interval[val]
                        u[i] = np.clip(rng.uniform(lo, hi), 1e-4, 1.0 - 1e-4)
                z = stats.norm.ppf(u)
                latent_cols.append(z)

                self.meta_[col] = {
                    "kind": "categorical",
                    "null_rate": null_rate,
                    "all_null": False,
                    "cats": cats,
                    "cum_probs": cum_probs,
                    "is_bool": is_bool,
                    "orig_dtype": str(s.dtype),
                }

        if len(latent_cols) == 0:
            self.corr_ = np.zeros((0, 0))
        elif len(latent_cols) == 1:
            self.corr_ = np.ones((1, 1))
        else:
            mat = np.column_stack(latent_cols)
            cmat = np.corrcoef(mat, rowvar=False)
            cmat = np.nan_to_num(cmat, nan=0.0)
            np.fill_diagonal(cmat, 1.0)
            eigvals, eigvecs = np.linalg.eigh(cmat)
            eigvals = np.clip(eigvals, 1e-4, None)
            cmat = eigvecs @ np.diag(eigvals) @ eigvecs.T
            d = np.sqrt(np.diag(cmat))
            cmat = cmat / np.outer(d, d)
            np.fill_diagonal(cmat, 1.0)
            self.corr_ = cmat

        return self

    def sample(self, n_rows: int | None = None, seed: int | None = None) -> pd.DataFrame:
        n = self.n_fit_ if n_rows is None else int(n_rows)
        rng = np.random.default_rng(self.config.seed if seed is None else seed)

        if n <= 0 or len(self.columns_) == 0:
            return pd.DataFrame(columns=self.columns_)

        k = self.corr_.shape[0] if self.corr_ is not None else 0
        if k > 0:
            z_sim = rng.multivariate_normal(np.zeros(k), self.corr_, size=n)
            u_sim = stats.norm.cdf(z_sim)
        else:
            u_sim = np.zeros((n, 0))

        out_data: dict[str, Any] = {}
        latent_idx = 0

        for col in self.columns_:
            m = self.meta_[col]
            kind = m["kind"]
            null_rate = m.get("null_rate", 0.0)

            if kind == "identifier":
                clean = "".join(ch for ch in col.upper() if ch.isalnum())[:8] or "ID"
                vals = np.array([f"SYN_{clean}_{i + 1:05d}" for i in range(n)], dtype=object)
                if null_rate > 0:
                    vals[rng.uniform(0, 1, size=n) < null_rate] = None
                out_data[col] = vals
                continue

            if kind == "text":
                vals = np.array([f"Synthetic note {i + 1}" for i in range(n)], dtype=object)
                if null_rate > 0:
                    vals[rng.uniform(0, 1, size=n) < null_rate] = None
                out_data[col] = vals
                continue

            if m.get("all_null", False):
                out_data[col] = np.full(n, np.nan)
                continue

            u = u_sim[:, latent_idx]
            latent_idx += 1

            if kind == "numeric":
                sorted_vals = m["sorted_vals"]
                q_grid = np.linspace(0.0, 1.0, len(sorted_vals))
                sampled = np.interp(u, q_grid, sorted_vals)
                if m["nonneg"]:
                    sampled = np.maximum(sampled, 0.0)
                if m["is_int"]:
                    sampled = np.round(sampled)
                    if null_rate == 0:
                        out_data[col] = sampled.astype(np.int64)
                        continue
                if null_rate > 0:
                    sampled = sampled.astype(float)
                    sampled[rng.uniform(0, 1, size=n) < null_rate] = np.nan
                out_data[col] = sampled

            elif kind == "datetime":
                sorted_secs = m["sorted_secs"]
                q_grid = np.linspace(0.0, 1.0, len(sorted_secs))
                sampled_secs = np.interp(u, q_grid, sorted_secs)
                dt_series = pd.to_datetime(np.round(sampled_secs * 1e9).astype("int64"))
                if null_rate > 0:
                    arr = dt_series.to_numpy(dtype="datetime64[ns]", copy=True)
                    arr[rng.uniform(0, 1, size=n) < null_rate] = np.datetime64("NaT")
                    out_data[col] = pd.Series(arr)
                else:
                    out_data[col] = dt_series

            elif kind == "categorical":
                cats = m["cats"]
                cum_probs = m["cum_probs"]
                idx = np.searchsorted(cum_probs, u, side="right")
                idx = np.clip(idx, 0, len(cats) - 1)
                sampled = np.array([cats[i] for i in idx], dtype=object)
                if null_rate > 0:
                    sampled[rng.uniform(0, 1, size=n) < null_rate] = None
                if m["is_bool"] and null_rate == 0:
                    out_data[col] = sampled.astype(bool)
                else:
                    out_data[col] = sampled

        return pd.DataFrame(out_data)[self.columns_]
