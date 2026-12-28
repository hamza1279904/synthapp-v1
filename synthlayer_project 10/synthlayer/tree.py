"""Autoregressive tree-based tabular synthesizer for skewed financial distributions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from synthlayer.profile import ColumnInfo
from synthlayer.synth import SynthConfig, _collapse_rare


class TreeSynthesizer:
    """Sequential decision-tree synthesizer with empirical leaf sampling (prevents exact row copying)."""

    def __init__(self, config: SynthConfig | None = None):
        self.config = config or SynthConfig()
        self.columns_: list[str] = []
        self.order_: list[str] = []
        self.profile_: dict[str, ColumnInfo] = {}
        self.models_: dict[str, dict[str, Any]] = {}
        self.n_fit_: int = 0

    def _encode_features(self, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        if not cols:
            return np.zeros((len(df), 1), dtype=float)
        feats: list[np.ndarray] = []
        for c in cols:
            kind = self.profile_[c].kind
            s = df[c]
            if kind == "numeric":
                v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
                med = np.nanmedian(v) if np.isfinite(v).any() else 0.0
                feats.append(np.where(np.isfinite(v), v, med))
            elif kind == "datetime":
                dt = pd.to_datetime(s, errors="coerce", format="mixed")
                v = np.where(dt.notna(), dt.astype("int64") / 1e9, np.nan)
                med = np.nanmedian(v) if np.isfinite(v).any() else 0.0
                feats.append(np.where(np.isfinite(v), v, med))
            elif kind == "categorical":
                codes = pd.Categorical(s.astype(str)).codes.astype(float)
                feats.append(codes)
        if not feats:
            return np.zeros((len(df), 1), dtype=float)
        return np.column_stack(feats)

    def fit(self, df: pd.DataFrame, profile: dict[str, ColumnInfo]) -> "TreeSynthesizer":
        self.columns_ = list(df.columns)
        self.profile_ = profile
        self.n_fit_ = len(df)
        self.models_ = {}

        rng = np.random.default_rng(self.config.seed)
        modeled = [
            c for c in self.columns_
            if profile[c].kind in ("numeric", "datetime", "categorical") and df[c].notna().any()
        ]
        cats = [c for c in modeled if profile[c].kind == "categorical"]
        nums = [c for c in modeled if profile[c].kind != "categorical"]
        rng.shuffle(cats)
        rng.shuffle(nums)
        self.order_ = cats + nums

        work_df = pd.DataFrame(index=df.index)
        conditioned_cols: list[str] = []

        for col in self.order_:
            info = profile[col]
            s = df[col]
            null_rate = float(s.isna().mean())
            nonnull = s.dropna()

            if info.kind == "numeric":
                vals = pd.to_numeric(nonnull, errors="coerce").dropna()
                y = vals.to_numpy(dtype=float)
                is_int = pd.api.types.is_integer_dtype(s) or (
                    pd.api.types.is_float_dtype(s) and np.all(np.isclose(y, np.round(y)))
                )
                nonneg = bool(np.min(y) >= 0)
                if not conditioned_cols or len(y) < 10:
                    self.models_[col] = {
                        "type": "marginal_num",
                        "vals": y,
                        "null_rate": null_rate,
                        "is_int": is_int,
                        "nonneg": nonneg,
                    }
                else:
                    X = self._encode_features(work_df.loc[vals.index], conditioned_cols)
                    min_leaf = max(5, len(y) // 40)
                    reg = DecisionTreeRegressor(min_samples_leaf=min_leaf, max_depth=8, random_state=self.config.seed)
                    reg.fit(X, y)
                    leaf_ids = reg.apply(X)
                    leaf_pools: dict[int, np.ndarray] = {}
                    for lid in np.unique(leaf_ids):
                        leaf_pools[int(lid)] = y[leaf_ids == lid]
                    self.models_[col] = {
                        "type": "tree_num",
                        "tree": reg,
                        "leaf_pools": leaf_pools,
                        "fallback_vals": y,
                        "null_rate": null_rate,
                        "is_int": is_int,
                        "nonneg": nonneg,
                    }
                work_df[col] = pd.to_numeric(s, errors="coerce")
                conditioned_cols.append(col)

            elif info.kind == "datetime":
                dt = pd.to_datetime(nonnull, errors="coerce", format="mixed").dropna()
                y = dt.astype("int64").to_numpy(dtype=float) / 1e9
                if not conditioned_cols or len(y) < 10:
                    self.models_[col] = {"type": "marginal_dt", "vals": y, "null_rate": null_rate}
                else:
                    X = self._encode_features(work_df.loc[dt.index], conditioned_cols)
                    min_leaf = max(5, len(y) // 40)
                    reg = DecisionTreeRegressor(min_samples_leaf=min_leaf, max_depth=8, random_state=self.config.seed)
                    reg.fit(X, y)
                    leaf_ids = reg.apply(X)
                    leaf_pools = {int(lid): y[leaf_ids == lid] for lid in np.unique(leaf_ids)}
                    self.models_[col] = {
                        "type": "tree_dt",
                        "tree": reg,
                        "leaf_pools": leaf_pools,
                        "fallback_vals": y,
                        "null_rate": null_rate,
                    }
                work_df[col] = pd.to_datetime(s, errors="coerce", format="mixed")
                conditioned_cols.append(col)

            elif info.kind == "categorical":
                is_bool = pd.api.types.is_bool_dtype(s)
                is_num_cat = pd.api.types.is_numeric_dtype(s) and not is_bool
                if is_bool or is_num_cat:
                    cleaned = nonnull
                else:
                    cleaned = _collapse_rare(nonnull, self.config.min_category_count)

                vc = cleaned.value_counts(normalize=True)
                classes = vc.index.tolist()
                probs = vc.to_numpy(dtype=float)
                probs = probs / probs.sum()

                if not conditioned_cols or len(classes) < 2 or len(cleaned) < 10:
                    self.models_[col] = {
                        "type": "marginal_cat",
                        "classes": classes,
                        "probs": probs,
                        "null_rate": null_rate,
                        "is_bool": is_bool,
                    }
                else:
                    X = self._encode_features(work_df.loc[cleaned.index], conditioned_cols)
                    min_leaf = max(5, len(cleaned) // 40)
                    clf = DecisionTreeClassifier(min_samples_leaf=min_leaf, max_depth=8, random_state=self.config.seed)
                    clf.fit(X, cleaned.to_numpy())
                    self.models_[col] = {
                        "type": "tree_cat",
                        "tree": clf,
                        "classes": list(clf.classes_),
                        "fallback_classes": classes,
                        "fallback_probs": probs,
                        "null_rate": null_rate,
                        "is_bool": is_bool,
                    }
                full_clean = s.copy()
                if not (is_bool or is_num_cat):
                    allowed_set = set(classes)
                    full_clean = full_clean.map(lambda v: v if pd.isna(v) else (str(v) if str(v) in allowed_set else "OTHER"))
                work_df[col] = full_clean
                conditioned_cols.append(col)

        return self

    def sample(self, n_rows: int | None = None, seed: int | None = None) -> pd.DataFrame:
        n = self.n_fit_ if n_rows is None else int(n_rows)
        rng = np.random.default_rng(self.config.seed if seed is None else seed)

        if n <= 0 or len(self.columns_) == 0:
            return pd.DataFrame(columns=self.columns_)

        synth_work = pd.DataFrame(index=range(n))
        conditioned_cols: list[str] = []

        for col in self.order_:
            m = self.models_[col]
            mtype = m["type"]
            null_rate = m["null_rate"]

            if mtype == "marginal_num":
                sampled = rng.choice(m["vals"], size=n, replace=True).astype(float)
                if m["nonneg"]:
                    sampled = np.maximum(sampled, 0.0)
                if m["is_int"]:
                    sampled = np.round(sampled)
                if null_rate > 0:
                    sampled[rng.uniform(0, 1, size=n) < null_rate] = np.nan
                elif m["is_int"]:
                    sampled = sampled.astype(np.int64)
                synth_work[col] = sampled
                conditioned_cols.append(col)

            elif mtype == "tree_num":
                X = self._encode_features(synth_work, conditioned_cols)
                leaf_ids = m["tree"].apply(X)
                sampled = np.empty(n, dtype=float)
                for i, lid in enumerate(leaf_ids):
                    pool = m["leaf_pools"].get(int(lid), m["fallback_vals"])
                    sampled[i] = rng.choice(pool)
                if m["nonneg"]:
                    sampled = np.maximum(sampled, 0.0)
                if m["is_int"]:
                    sampled = np.round(sampled)
                if null_rate > 0:
                    sampled[rng.uniform(0, 1, size=n) < null_rate] = np.nan
                elif m["is_int"]:
                    sampled = sampled.astype(np.int64)
                synth_work[col] = sampled
                conditioned_cols.append(col)

            elif mtype == "marginal_dt":
                secs = rng.choice(m["vals"], size=n, replace=True)
                dt_ser = pd.to_datetime(np.round(secs * 1e9).astype("int64"))
                if null_rate > 0:
                    arr = dt_ser.to_numpy(dtype="datetime64[ns]", copy=True)
                    arr[rng.uniform(0, 1, size=n) < null_rate] = np.datetime64("NaT")
                    synth_work[col] = pd.Series(arr)
                else:
                    synth_work[col] = dt_ser
                conditioned_cols.append(col)

            elif mtype == "tree_dt":
                X = self._encode_features(synth_work, conditioned_cols)
                leaf_ids = m["tree"].apply(X)
                secs = np.empty(n, dtype=float)
                for i, lid in enumerate(leaf_ids):
                    pool = m["leaf_pools"].get(int(lid), m["fallback_vals"])
                    secs[i] = rng.choice(pool)
                dt_ser = pd.to_datetime(np.round(secs * 1e9).astype("int64"))
                if null_rate > 0:
                    arr = dt_ser.to_numpy(dtype="datetime64[ns]", copy=True)
                    arr[rng.uniform(0, 1, size=n) < null_rate] = np.datetime64("NaT")
                    synth_work[col] = pd.Series(arr)
                else:
                    synth_work[col] = dt_ser
                conditioned_cols.append(col)

            elif mtype == "marginal_cat":
                sampled = rng.choice(m["classes"], size=n, replace=True, p=m["probs"]).astype(object)
                if null_rate > 0:
                    sampled[rng.uniform(0, 1, size=n) < null_rate] = None
                if m["is_bool"] and null_rate == 0:
                    synth_work[col] = sampled.astype(bool)
                else:
                    synth_work[col] = sampled
                conditioned_cols.append(col)

            elif mtype == "tree_cat":
                X = self._encode_features(synth_work, conditioned_cols)
                proba = m["tree"].predict_proba(X)
                classes = m["classes"]
                cum_p = np.cumsum(proba, axis=1)
                u = rng.uniform(0, 1, size=(n, 1))
                idx = np.clip((u > cum_p).sum(axis=1), 0, len(classes) - 1)
                sampled = np.array([classes[i] for i in idx], dtype=object)
                if null_rate > 0:
                    sampled[rng.uniform(0, 1, size=n) < null_rate] = None
                if m["is_bool"] and null_rate == 0:
                    synth_work[col] = sampled.astype(bool)
                else:
                    synth_work[col] = sampled
                conditioned_cols.append(col)

        for col in self.columns_:
            if col in synth_work.columns:
                continue
            info = self.profile_[col]
            if info.kind == "identifier":
                clean = "".join(ch for ch in col.upper() if ch.isalnum())[:8] or "ID"
                vals = np.array([f"SYN_{clean}_{i + 1:05d}" for i in range(n)], dtype=object)
                if info.null_rate > 0:
                    vals[rng.uniform(0, 1, size=n) < info.null_rate] = None
                synth_work[col] = vals
            elif info.kind == "text":
                vals = np.array([f"Synthetic note {i + 1}" for i in range(n)], dtype=object)
                if info.null_rate > 0:
                    vals[rng.uniform(0, 1, size=n) < info.null_rate] = None
                synth_work[col] = vals
            else:
                synth_work[col] = np.full(n, np.nan)

        return synth_work[self.columns_]
