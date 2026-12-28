"""Automatic column profiling and safe schema formatting."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

ID_NAME_HINTS = (
    "id", "uuid", "guid", "email", "mail", "phone", "mobile", "tel",
    "ssn", "passport", "iban", "account_no", "account_number", "sort_code",
    "customer_name", "full_name", "first_name", "last_name", "surname",
    "address", "postcode", "zip_code", "zipcode", "ni_number",
)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_RE = re.compile(r"^\+?[0-9\s\-().]{8,20}$")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


@dataclass
class ColumnInfo:
    name: str
    kind: str  # "identifier" | "categorical" | "numeric" | "datetime" | "text"
    null_rate: float
    n_unique: int
    dtype: str
    sample_values: list[Any] = field(default_factory=list)
    min_val: Any = None
    max_val: Any = None


def _looks_like_identifier_name(col_name: str) -> bool:
    low = col_name.strip().lower()
    if low in ID_NAME_HINTS:
        return True
    for hint in ID_NAME_HINTS:
        if low.endswith("_" + hint) or low.startswith(hint + "_"):
            return True
    return False


def _looks_like_pii_values(nonnull_str: pd.Series) -> bool:
    if len(nonnull_str) == 0:
        return False
    sample = nonnull_str.iloc[: min(200, len(nonnull_str))]
    email_hits = sample.map(lambda x: bool(EMAIL_RE.match(x.strip()))).mean()
    if email_hits >= 0.5:
        return True
    uuid_hits = sample.map(lambda x: bool(UUID_RE.match(x.strip()))).mean()
    if uuid_hits >= 0.5:
        return True
    phone_hits = sample.map(
        lambda x: bool(PHONE_RE.match(x.strip())) and any(ch in x for ch in "+- ()")
    ).mean()
    if phone_hits >= 0.5:
        return True
    return False


def profile_dataframe(df: pd.DataFrame, min_cat: int = 10) -> dict[str, ColumnInfo]:
    """Classify each column into identifier, datetime, numeric, categorical, or text."""
    result: dict[str, ColumnInfo] = {}

    for col in df.columns:
        s = df[col]
        null_rate = float(s.isna().mean())
        nonnull = s.dropna()
        n_unique = int(nonnull.nunique())
        dtype_str = str(s.dtype)

        if len(nonnull) == 0:
            result[col] = ColumnInfo(
                name=col, kind="categorical", null_rate=1.0, n_unique=0, dtype=dtype_str
            )
            continue

        if pd.api.types.is_datetime64_any_dtype(s):
            dt = pd.to_datetime(nonnull)
            samples = [str(v)[:19] for v in dt.iloc[:5]]
            result[col] = ColumnInfo(
                name=col,
                kind="datetime",
                null_rate=null_rate,
                n_unique=n_unique,
                dtype=dtype_str,
                sample_values=samples,
                min_val=str(dt.min())[:19],
                max_val=str(dt.max())[:19],
            )
            continue

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            if _looks_like_identifier_name(col) and n_unique / len(nonnull) > 0.8:
                result[col] = ColumnInfo(
                    name=col, kind="identifier", null_rate=null_rate, n_unique=n_unique, dtype=dtype_str
                )
                continue
            if pd.api.types.is_integer_dtype(s) and n_unique <= 12 and len(nonnull) >= 40:
                vc = nonnull.value_counts()
                result[col] = ColumnInfo(
                    name=col,
                    kind="categorical",
                    null_rate=null_rate,
                    n_unique=n_unique,
                    dtype=dtype_str,
                    sample_values=vc.index.tolist()[:5],
                )
                continue
            nums = pd.to_numeric(nonnull, errors="coerce").dropna()
            result[col] = ColumnInfo(
                name=col,
                kind="numeric",
                null_rate=null_rate,
                n_unique=n_unique,
                dtype=dtype_str,
                sample_values=[float(v) for v in nums.iloc[:5]],
                min_val=float(nums.min()) if len(nums) else None,
                max_val=float(nums.max()) if len(nums) else None,
            )
            continue

        as_str = nonnull.astype(str)
        sample_str = as_str.iloc[: min(100, len(as_str))]
        if sample_str.map(lambda x: ("-" in x or "/" in x) and len(x) <= 30).mean() >= 0.8:
            parsed = pd.to_datetime(sample_str, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.85:
                full_dt = pd.to_datetime(as_str, errors="coerce", format="mixed").dropna()
                result[col] = ColumnInfo(
                    name=col,
                    kind="datetime",
                    null_rate=null_rate,
                    n_unique=n_unique,
                    dtype=dtype_str,
                    sample_values=[str(v)[:19] for v in full_dt.iloc[:5]],
                    min_val=str(full_dt.min())[:19] if len(full_dt) else None,
                    max_val=str(full_dt.max())[:19] if len(full_dt) else None,
                )
                continue

        if _looks_like_identifier_name(col) or _looks_like_pii_values(as_str):
            result[col] = ColumnInfo(
                name=col, kind="identifier", null_rate=null_rate, n_unique=n_unique, dtype=dtype_str
            )
            continue

        avg_len = float(as_str.str.len().mean())
        avg_words = float(as_str.str.split().str.len().mean())
        unique_ratio = n_unique / max(len(nonnull), 1)

        if unique_ratio > 0.85 and n_unique >= 25 and avg_words <= 4:
            kind = "identifier"
        elif avg_len > 60 or avg_words > 6:
            kind = "text"
        else:
            kind = "categorical"

        samples = [] if kind in ("identifier", "text") else as_str.value_counts().index.tolist()[:5]
        result[col] = ColumnInfo(
            name=col,
            kind=kind,
            null_rate=null_rate,
            n_unique=n_unique,
            dtype=dtype_str,
            sample_values=samples,
        )

    return result


def schema_text(synth_df: pd.DataFrame, profile: dict[str, ColumnInfo], table_name: str = "data") -> str:
    """Render a safe, PII-free schema summary from the synthetic dataframe."""
    lines = [f"Table `{table_name}` ({len(synth_df)} rows):"]
    for col in synth_df.columns:
        info = profile.get(col)
        kind = info.kind if info else "unknown"
        s = synth_df[col].dropna()
        if kind == "numeric" and len(s) > 0:
            nums = pd.to_numeric(s, errors="coerce").dropna()
            if len(nums) > 0:
                lines.append(
                    f"- {col} (numeric, min={nums.min():.4g}, median={nums.median():.4g}, max={nums.max():.4g})"
                )
            else:
                lines.append(f"- {col} (numeric, all null)")
        elif kind == "datetime" and len(s) > 0:
            lines.append(f"- {col} (datetime, range={str(s.min())[:10]} to {str(s.max())[:10]})")
        elif kind == "categorical" and len(s) > 0:
            top = s.astype(str).value_counts().index.tolist()[:8]
            lines.append(f"- {col} (categorical, values={top})")
        else:
            lines.append(f"- {col} ({kind}, synthetic placeholder)")
    return "\n".join(lines)
