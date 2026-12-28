"""Multi-table privacy wrapper enforcing cross-table PII leak checks and DuckDB isolation."""

from __future__ import annotations

from typing import Any

import pandas as pd

from synthlayer.engine import PrivacyLayer
from synthlayer.sqlguard import run_sql
from synthlayer.synth import SynthConfig


class MultiTablePrivacyLayer:
    """Manage multiple related tables with unified leak protection and cross-table SQL."""

    def __init__(self, tables: dict[str, pd.DataFrame], backend: str = "auto", config: SynthConfig | None = None):
        if not tables:
            raise ValueError("At least one table is required.")
        self.layers: dict[str, PrivacyLayer] = {}
        for name, df in tables.items():
            cfg = SynthConfig(
                min_category_count=(config.min_category_count if config else 10),
                purpose=(config.purpose if config else "ai"),
                backend=backend,
                seed=(config.seed if config else 42),
            )
            self.layers[name] = PrivacyLayer(df, backend=backend, config=cfg)

        self.real_tables = {name: lyr.real for name, lyr in self.layers.items()}
        self.synthetic_tables = {name: lyr.synthetic for name, lyr in self.layers.items()}
        self.allowed_tables = tuple(self.layers.keys())
        self.share_approved = all(lyr.share_approved for lyr in self.layers.values())
        self.schema = "\n\n".join(
            lyr.schema.replace("Table `data`", f"Table `{name}`", 1)
            for name, lyr in self.layers.items()
        )

    def leak_check(self, text: str) -> None:
        for lyr in self.layers.values():
            lyr.leak_check(text)

    def run_local_sql(self, sql: str) -> dict[str, Any]:
        s_out = run_sql(self.synthetic_tables, sql, allowed_tables=self.allowed_tables)
        r_out = run_sql(self.real_tables, sql, allowed_tables=self.allowed_tables)
        return {"real": r_out, "synthetic": s_out}
