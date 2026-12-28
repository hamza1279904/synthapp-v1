"""AST-level SQL validator (sqlglot) and locked-down in-memory DuckDB sandbox."""

from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

try:
    import sqlglot
    from sqlglot import exp
except ImportError:  # pragma: no cover
    sqlglot = None  # type: ignore
    exp = None  # type: ignore

try:
    import duckdb
except ImportError:  # pragma: no cover
    duckdb = None  # type: ignore


class SQLRejected(Exception):
    """Raised when an AI-generated SQL query fails sandbox validation."""


BLOCKED_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|ATTACH|DETACH|PRAGMA|COPY|CALL|LOAD|INSTALL|SET|VACUUM|REPLACE|TRUNCATE|GRANT|REVOKE)\b",
    re.IGNORECASE,
)

BLOCKED_FUNCS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "read_text", "read_blob", "parquet_scan", "sqlite_scan", "postgres_scan",
    "mysql_scan", "glob", "getenv", "duckdb_settings", "duckdb_secrets",
    "duckdb_databases", "duckdb_extensions", "http_get", "http_post",
    "load_extension", "install_extension", "system", "shell",
}


def validate_sql(sql: str, allowed_tables: Iterable[str] = ("data",)) -> str:
    """Validate that SQL is a single read-only SELECT referencing only approved tables and safe functions."""
    if not sql or not sql.strip():
        raise SQLRejected("Empty SQL query.")

    cleaned = sql.strip().rstrip(";").strip()
    if ";" in cleaned:
        raise SQLRejected("Multiple SQL statements are not allowed.")

    if BLOCKED_KEYWORDS.search(cleaned):
        m = BLOCKED_KEYWORDS.search(cleaned)
        raise SQLRejected(f"Blocked SQL keyword: {m.group(0).upper()}")

    allowed_set = {t.lower() for t in allowed_tables}

    if sqlglot is not None and exp is not None:
        try:
            parsed = sqlglot.parse(cleaned, read="duckdb")
        except Exception as exc:
            raise SQLRejected(f"SQL parse error: {exc}") from exc

        if len(parsed) != 1 or parsed[0] is None:
            raise SQLRejected("Exactly one SQL statement is required.")

        stmt = parsed[0]
        if not isinstance(stmt, exp.Select):
            raise SQLRejected(f"Only SELECT queries are allowed (got {type(stmt).__name__}).")

        cte_names = {
            cte.alias_or_name.lower()
            for cte in stmt.find_all(exp.CTE)
            if cte.alias_or_name
        }

        for tbl in stmt.find_all(exp.Table):
            tname = (tbl.name or "").lower()
            if not tname:
                raise SQLRejected("Unnamed table reference is not allowed.")
            if tbl.db or tbl.catalog:
                raise SQLRejected(f"External schema/catalog access is blocked: {tbl.sql()}")
            if tname not in allowed_set and tname not in cte_names:
                raise SQLRejected(f"Unauthorized table '{tbl.name}'. Allowed: {sorted(allowed_set)}")

        for fn in stmt.find_all(exp.Func):
            fname = (fn.sql_name() or "").lower()
            if fname in BLOCKED_FUNCS:
                raise SQLRejected(f"Blocked function: {fname}")

        for anon in stmt.find_all(exp.Anonymous):
            fname = (anon.name or "").lower()
            if fname in BLOCKED_FUNCS:
                raise SQLRejected(f"Blocked function: {fname}")
    else:
        upper = cleaned.upper()
        if not (upper.startswith("SELECT") or upper.startswith("WITH")):
            raise SQLRejected("Only SELECT queries are allowed.")
        for bad in BLOCKED_FUNCS:
            if re.search(rf"\b{re.escape(bad)}\b", cleaned, re.I):
                raise SQLRejected(f"Blocked function: {bad}")
        cte_names = {m.group(1).lower() for m in re.finditer(r"\b([a-zA-Z_][\w]*)\s+AS\s*\(", cleaned, re.I)}
        for m in re.finditer(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][\w.]*)", cleaned, re.I):
            tname = m.group(1).lower()
            if "." in tname or (tname not in allowed_set and tname not in cte_names):
                raise SQLRejected(f"Unauthorized table '{m.group(1)}'. Allowed: {sorted(allowed_set)}")

    return cleaned


def run_sql(
    tables: pd.DataFrame | dict[str, pd.DataFrame],
    sql: str,
    allowed_tables: Iterable[str] = ("data",),
    max_rows: int = 5000,
) -> pd.DataFrame:
    """Execute validated read-only SQL in a locked-down in-memory DuckDB instance."""
    if isinstance(tables, pd.DataFrame):
        table_map = {"data": tables}
    else:
        table_map = dict(tables)

    approved = tuple(allowed_tables) if allowed_tables else tuple(table_map.keys())
    clean_sql = validate_sql(sql, allowed_tables=approved)

    if duckdb is None:
        raise RuntimeError("duckdb is not installed. Run: pip install duckdb")

    conn = duckdb.connect(":memory:")
    try:
        for name, df in table_map.items():
            if name.lower() in {a.lower() for a in approved}:
                conn.register(name, df)

        conn.execute("SET enable_external_access = false;")
        try:
            conn.execute("SET lock_configuration = true;")
        except Exception:
            pass

        wrapped = f"SELECT * FROM ({clean_sql}) AS _synthlayer_q LIMIT {int(max_rows)}"
        return conn.execute(wrapped).df()
    finally:
        conn.close()
