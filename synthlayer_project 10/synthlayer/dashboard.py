"""AI-assisted BI dashboard builder, local narrative generator, and XSS/formula-safe exporters."""

from __future__ import annotations

import html
import io
import json
import re
from typing import Any, Callable, Iterable

import pandas as pd

from synthlayer.llm import AskError
from synthlayer.profile import ColumnInfo
from synthlayer.sqlguard import SQLRejected, run_sql

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_cell(val: Any) -> Any:
    """Neutralize spreadsheet formula injection characters in string cells."""
    if isinstance(val, str) and val.startswith(FORMULA_PREFIXES):
        return "'" + val
    return val


def _sanitize_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(sanitize_cell)
    return out


def _extract_json_obj(raw: str) -> dict[str, Any]:
    txt = raw.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.DOTALL | re.IGNORECASE)
    if m:
        txt = m.group(1)
    else:
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end > start:
            txt = txt[start : end + 1]
    return json.loads(txt)


def build_dashboard(
    goal: str,
    llm: Any,
    schema: str,
    real_df: pd.DataFrame | dict[str, pd.DataFrame],
    synth_df: pd.DataFrame | dict[str, pd.DataFrame],
    allowed_tables: Iterable[str] = ("data",),
    leak_check: Callable[[str], None] | None = None,
    send_full_synthetic: bool = False,
    glossary: str = "",
    max_repairs: int = 1,
) -> dict[str, Any]:
    """Generate KPI and chart SQL blueprint on synthetic data, then hydrate with real local results."""
    sys_prompt = (
        "You are a BI dashboard architect writing DuckDB SQL.\n"
        "Return ONLY valid JSON with this exact structure:\n"
        '{"title": "...", "subtitle": "...", '
        '"kpis": [{"label": "...", "sql": "SELECT COUNT(*) AS val FROM data", "format": "number"}], '
        '"charts": [{"title": "...", "type": "bar", "sql": "SELECT <group_col>, SUM(<metric_col>) AS total FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT 10"}]}\n'
        "Rules:\n"
        "- Use ONLY columns from the schema below. Never invent column names.\n"
        "- Each KPI SQL must return 1 row and 1 numeric column.\n"
        "- Maximum 6 KPIs and 4 charts. Chart types: bar, line, pie.\n\n"
        f"{schema}"
    )
    if glossary.strip():
        sys_prompt += f"\n\nBusiness rules:\n{glossary.strip()}"

    attachments: list[tuple[str, bytes]] = []
    if send_full_synthetic and isinstance(synth_df, pd.DataFrame):
        attachments.append(("synthetic_data.csv", synth_df.to_csv(index=False).encode("utf-8")))
    elif isinstance(synth_df, pd.DataFrame):
        sys_prompt += f"\n\n5 synthetic sample rows:\n{synth_df.head(5).to_csv(index=False)}"

    user_prompt = f"Build a dashboard for: {goal.strip() or 'Executive financial overview'}"
    if leak_check:
        leak_check(user_prompt)

    raw_reply = llm.generate(sys_prompt, user_prompt, attachments=attachments)
    spec: dict[str, Any] | None = None
    last_err = ""

    for attempt in range(max_repairs + 1):
        try:
            spec = _extract_json_obj(raw_reply)
            break
        except Exception as exc:
            last_err = f"Invalid JSON ({exc}). Raw preview: {raw_reply[:200]!r}"
            if attempt < max_repairs:
                fix_prompt = f"Your output was not valid JSON ({exc}). Return ONLY raw JSON matching the schema."
                if leak_check:
                    leak_check(fix_prompt)
                raw_reply = llm.generate(sys_prompt, fix_prompt, attachments=attachments)

    if spec is None:
        raise AskError(f"Dashboard JSON parse failed: {last_err}")

    kpis_in = spec.get("kpis") or []
    charts_in = spec.get("charts") or []
    if len(kpis_in) > 6:
        raise AskError(f"Too many KPIs ({len(kpis_in)}; maximum is 6).")
    if len(charts_in) > 4:
        raise AskError(f"Too many charts ({len(charts_in)}; maximum is 4).")

    approved = tuple(allowed_tables)
    hydrated_kpis = []
    for k in kpis_in:
        sql = str(k.get("sql", "")).strip()
        try:
            _ = run_sql(synth_df, sql, allowed_tables=approved, max_rows=5)
            r_res = run_sql(real_df, sql, allowed_tables=approved, max_rows=5)
        except (SQLRejected, Exception) as exc:
            raise AskError(f"KPI '{k.get('label', '')}' SQL failed: {exc}") from exc
        if len(r_res) != 1 or r_res.shape[1] < 1:
            raise AskError(f"KPI '{k.get('label', '')}' must return exactly 1 row.")
        val = r_res.iloc[0, 0]
        if isinstance(val, str):
            raise AskError(f"KPI '{k.get('label', '')}' must return a numeric value, got text.")
        hydrated_kpis.append({
            "label": str(k.get("label", "KPI")),
            "value": float(val) if pd.notna(val) else 0.0,
            "format": str(k.get("format", "number")),
            "sql": sql,
        })

    hydrated_charts = []
    for ch in charts_in:
        sql = str(ch.get("sql", "")).strip()
        try:
            _ = run_sql(synth_df, sql, allowed_tables=approved, max_rows=200)
            r_res = run_sql(real_df, sql, allowed_tables=approved, max_rows=200)
        except (SQLRejected, Exception) as exc:
            raise AskError(f"Chart '{ch.get('title', '')}' SQL failed: {exc}") from exc
        hydrated_charts.append({
            "title": str(ch.get("title", "Chart")),
            "type": str(ch.get("type", "bar")).lower(),
            "sql": sql,
            "data": r_res,
        })

    return {
        "title": str(spec.get("title", "Executive Dashboard")),
        "subtitle": str(spec.get("subtitle", "")),
        "kpis": hydrated_kpis,
        "charts": hydrated_charts,
        "narrative": "",
    }


def format_kpi(value: float, fmt: str = "number") -> str:
    if fmt == "currency":
        return f"£{value:,.2f}" if abs(value) < 1000 else f"£{value:,.0f}"
    if fmt == "percent":
        return f"{value:.1f}%"
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value)):,}"
    return f"{value:,.2f}"


def add_local_narrative(dash: dict[str, Any]) -> dict[str, Any]:
    """Generate a deterministic local summary from hydrated real numbers (zero LLM call)."""
    parts: list[str] = []
    for k in dash.get("kpis", []):
        parts.append(f"{k['label']}: {format_kpi(k['value'], k.get('format', 'number'))}")
    for ch in dash.get("charts", []):
        df = ch.get("data")
        if isinstance(df, pd.DataFrame) and not df.empty and df.shape[1] >= 2:
            top_lbl = str(df.iloc[0, 0])
            top_val = df.iloc[0, 1]
            if isinstance(top_val, (int, float)):
                parts.append(f"{ch['title']} leads with {top_lbl} ({top_val:,.2f}).")
    out = dict(dash)
    out["narrative"] = " | ".join(parts)
    return out


def preview_dashboard(dash: dict[str, Any], profile: dict[str, ColumnInfo]) -> list[str]:
    """Warn if any chart table contains identifier columns."""
    warnings: list[str] = []
    id_cols = {c for c, info in profile.items() if info.kind == "identifier"}
    for ch in dash.get("charts", []):
        df = ch.get("data")
        if isinstance(df, pd.DataFrame):
            overlap = set(df.columns) & id_cols
            if overlap:
                warnings.append(f"Chart '{ch['title']}' includes identifier column(s): {sorted(overlap)}.")
    return warnings


def export_html(dash: dict[str, Any]) -> bytes:
    """Export an XSS-escaped standalone HTML dashboard report."""
    esc = html.escape
    kpi_html = "".join(
        f"<div class='kpi'><div class='lbl'>{esc(str(k['label']))}</div>"
        f"<div class='val'>{esc(format_kpi(k['value'], k.get('format', 'number')))}</div></div>"
        for k in dash.get("kpis", [])
    )
    chart_sections: list[str] = []
    for ch in dash.get("charts", []):
        df: pd.DataFrame = ch["data"]
        safe_df = _sanitize_df(df)
        headers = "".join(f"<th>{esc(str(c))}</th>" for c in safe_df.columns)
        rows = "".join(
            "<tr>" + "".join(f"<td>{esc(str(v))}</td>" for v in row) + "</tr>"
            for row in safe_df.itertuples(index=False)
        )
        chart_sections.append(
            f"<h2>{esc(str(ch['title']))}</h2>"
            f"<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>"
        )

    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{esc(str(dash.get('title', 'Dashboard')))}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 2rem; color: #111; }}
.kpis {{ display: flex; gap: 1rem; flex-wrap: wrap; margin: 1.5rem 0; }}
.kpi {{ border: 1px solid #ddd; border-radius: 8px; padding: 1rem 1.25rem; min-width: 160px; }}
.lbl {{ font-size: 0.85rem; color: #555; }}
.val {{ font-size: 1.5rem; font-weight: 700; margin-top: 0.25rem; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 2rem; }}
th, td {{ border: 1px solid #ddd; padding: 0.5rem 0.75rem; text-align: left; }}
th {{ background: #f6f8fa; }}
</style></head><body>
<h1>{esc(str(dash.get('title', 'Dashboard')))}</h1>
<p>{esc(str(dash.get('subtitle', '')))}</p>
<p><em>{esc(str(dash.get('narrative', '')))}</em></p>
<div class="kpis">{kpi_html}</div>
{''.join(chart_sections)}
</body></html>"""
    return doc.encode("utf-8")


def export_excel(dash: dict[str, Any]) -> bytes:
    """Export formula-sanitized Excel workbook with Summary, Chart data, and Audit SQL tabs."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        kpi_rows = [
            {
                "KPI": sanitize_cell(str(k["label"])),
                "Value": k["value"],
                "Formatted": sanitize_cell(format_kpi(k["value"], k.get("format", "number"))),
            }
            for k in dash.get("kpis", [])
        ]
        pd.DataFrame(kpi_rows or [{"Info": "No KPIs"}]).to_excel(writer, sheet_name="KPIs", index=False)

        audit_rows = [
            {"Type": "KPI", "Name": sanitize_cell(str(k["label"])), "SQL": sanitize_cell(str(k["sql"]))}
            for k in dash.get("kpis", [])
        ]
        for idx, ch in enumerate(dash.get("charts", []), 1):
            sheet_name = f"Chart_{idx}"
            _sanitize_df(ch["data"]).to_excel(writer, sheet_name=sheet_name, index=False)
            audit_rows.append({
                "Type": "Chart",
                "Name": sanitize_cell(str(ch["title"])),
                "SQL": sanitize_cell(str(ch["sql"])),
            })

        pd.DataFrame(audit_rows or [{"Info": "No queries"}]).to_excel(writer, sheet_name="Audit_SQL", index=False)

    return buf.getvalue()


def export_synthetic_excel(synth_df: pd.DataFrame) -> bytes:
    """Export formula-sanitized synthetic dataset to Excel."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        _sanitize_df(synth_df).to_excel(writer, sheet_name="Synthetic_Data", index=False)
    return buf.getvalue()
