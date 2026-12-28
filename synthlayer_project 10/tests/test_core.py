"""Comprehensive test suite for SynthLayer v7."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from synthlayer import AskError, PrivacyLayer, SQLRejected, SynthConfig
from synthlayer.chat import chat_turn
from synthlayer.dashboard import add_local_narrative, build_dashboard, export_excel, export_html
from synthlayer.demo import make_loans
from synthlayer.engine import compare_results
from synthlayer.llm import AuditLog, CallableLLM, OllamaLLM
from synthlayer.multitable import MultiTablePrivacyLayer
from synthlayer.profile import profile_dataframe
from synthlayer.sqlguard import validate_sql


@pytest.fixture(scope="module")
def df():
    return make_loans(1200)


@pytest.fixture(scope="module")
def pl(df):
    return PrivacyLayer(df, backend="copula")


def test_profile_flags_identifiers(df):
    p = profile_dataframe(df)
    for c in ("customer_id", "customer_name", "email", "phone"):
        assert p[c].kind == "identifier", c
    assert p["term_months"].kind == "categorical"
    assert p["annual_income"].kind == "numeric"
    assert p["application_date"].kind == "datetime"


def test_all_categories_and_entities_pseudonymized(df, pl):
    assert "London" not in set(pl.real["region"].astype(str))
    assert "London" not in set(pl.synthetic["region"].astype(str))
    assert "REGION_01" in set(pl.real["region"].astype(str))
    assert pl.entity_map["region"]["REGION_01"] == "London"

    for c in ("customer_id", "customer_name", "email", "phone"):
        assert not (set(pl.synthetic[c].astype(str)) & set(df[c].astype(str)))


def test_repeated_stock_entities_stay_grouped():
    dates = pd.to_datetime(["2020-03-31", "2021-03-31", "2022-03-31", "2023-03-31"])
    stocks_df = pd.DataFrame({
        "stock": [f"TICK_{i}" for i in range(15) for _ in range(4)],
        "endDate": list(dates) * 15,
        "revenue": np.repeat(np.geomspace(1e6, 1e9, 15), 4),
    })
    layer = PrivacyLayer(stocks_df, backend="copula")
    assert layer.real["stock"].nunique() == 15
    assert "STOCK_01" in set(layer.real["stock"])
    assert "OTHER" not in set(layer.synthetic["stock"])
    assert layer.synthetic["stock"].nunique() >= 10


def test_fidelity_and_single_disclaimer(pl):
    f = pl.fidelity()
    assert f["holdout"] and f["overall"] >= 80
    assert f["c2st_auc"] < 0.75
    assert f["disclaimer"].count("Not a privacy guarantee") == 1


def test_sqlguard_blocks_attacks():
    assert validate_sql("SELECT region, COUNT(*) FROM data GROUP BY region")
    for bad_sql in [
        "SELECT * FROM data; DROP TABLE data",
        "DELETE FROM data WHERE 1=1",
        "ATTACH DATABASE '/tmp/x.db' AS x",
        "COPY data TO '/tmp/out.csv'",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT getenv('HOME') FROM data",
        "SELECT * FROM secret_table",
    ]:
        with pytest.raises(SQLRejected):
            validate_sql(bad_sql)


def test_compare_results_handles_mixed_date_types():
    r = pd.DataFrame({"endDate": pd.to_datetime(["2022-03-31", "2023-03-31"]), "rev": [100.0, 200.0]})
    s = pd.DataFrame({"endDate": ["2022-03-31", "2023-03-31"], "rev": [105.0, 195.0]})
    comp = compare_results(r, s)
    assert comp["matched_groups"] == 2
    assert comp["avg_rel_diff"] < 0.10


def test_ollama_defaults_and_localhost_guard(tmp_path):
    llm = OllamaLLM(audit=AuditLog(tmp_path / "audit.jsonl"))
    assert llm.model == "gemma3:4b"
    assert llm.num_ctx == 16384
    with pytest.raises(AskError):
        OllamaLLM(base_url="http://evil.example.com:11434")


def test_chat_turn_multi_turn_and_leak_check(df, pl, tmp_path):
    seen = []

    def fake_llm(sys_msg, transcript, attachments=None, code_execution=False):
        seen.append((transcript, attachments))
        return (
            "REGION_01 has higher average annual income.\n"
            "```sql\nSELECT region, AVG(annual_income) AS avg_inc FROM data GROUP BY region\n```"
        )

    audit = AuditLog(tmp_path / "chat.jsonl")
    llm = CallableLLM(fake_llm, audit=audit)
    t1 = chat_turn([], "Explore the data", llm, pl.schema, pl.synthetic, ("data",), pl.leak_check, send_full_synthetic=True)
    assert len(t1.sql_queries) == 1
    assert seen[0][1][0][0] == "synthetic_data.csv"

    mode = os.stat(audit.path).st_mode & 0o777
    assert mode == 0o600

    history = [{"role": "user", "content": "Explore the data"}, {"role": "assistant", "content": t1.reply}]
    t2 = chat_turn(history, "Now break down by region", llm, pl.schema, pl.synthetic, ("data",), pl.leak_check)
    assert "Explore the data" in seen[1][0]

    real_name = str(df["customer_name"].iloc[0])
    with pytest.raises(AskError):
        chat_turn(history, f"Check {real_name}", llm, pl.schema, pl.synthetic, ("data",), pl.leak_check)
    # Unmasked category names like London are auto-masked to REGION_01 before reaching the LLM
    chat_turn(history, "Filter to London", llm, pl.schema, pl.synthetic, ("data",), pl.leak_check, mask_text=pl.mask_user_prompt)
    assert "London" not in seen[-1][0] and "REGION_01" in seen[-1][0]


def test_dashboard_xss_and_formula_sanitization(pl, tmp_path):
    spec = {
        "title": "<script>alert(1)</script> Overview",
        "subtitle": "Clean subtitle",
        "kpis": [{"label": "=SUM(1,2) Total", "sql": "SELECT COUNT(*) AS n FROM data", "format": "number"}],
        "charts": [{"title": "By Region", "type": "bar", "sql": "SELECT region, COUNT(*) AS cnt FROM data GROUP BY region"}],
    }
    llm = CallableLLM(lambda s, u: json.dumps(spec), audit=AuditLog(tmp_path / "dash.jsonl"))
    dash = build_dashboard("Overview", llm, pl.schema, pl.real, pl.synthetic, ("data",), pl.leak_check)
    dash = add_local_narrative(dash)
    html_out = export_html(dash).decode("utf-8")
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    xlsx_bytes = export_excel(dash)
    assert len(xlsx_bytes) > 500


def test_multitable_leak_check(df):
    t1 = df[["customer_id", "region", "annual_income"]].head(80).copy()
    t2 = df[["customer_id", "customer_name", "email"]].head(80).copy()
    mt = MultiTablePrivacyLayer({"loans": t1, "customers": t2}, backend="copula")
    with pytest.raises(AskError):
        mt.leak_check(f"Look up {t2['email'].iloc[0]}")


def test_pandas_copy_on_write_and_nullable_stock_panel():
    prev_cow = getattr(pd.options.mode, "copy_on_write", False)
    try:
        pd.options.mode.copy_on_write = True
        dates = pd.to_datetime(["2019-09-30", "2020-03-31", "2020-09-30", "2021-03-31"])
        df_panel = pd.DataFrame({
            "stock": [f"COMP_{i}" for i in range(25) for _ in range(4)],
            "endDate": [d if (i % 7 != 0 or j != 0) else pd.NaT for i in range(25) for j, d in enumerate(dates)],
            "rev": [float(10**6 * (i + 1) * (j + 1)) for i in range(25) for j in range(4)],
            "rd": [np.nan if (i + j) % 3 == 0 else float(50000 * (i + 1)) for i in range(25) for j in range(4)],
        })
        layer = PrivacyLayer(df_panel, backend="auto")
        assert "OTHER" not in set(layer.synthetic["stock"].dropna())
        assert layer.real["stock"].nunique() == 25
    finally:
        pd.options.mode.copy_on_write = prev_cow


def test_short_stock_tickers_do_not_false_positive_leak_check():
    dates = pd.to_datetime(["2020-03-31", "2021-03-31", "2022-03-31", "2023-03-31"])
    tickers = ["AAPL", "MSFT", "ARM", "INC", "CAT", "LOW", "DATA", "COST", "NET", "CASH", "WELL"]
    df_stocks = pd.DataFrame({
        "stock": [t for t in tickers for _ in range(4)],
        "endDate": list(dates) * len(tickers),
        "totalRevenue": np.repeat(np.geomspace(1e7, 1e10, len(tickers)), 4),
        "netIncome": np.repeat(np.geomspace(1e6, 1e9, len(tickers)), 4),
        "costOfRevenue": np.repeat(np.geomspace(5e6, 5e9, len(tickers)), 4),
    })
    layer = PrivacyLayer(df_stocks, backend="copula")
    # Outbound schema + prompt must NOT false-positive on 'income', 'categorical', 'data', 'endDate', etc.
    sys_p, atts = layer._build_context(send_full_synthetic=False)
    layer.leak_check(f"{sys_p}\nCompare net cash flow, netIncome, and totalRevenue across stocks")
    # Typing real ticker AAPL is auto-masked to STOCK_01 before leaving the laptop
    masked_q = layer.mask_user_prompt("Show revenue for AAPL")
    assert "AAPL" not in masked_q and "STOCK_01" in masked_q
    # Conceptual question without SQL works cleanly in ask()
    text_llm = CallableLLM(lambda s, u: "This table tracks quarterly financial metrics across 11 masked stocks.")
    ans = layer.ask("What is this dataset about?", text_llm)
    assert ans.sql == "" and "11 masked stocks" in ans.explanation
