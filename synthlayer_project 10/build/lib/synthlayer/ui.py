"""Browser app: synthlayer ui"""

from __future__ import annotations

import hashlib
import io

import pandas as pd
import streamlit as st

from synthlayer import AskError, PrivacyLayer, SynthConfig
from synthlayer.chat import chat_turn, preview_chat_context, run_chat_sql_local
from synthlayer.dashboard import (
    add_local_narrative,
    build_dashboard,
    export_excel,
    export_html,
    export_synthetic_excel,
    format_kpi,
    preview_dashboard,
)
from synthlayer.demo import make_loans
from synthlayer.llm import AnthropicLLM, AuditLog, GeminiLLM, OllamaLLM, list_ollama_models

st.set_page_config(page_title="SynthLayer", layout="wide")
st.title("SynthLayer")
st.caption("Use AI on your data without sending sensitive data. Everything except the AI call runs locally on this computer.")

with st.sidebar:
    st.header("AI provider")
    provider = st.selectbox("Provider", ["Ollama (fully local)", "Gemini (cloud)", "Anthropic (cloud)"])
    if provider.startswith("Ollama"):
        installed = list_ollama_models()
        if installed:
            default_idx = installed.index("gemma3:4b") if "gemma3:4b" in installed else 0
            model = st.selectbox("Ollama model", installed, index=default_idx)
        else:
            model = st.text_input("Ollama model", "gemma3:4b")
        key = ""
    elif provider.startswith("Gemini"):
        model = st.text_input("Model", "gemini-2.5-flash")
        key = st.text_input("Gemini API key", type="password")
    else:
        model = st.text_input("Model", "claude-sonnet-4-5")
        key = st.text_input("Anthropic API key", type="password")

    glossary = st.text_area(
        "Business rules / glossary (optional)",
        placeholder="e.g. churn = no order in 90 days; margin = price - cost",
    )

    st.header("Privacy settings")
    min_cat = st.slider("Merge categories rarer than", 2, 50, 10)
    purpose_label = st.radio(
        "How much synthetic data will leave this computer?",
        [
            "Schema + 5 fake rows only (synthetic table stays local)",
            "Send FULL synthetic dataset to AI / Export it (stricter privacy)",
        ],
        help="Sending the full synthetic CSV to a cloud AI uses the same stricter privacy rules as exporting it.",
    )
    purpose = "share" if purpose_label.startswith("Send FULL") else "ai"
    backend = st.selectbox(
        "Generator",
        ["auto", "copula", "tree"],
        help="auto = try both, keep the better one on unseen rows",
    )
    st.caption(f"Audit log of everything sent: {AuditLog().path}")


def _make_llm(prov: str, api_key: str, mdl: str):
    if prov.startswith("Ollama"):
        return OllamaLLM(model=mdl)
    if prov.startswith("Gemini"):
        return GeminiLLM(api_key=api_key, model=mdl)
    return AnthropicLLM(api_key=api_key, model=mdl)


def _reset_session_outputs():
    for k in ("pl", "ask_result", "chat_history", "chat_last_sql", "dashboard"):
        st.session_state.pop(k, None)


col_up, col_demo = st.columns([3, 1])
with col_up:
    uploaded = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
with col_demo:
    st.write("")
    st.write("")
    use_demo = st.button("Load built-in demo dataset (4,000 loans)")

if use_demo:
    _reset_session_outputs()
    st.session_state["raw_df"] = make_loans(4000)
    st.session_state["data_sig"] = "demo_loans_4000"

if uploaded is not None:
    raw_bytes = uploaded.getvalue()
    sig = f"{uploaded.name}:{hashlib.sha256(raw_bytes).hexdigest()[:16]}"
    if st.session_state.get("data_sig") != sig:
        _reset_session_outputs()
        if uploaded.name.lower().endswith(".csv"):
            st.session_state["raw_df"] = pd.read_csv(io.BytesIO(raw_bytes))
        else:
            st.session_state["raw_df"] = pd.read_excel(io.BytesIO(raw_bytes))
        st.session_state["data_sig"] = sig

raw_df: pd.DataFrame | None = st.session_state.get("raw_df")
if raw_df is None:
    st.info("Upload a CSV/Excel file above or click **Load built-in demo dataset** to begin.")
    st.stop()

st.caption(f"Loaded **{len(raw_df):,}** rows × **{len(raw_df.columns)}** columns")

settings_sig = (st.session_state.get("data_sig"), min_cat, purpose, backend)
if st.session_state.get("settings_sig") != settings_sig:
    st.session_state.pop("pl", None)
    st.session_state["settings_sig"] = settings_sig

if st.button("Build synthetic data & run privacy audit", type="primary") or "pl" not in st.session_state:
    with st.spinner("Profiling columns, pseudonymizing categories, fitting synthesizer, and running shadow attacks..."):
        cfg = SynthConfig(min_category_count=min_cat, purpose=purpose, backend=backend)
        st.session_state["pl"] = PrivacyLayer(raw_df, backend=backend, config=cfg)

pl: PrivacyLayer = st.session_state["pl"]

tabs = st.tabs([
    "1. Data & Pseudonyms",
    "2. Privacy & Fidelity Report",
    "3. Ask a Question",
    "4. Multi-Turn Chat",
    "5. BI Dashboard & Export",
])

with tabs[0]:
    if pl.prep_notes:
        with st.expander("Automatic privacy transformations applied", expanded=True):
            for note in pl.prep_notes:
                st.write(f"- {note}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Local Data (Pseudonymized for SQL & Dashboards)")
        st.dataframe(pl.real.head(25), use_container_width=True)
    with c2:
        st.subheader("Synthetic Data (Safe Proxy for AI)")
        st.dataframe(pl.synthetic.head(25), use_container_width=True)

    if pl.entity_map:
        with st.expander("Local Decode Key (stays in RAM on this machine only)"):
            st.json(pl.entity_map)

    if pl.share_approved:
        st.download_button(
            "Download Synthetic Excel",
            data=export_synthetic_excel(pl.synthetic),
            file_name="synthetic_data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    else:
        st.warning("Full synthetic export is disabled because privacy/holdout checks did not pass for sharing.")

with tabs[1]:
    fid = pl.fidelity()
    shd = fid.get("shadow_attack", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Overall Fidelity", f"{fid['overall']}/100")
    m2.metric("Marginal Accuracy", f"{fid['marginal']}%")
    m3.metric("Correlation Accuracy", f"{fid['correlation']}%")
    m4.metric("C2ST AUC (ideal 0.50)", f"{fid['c2st_auc']}")

    st.write(f"**Selected generator:** `{fid.get('backend', pl.chosen_backend)}` | **Share approved:** `{pl.share_approved}`")
    st.write(f"**Shadow-model membership attack:** risk=`{shd.get('risk')}`, mean_effect=`{shd.get('mean_effect')}`, p_value=`{shd.get('p_value')}`")
    st.info(fid.get("disclaimer", ""))

with tabs[2]:
    st.caption("Ask either a data question (runs DuckDB SQL locally on your real data) or a conceptual/schema question. Any unmasked stock/region names are auto-replaced with Tab 1 IDs before sending.")
    q = st.text_input("Ask a question about your dataset", placeholder="e.g. Compare average revenue by stock, or explain what columns are in this table")
    send_full_ask = st.checkbox("Send full synthetic CSV with question", value=(purpose == "share"), key="send_full_ask")
    if st.button("Run Question") and q.strip():
        try:
            llm = _make_llm(provider, key, model)
            with st.spinner("Querying AI on synthetic proxy..."):
                res = pl.ask(q, llm, send_full_synthetic=send_full_ask, glossary=glossary)
            st.session_state["ask_result"] = res
        except AskError as exc:
            st.error(str(exc))

    ask_res = st.session_state.get("ask_result")
    if ask_res is not None:
        if ask_res.explanation:
            st.markdown(ask_res.explanation)
        if ask_res.sql:
            st.code(ask_res.sql, language="sql")
            st.caption(ask_res.comparison.get("verdict", ""))
            st.subheader("Real Local Results")
            st.dataframe(ask_res.real, use_container_width=True)

with tabs[3]:
    history = st.session_state.setdefault("chat_history", [])
    send_full_chat = st.checkbox("Attach full synthetic CSV to chat", value=(purpose == "share"), key="send_full_chat")

    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_msg = st.chat_input("Ask a follow-up question...")
    if user_msg:
        with st.expander("Preview exact context before sending"):
            sp, tr, atts = preview_chat_context(history, user_msg, pl.schema, pl.synthetic, send_full_chat, glossary)
            st.text(tr)
        try:
            llm = _make_llm(provider, key, model)
            with st.spinner("Thinking..."):
                turn = chat_turn(
                    history=history,
                    message=user_msg,
                    llm=llm,
                    schema=pl.schema,
                    synth_df=pl.synthetic,
                    leak_check=pl.leak_check,
                    mask_text=pl.mask_user_prompt,
                    send_full_synthetic=send_full_chat,
                    glossary=glossary,
                )
            history.append({"role": "user", "content": user_msg})
            history.append({"role": "assistant", "content": turn.reply})
            if turn.sql_queries:
                local_out = run_chat_sql_local(pl.real, pl.synthetic, turn.sql_queries[0])
                st.session_state["chat_last_sql"] = (turn.sql_queries[0], local_out)
            st.rerun()
        except AskError as exc:
            st.error(str(exc))

    if "chat_last_sql" in st.session_state:
        last_sql, last_out = st.session_state["chat_last_sql"]
        st.subheader("Latest Chat Query — Local Real Results")
        st.code(last_sql, language="sql")
        st.caption(last_out["comparison"].get("verdict", ""))
        st.dataframe(last_out["real"], use_container_width=True)

with tabs[4]:
    goal = st.text_input("Dashboard focus", value="Executive overview with key KPIs and group breakdowns")
    send_full_dash = st.checkbox("Send full synthetic CSV for dashboard design", value=(purpose == "share"), key="send_full_dash")
    if st.button("Generate Dashboard"):
        try:
            llm = _make_llm(provider, key, model)
            with st.spinner("Designing dashboard on synthetic data and hydrating locally..."):
                dash = build_dashboard(
                    goal=goal,
                    llm=llm,
                    schema=pl.schema,
                    real_df=pl.real,
                    synth_df=pl.synthetic,
                    leak_check=pl.leak_check,
                    send_full_synthetic=send_full_dash,
                    glossary=glossary,
                )
                dash = add_local_narrative(dash)
            st.session_state["dashboard"] = dash
        except AskError as exc:
            st.error(str(exc))

    dash = st.session_state.get("dashboard")
    if dash is not None:
        for w in preview_dashboard(dash, pl.profile):
            st.warning(w)
        st.subheader(dash["title"])
        if dash.get("subtitle"):
            st.caption(dash["subtitle"])
        if dash.get("narrative"):
            st.info(dash["narrative"])

        if dash["kpis"]:
            cols = st.columns(len(dash["kpis"]))
            for c_ui, k in zip(cols, dash["kpis"]):
                c_ui.metric(k["label"], format_kpi(k["value"], k.get("format", "number")))

        for ch in dash["charts"]:
            st.markdown(f"**{ch['title']}**")
            df_ch = ch["data"]
            if not df_ch.empty and df_ch.shape[1] >= 2:
                st.bar_chart(df_ch.set_index(df_ch.columns[0])[df_ch.columns[1]])
            st.dataframe(df_ch, use_container_width=True)

        e1, e2 = st.columns(2)
        with e1:
            st.download_button("Export HTML Dashboard", data=export_html(dash), file_name="dashboard.html", mime="text/html")
        with e2:
            st.download_button(
                "Export Excel Workbook",
                data=export_excel(dash),
                file_name="dashboard.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
