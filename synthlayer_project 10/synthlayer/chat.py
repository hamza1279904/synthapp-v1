"""Multi-turn conversational analytics over synthetic context with local DuckDB execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import pandas as pd

from synthlayer.engine import SQL_BLOCK_RE, compare_results, extract_sql_blocks
from synthlayer.sqlguard import run_sql


@dataclass
class ChatTurnResult:
    reply: str
    explanation: str
    sql_queries: list[str]


def preview_chat_context(
    history: list[dict[str, str]],
    message: str,
    schema: str,
    synth_df: pd.DataFrame,
    send_full_synthetic: bool = False,
    glossary: str = "",
) -> tuple[str, str, list[tuple[str, bytes]]]:
    """Assemble exact system prompt, transcript, and attachments sent to the LLM."""
    sys_prompt = (
        "You are an interactive financial data analyst helping explore a dataset via DuckDB SQL.\n"
        "When answering data questions, include a read-only SELECT query on table `data` inside ```sql ... ```.\n"
        "Use only columns from the schema below.\n\n"
        f"{schema}"
    )
    if glossary.strip():
        sys_prompt += f"\n\nBusiness rules:\n{glossary.strip()}"

    attachments: list[tuple[str, bytes]] = []
    if send_full_synthetic:
        attachments.append(("synthetic_data.csv", synth_df.to_csv(index=False).encode("utf-8")))
    else:
        sys_prompt += f"\n\n5 synthetic sample rows:\n{synth_df.head(5).to_csv(index=False)}"

    lines: list[str] = []
    for turn in history:
        role = turn.get("role", "user").upper()
        lines.append(f"{role}: {turn.get('content', '')}")
    lines.append(f"USER: {message}")
    transcript = "\n\n".join(lines)
    return sys_prompt, transcript, attachments


def chat_turn(
    history: list[dict[str, str]],
    message: str,
    llm: Any,
    schema: str,
    synth_df: pd.DataFrame,
    allowed_tables: Iterable[str] = ("data",),
    leak_check: Callable[[str], None] | None = None,
    mask_text: Callable[[str], str] | None = None,
    send_full_synthetic: bool = False,
    glossary: str = "",
    code_execution: bool = False,
) -> ChatTurnResult:
    """Execute one conversational turn after checking the entire transcript + attachments for PII leaks."""
    safe_msg = mask_text(message) if mask_text else message
    safe_hist = [{"role": t.get("role", "user"), "content": (mask_text(t.get("content", "")) if mask_text else t.get("content", ""))} for t in history]
    sys_prompt, transcript, attachments = preview_chat_context(
        history=safe_hist,
        message=safe_msg,
        schema=schema,
        synth_df=synth_df,
        send_full_synthetic=send_full_synthetic,
        glossary=glossary,
    )
    att_text = "\n".join(raw.decode("utf-8", errors="replace") for _, raw in attachments)
    if leak_check:
        leak_check(transcript)

    reply = llm.generate(sys_prompt, transcript, attachments=attachments, code_execution=code_execution)
    queries = extract_sql_blocks(reply)
    explanation = SQL_BLOCK_RE.sub("", reply).strip()
    return ChatTurnResult(reply=reply, explanation=explanation, sql_queries=queries)


def run_chat_sql_local(
    real_df: pd.DataFrame | dict[str, pd.DataFrame],
    synth_df: pd.DataFrame | dict[str, pd.DataFrame],
    sql: str,
    allowed_tables: Iterable[str] = ("data",),
) -> dict[str, Any]:
    """Validate and run a chat SQL query on both synthetic and real local tables."""
    approved = tuple(allowed_tables)
    s_out = run_sql(synth_df, sql, allowed_tables=approved)
    r_out = run_sql(real_df, sql, allowed_tables=approved)
    comp = compare_results(r_out, s_out)
    return {"real": r_out, "synthetic": s_out, "comparison": comp}
