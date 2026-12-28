"""Core PrivacyLayer engine: pseudonymization, synthesis selection, leak prevention, and local hydration."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from synthlayer.fidelity import evaluate_fidelity
from synthlayer.llm import AskError
from synthlayer.profile import ColumnInfo, profile_dataframe, schema_text
from synthlayer.shadow import run_shadow_attack
from synthlayer.sqlguard import SQLRejected, run_sql
from synthlayer.synth import CopulaSynthesizer, SynthConfig
from synthlayer.tree import TreeSynthesizer

MIN_ROWS_FOR_HOLDOUT = 40
SQL_BLOCK_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def extract_sql_blocks(text: str) -> list[str]:
    blocks = [m.group(1).strip() for m in SQL_BLOCK_RE.finditer(text) if m.group(1).strip()]
    if blocks:
        return blocks
    for line in text.splitlines():
        s = line.strip()
        if s.upper().startswith(("SELECT ", "WITH ")):
            return [s.rstrip(";")]
    return []


def _pseudonymize_all_categories(
    real: pd.DataFrame, profile: dict[str, ColumnInfo]
) -> tuple[pd.DataFrame, dict[str, dict[str, str]], list[str]]:
    """Rename ALL string/object categorical values (even frequent ones like 'London')
    in the local dataframe to consistent pseudonyms (REGION_01, STOCK_0001, ...)."""
    out = real.copy()
    entity_map: dict[str, dict[str, str]] = {}
    notes: list[str] = []
    bool_like = {"true", "false", "yes", "no", "y", "n", "0", "1"}

    for c, info in profile.items():
        if info.kind != "categorical" or c not in out.columns:
            continue
        if pd.api.types.is_bool_dtype(out[c]) or pd.api.types.is_numeric_dtype(out[c]):
            continue

        nonnull = out[c].dropna()
        if len(nonnull) == 0:
            continue

        as_str = nonnull.astype(str)
        if {v.strip().lower() for v in as_str.unique()}.issubset(bool_like):
            continue

        vc = as_str.value_counts()
        ordered_vals = [v for v in vc.index.tolist() if v.upper() != "OTHER"]
        if len(ordered_vals) < 1:
            continue

        clean = "".join(ch for ch in str(c).upper() if ch.isalnum())[:10]
        prefix = clean if clean and not clean[0].isdigit() else "GROUP"
        width = 4 if len(ordered_vals) >= 20 else 2

        real_to_pseudo = {
            orig: f"{prefix}_{i + 1:0{width}d}" for i, orig in enumerate(ordered_vals)
        }
        entity_map[c] = {pseudo: orig for orig, pseudo in real_to_pseudo.items()}

        new_col = out[c].astype(object).copy()
        new_col.loc[nonnull.index] = [
            real_to_pseudo.get(v, orig_v) for v, orig_v in zip(as_str, nonnull)
        ]
        out[c] = new_col

        first_lbl = f"{prefix}_{1:0{width}d}"
        notes.append(
            f"Column '{c}': renamed all {len(ordered_vals)} categories (including frequent ones) "
            f"to consistent IDs ({first_lbl}..) in both local and synthetic data."
        )

    return out, entity_map, notes


def _preserve_subcategories(
    real: pd.DataFrame, synth: pd.DataFrame, profile: dict[str, ColumnInfo]
) -> tuple[pd.DataFrame, list[str]]:
    """Keep survived common pseudonyms (e.g. REGION_01) intact, and split collapsed OTHER
    buckets into coherent synthetic subcategories continuing the numbering (REGION_03, ...)."""
    notes: list[str] = []
    out = synth.copy()
    rng = np.random.default_rng(42)

    num_cols = [c for c, info in profile.items() if info.kind == "numeric" and c in out.columns]
    dt_cols = [c for c, info in profile.items() if info.kind == "datetime" and c in out.columns]

    for c, info in profile.items():
        if info.kind != "categorical" or c not in out.columns:
            continue
        if pd.api.types.is_bool_dtype(out[c]) or pd.api.types.is_numeric_dtype(out[c]):
            continue

        r_ser = real[c].dropna().astype(str)
        s_ser = out[c].dropna().astype(str)
        if len(r_ser) == 0 or len(s_ser) == 0:
            continue

        survived = {v for v in s_ser.unique() if v.upper() != "OTHER"}
        rare_real_counts = r_ser[~r_ser.isin(survived) & (r_ser.str.upper() != "OTHER")].value_counts()

        other_mask = out[c].notna() & (out[c].astype(str).str.upper() == "OTHER")
        other_idx = np.flatnonzero(other_mask.to_numpy())

        if len(rare_real_counts) < 2 or len(other_idx) < 4:
            continue

        real_other_frac = (r_ser.str.upper() == "OTHER").mean()
        if real_other_frac >= 0.25 and len(survived) > 0:
            continue

        sub = out.iloc[other_idx]
        if num_cols:
            scaled = []
            for nc in num_cols:
                v = pd.to_numeric(sub[nc], errors="coerce").to_numpy(dtype=float)
                med = np.nanmedian(v) if np.isfinite(v).any() else 0.0
                iqr = (np.nanpercentile(v, 75) - np.nanpercentile(v, 25)) if np.isfinite(v).any() else 1.0
                scale = iqr if (np.isfinite(iqr) and iqr > 0) else (np.nanstd(v) or 1.0)
                scaled.append(np.where(np.isfinite(v), (v - med) / scale, 0.0))
            score = np.nanmedian(np.vstack(scaled), axis=0) + rng.normal(0, 0.15, size=len(other_idx))
            ordered_other_idx = other_idx[np.argsort(score, kind="mergesort")]
        else:
            ordered_other_idx = rng.permutation(other_idx)

        real_sizes = rare_real_counts.to_numpy()
        clean = "".join(ch for ch in str(c).upper() if ch.isalnum())[:10]
        prefix = clean if clean and not clean[0].isdigit() else "GROUP"
        total_cats = r_ser[r_ser.str.upper() != "OTHER"].nunique()
        width = 4 if total_cats >= 20 else 2

        start_num = len(survived) + 1
        for sv in survived:
            m = re.search(r"_(\d+)$", sv)
            if m:
                start_num = max(start_num, int(m.group(1)) + 1)

        labels = np.empty(len(ordered_other_idx), dtype=object)
        pos, grp_num = 0, start_num
        while pos < len(ordered_other_idx):
            sz = int(rng.choice(real_sizes))
            end = min(pos + max(1, sz), len(ordered_other_idx))
            labels[pos:end] = f"{prefix}_{grp_num:0{width}d}"
            pos = end
            grp_num += 1

        col_vals = out[c].astype(object).to_numpy(copy=True)
        col_vals[ordered_other_idx] = labels
        out[c] = col_vals

        if len(survived) == 0 and dt_cols:
            out = out.sort_values([c, dt_cols[0]], kind="mergesort", na_position="last").reset_index(drop=True)

        first_lbl = f"{prefix}_{start_num:0{width}d}"
        notes.append(
            f"Column '{c}': kept {len(survived)} common categories and split {len(rare_real_counts)} rare "
            f"subcategories into {grp_num - start_num} synthetic groups ({first_lbl}..)."
        )

    return out, notes


def compare_results(real_res: pd.DataFrame, synth_res: pd.DataFrame) -> dict[str, Any]:
    """Safely compare real vs. synthetic SQL query outputs, normalizing datetime/date types before merging."""
    if real_res.empty and synth_res.empty:
        return {"verdict": "Both queries returned 0 rows.", "row_diff": 0}
    if real_res.empty or synth_res.empty:
        return {
            "verdict": f"Row count mismatch (real={len(real_res)}, synthetic={len(synth_res)}).",
            "row_diff": abs(len(real_res) - len(synth_res)),
        }

    r = real_res.copy()
    s = synth_res.copy()

    for col in list(set(r.columns) & set(s.columns)):
        r_is_dt = pd.api.types.is_datetime64_any_dtype(r[col])
        s_is_dt = pd.api.types.is_datetime64_any_dtype(s[col])
        if r_is_dt or s_is_dt:
            r[col] = pd.to_datetime(r[col], errors="coerce").dt.strftime("%Y-%m-%d").fillna(r[col].astype(str))
            s[col] = pd.to_datetime(s[col], errors="coerce").dt.strftime("%Y-%m-%d").fillna(s[col].astype(str))

    common_cols = [c for c in r.columns if c in s.columns]
    num_cols = [c for c in common_cols if pd.api.types.is_numeric_dtype(r[c]) and pd.api.types.is_numeric_dtype(s[c])]
    key_cols = [c for c in common_cols if c not in num_cols]

    if key_cols and num_cols:
        for kc in key_cols:
            r[kc] = r[kc].astype(str)
            s[kc] = s[kc].astype(str)
        merged = pd.merge(r, s, on=key_cols, suffixes=("_real", "_synth"), how="inner")
        if not merged.empty:
            nc = num_cols[0]
            rv = pd.to_numeric(merged[f"{nc}_real"], errors="coerce")
            sv = pd.to_numeric(merged[f"{nc}_synth"], errors="coerce")
            rel_err = float(np.nanmean(np.abs(rv - sv) / np.maximum(np.abs(rv), 1.0)))
            return {
                "verdict": f"Matched {len(merged)} groups; avg relative difference on '{nc}' is {rel_err:.1%}.",
                "matched_groups": len(merged),
                "avg_rel_diff": round(rel_err, 4),
            }

    return {
        "verdict": f"Real returned {len(r)} rows; synthetic returned {len(s)} rows.",
        "row_diff": abs(len(r) - len(s)),
    }


@dataclass
class AskResult:
    question: str
    sql: str
    explanation: str
    real: pd.DataFrame
    synthetic: pd.DataFrame
    comparison: dict[str, Any]
    repaired: bool = False


class PrivacyLayer:
    """End-to-end local privacy proxy: profiling, pseudonymization, synthesis, attack audit, and local SQL."""

    def __init__(
        self,
        real: pd.DataFrame,
        backend: str = "auto",
        config: SynthConfig | None = None,
        n_rows: int | None = None,
    ):
        if config is None:
            config = SynthConfig(backend=backend)
        else:
            config.backend = backend

        self.config = config
        self.raw_real = real.copy()
        self.prep_notes: list[str] = []
        self.profile: dict[str, ColumnInfo] = profile_dataframe(self.raw_real, min_cat=config.min_category_count)

        self.real, self.entity_map, loc_notes = _pseudonymize_all_categories(self.raw_real, self.profile)
        self.prep_notes.extend(loc_notes)

        # Common English / financial / SQL words so single-word company names like "Target", "Best",
        # "Total", "First", "Global", "One", "Net", "Cash" in lowercase prose aren't mangled
        common_words = {
            "data", "table", "select", "from", "where", "group", "order", "limit", "with",
            "sum", "avg", "min", "max", "count", "case", "when", "then", "else", "end",
            "and", "or", "not", "null", "true", "false", "all", "any", "for", "are", "the",
            "one", "two", "new", "now", "out", "per", "row", "rows", "use", "set", "key",
            "low", "high", "top", "yes", "can", "may", "via", "only", "each", "both",
            "into", "more", "most", "some", "such", "than", "that", "this", "your", "what",
            "which", "show", "give", "find", "list", "tell", "explain", "compare", "total",
            "best", "worst", "first", "last", "next", "main", "open", "safe", "well", "net",
            "cash", "cost", "price", "value", "share", "stock", "stocks", "region", "regions",
            "income", "revenue", "profit", "margin", "growth", "rate", "loan", "loans",
            "amount", "date", "year", "month", "quarter", "average", "median", "summary",
            "overview", "trend", "trends", "report", "chart", "metric", "metrics", "column",
            "columns", "dataset", "file", "analysis", "analyze", "general", "national",
            "american", "british", "global", "international", "united", "royal", "standard",
            "capital", "first", "premier", "prime", "target", "block", "square", "snap",
            "box", "gap", "visa", "ford", "discovery", "progressive", "principal", "pioneer",
            "marathon", "noble", "energy", "power", "water", "health", "care", "life", "bank",
        }
        for col_name in self.raw_real.columns:
            for part in re.split(r"[^a-zA-Z0-9]+", str(col_name).lower()):
                if part:
                    common_words.add(part)

        # 1. Strict PII identifier tokens (emails, customer IDs, phone numbers, full names) -> ALWAYS BLOCK
        self._pii_tokens: set[str] = set()
        self._pii_to_col: dict[str, str] = {}
        for col, info in self.profile.items():
            if info.kind == "identifier" and col in self.raw_real.columns:
                for val in self.raw_real[col].dropna().astype(str):
                    tok = val.strip()
                    low = tok.lower()
                    if len(tok) >= 4 and low not in common_words:
                        self._pii_tokens.add(low)
                        self._pii_to_col[low] = col

        if self._pii_tokens:
            esc_pii = [re.escape(t) for t in sorted(self._pii_tokens, key=len, reverse=True)]
            self._pii_re: re.Pattern[str] | None = re.compile(
                r"(?<![A-Za-z0-9_])(?:" + "|".join(esc_pii) + r")(?![A-Za-z0-9_])",
                re.IGNORECASE,
            )
        else:
            self._pii_re = None

        # 2. Pseudonymized entity/category lookup -> AUTO-MASK in user prompts (e.g. AAPL -> STOCK_01)
        self._pseudo_ci: dict[str, str] = {}
        self._pseudo_cs: dict[str, str] = {}
        for col, orig_map in self.entity_map.items():
            for pseudo_id, orig_val in orig_map.items():
                tok = str(orig_val).strip()
                low = tok.lower()
                if len(tok) < 3 or tok.isdigit():
                    continue
                if tok.isupper() and any(ch.isalpha() for ch in tok):
                    self._pseudo_cs[tok] = pseudo_id
                elif low not in common_words:
                    self._pseudo_ci[low] = pseudo_id

        if self._pseudo_ci:
            esc_ci = [re.escape(t) for t in sorted(self._pseudo_ci.keys(), key=len, reverse=True)]
            self._pseudo_re_ci: re.Pattern[str] | None = re.compile(
                r"(?<![A-Za-z0-9_])(?:" + "|".join(esc_ci) + r")(?![A-Za-z0-9_])",
                re.IGNORECASE,
            )
        else:
            self._pseudo_re_ci = None

        if self._pseudo_cs:
            esc_cs = [re.escape(t) for t in sorted(self._pseudo_cs.keys(), key=len, reverse=True)]
            self._pseudo_re_cs: re.Pattern[str] | None = re.compile(
                r"(?<![A-Za-z0-9_])(?:" + "|".join(esc_cs) + r")(?![A-Za-z0-9_])"
            )
        else:
            self._pseudo_re_cs = None

        n = len(self.real)
        self.holdout_used = n >= MIN_ROWS_FOR_HOLDOUT
        rng = np.random.default_rng(config.seed)
        if self.holdout_used:
            perm = rng.permutation(n)
            cut = int(0.8 * n)
            self._train_df = self.real.iloc[perm[:cut]].reset_index(drop=True)
            self._holdout_df = self.real.iloc[perm[cut:]].reset_index(drop=True)
        else:
            self._train_df = self.real.copy()
            self._holdout_df = self.real.copy()

        candidates = ["copula", "tree"] if config.backend == "auto" else [config.backend]
        best_name = candidates[0]
        best_score = -1e9
        best_fid: dict[str, Any] = {}
        best_shadow: dict[str, Any] = {}

        p_weight = config.privacy_weight_share if config.purpose == "share" else config.privacy_weight_ai

        for cand in candidates:
            model = self._build_model(cand, config)
            model.fit(self._train_df, self.profile)
            cand_synth = model.sample(len(self._holdout_df), seed=config.seed + 11)
            fid = evaluate_fidelity(self._holdout_df, cand_synth, self.profile, holdout_used=self.holdout_used, seed=config.seed)
            shd = run_shadow_attack(
                self._train_df,
                lambda s, c=cand: self._build_model(c, SynthConfig(
                    min_category_count=config.min_category_count,
                    purpose=config.purpose,
                    backend=c,
                    seed=s,
                )),
                self.profile,
                n_targets=min(100, len(self._train_df)),
                n_shadow=6,
                n_perm=150,
                seed=config.seed,
            )
            penalty = p_weight * max(0.0, float(shd.get("mean_effect", 0.0)))
            score = float(fid["overall"]) - penalty
            if score > best_score:
                best_score = score
                best_name = cand
                best_fid = fid
                best_shadow = shd

        self.chosen_backend = best_name
        full_model = self._build_model(best_name, config)
        full_model.fit(self.real, self.profile)
        self.synthesizer = full_model
        self.synthetic = full_model.sample(n_rows, seed=config.seed)
        self.synthetic, sub_notes = _preserve_subcategories(self.real, self.synthetic, self.profile)
        self.prep_notes.extend(sub_notes)

        self.schema = schema_text(self.synthetic, self.profile)
        self._fidelity_report = best_fid
        self._fidelity_report["backend"] = best_name
        self._fidelity_report["shadow_attack"] = best_shadow

        risk = best_shadow.get("risk", "untested")
        if not self.holdout_used or risk in ("high", "untested"):
            self.share_approved = False
        elif config.purpose == "share" and risk == "moderate":
            self.share_approved = False
        else:
            self.share_approved = True

        self._fidelity_report["share_approved"] = self.share_approved

    @staticmethod
    def _build_model(name: str, cfg: SynthConfig):
        if name == "tree":
            return TreeSynthesizer(cfg)
        return CopulaSynthesizer(cfg)

    def fidelity(self) -> dict[str, Any]:
        return dict(self._fidelity_report)

    def mask_user_prompt(self, text: str) -> str:
        """Replace any unmasked category/entity names in user text with their Tab 1 pseudonyms."""
        if not text:
            return text
        out = text
        if self._pseudo_re_cs is not None:
            out = self._pseudo_re_cs.sub(lambda m: self._pseudo_cs[m.group(0)], out)
        if self._pseudo_re_ci is not None:
            out = self._pseudo_re_ci.sub(lambda m: self._pseudo_ci[m.group(0).lower()], out)
        return out

    def leak_check(self, text: str, extra_values: Iterable[str] = ()) -> None:
        """Raise AskError if any real PII identifier appears in outbound text."""
        if not text:
            return
        if self._pii_re is not None:
            m = self._pii_re.search(text)
            if m:
                src_col = self._pii_to_col.get(m.group(0).lower(), "identifier")
                raise AskError(
                    f"Blocked outbound AI request: real PII identifier from column '{src_col}' detected. "
                    "Remove personal names, emails, phone numbers, or customer IDs before sending."
                )
        for extra in extra_values:
            tok = str(extra).strip()
            if len(tok) >= 4:
                pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(tok) + r"(?![A-Za-z0-9_])", re.IGNORECASE)
                if pat.search(text):
                    raise AskError("Blocked outbound AI request: sensitive value detected.")

    def _build_context(self, send_full_synthetic: bool, glossary: str = "") -> tuple[str, list[tuple[str, bytes]]]:
        if send_full_synthetic and not self.share_approved:
            raise AskError("Full synthetic CSV sharing is blocked because privacy/holdout checks did not pass.")

        sys_prompt = (
            "You are a careful financial and data analyst working with DuckDB SQL.\n"
            "Rules:\n"
            "1. Only reference table `data` and columns listed in the schema below.\n"
            "2. If the user asks a data calculation, filtering, ranking, or aggregation question, include ONE read-only SELECT query inside a ```sql ... ``` fenced block followed by a clear explanation.\n"
            "3. If the user asks a conceptual or schema question that does not need a SQL query, answer directly in plain English without inventing SQL.\n\n"
            f"{self.schema}"
        )
        if glossary.strip():
            sys_prompt += f"\n\nBusiness rules / glossary:\n{glossary.strip()}"

        attachments: list[tuple[str, bytes]] = []
        if send_full_synthetic:
            csv_bytes = self.synthetic.to_csv(index=False).encode("utf-8")
            attachments.append(("synthetic_data.csv", csv_bytes))
        else:
            sample_csv = self.synthetic.head(5).to_csv(index=False)
            sys_prompt += f"\n\n5 synthetic sample rows:\n{sample_csv}"

        return sys_prompt, attachments

    def ask(
        self,
        question: str,
        llm: Any,
        send_full_synthetic: bool = False,
        glossary: str = "",
        max_repairs: int = 1,
    ) -> AskResult:
        sys_prompt, attachments = self._build_context(send_full_synthetic=send_full_synthetic, glossary=glossary)
        safe_question = self.mask_user_prompt(question)
        self.leak_check(safe_question)

        reply = llm.generate(sys_prompt, safe_question, attachments=attachments)
        repaired = False
        last_err = ""
        sql = ""

        for attempt in range(max_repairs + 1):
            blocks = extract_sql_blocks(reply)
            if not blocks:
                # Conceptual / plain-English answer (no SQL block requested or needed)
                return AskResult(
                    question=safe_question,
                    sql="",
                    explanation=reply.strip(),
                    real=pd.DataFrame(),
                    synthetic=pd.DataFrame(),
                    comparison={"verdict": "Answered directly without SQL."},
                    repaired=repaired,
                )

            sql = blocks[0]
            try:
                synth_out = run_sql(self.synthetic, sql, allowed_tables=("data",))
                real_out = run_sql(self.real, sql, allowed_tables=("data",))
                comp = compare_results(real_out, synth_out)
                explanation = SQL_BLOCK_RE.sub("", reply).strip()
                return AskResult(
                    question=safe_question,
                    sql=sql,
                    explanation=explanation,
                    real=real_out,
                    synthetic=synth_out,
                    comparison=comp,
                    repaired=repaired,
                )
            except (SQLRejected, Exception) as exc:
                last_err = str(exc)

            if attempt < max_repairs:
                repaired = True
                repair_prompt = (
                    f"Original question: {safe_question}\n"
                    f"Your SQL failed with error: {last_err}\n"
                    "Fix the DuckDB SQL query using only valid columns from `data` and return it in ```sql ... ```."
                )
                self.leak_check(repair_prompt)
                reply = llm.generate(sys_prompt, repair_prompt, attachments=attachments)

        raise AskError(f"Could not produce a valid SQL query: {last_err}")
