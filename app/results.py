"""Results page: charts read at run time from results/*.json (each with its source)."""

from __future__ import annotations

import os

import altair as alt
import pandas as pd
import streamlit as st

from vi_rag_agent.demo import summary

API_URL = os.environ.get("API_URL", "http://localhost:8000")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
REPO = "https://github.com/itsmarcusduong/vi-rag-agent"


def ci_chart(df: pd.DataFrame, title: str, x_title: str) -> alt.LayerChart:
    order = list(df["system"])
    base = alt.Chart(df).encode(y=alt.Y("system:N", sort=order, title=None))
    bars = base.mark_bar(color="#4c78a8").encode(
        x=alt.X("value:Q", title=x_title, scale=alt.Scale(domain=[0, 1])),
        tooltip=["system", alt.Tooltip("value:Q", format=".3f"), "note", "source"],
    )
    errs = base.mark_rule(color="black").encode(x="ci_low:Q", x2="ci_high:Q")
    labels = base.mark_text(align="left", dx=4).encode(
        x="ci_high:Q", text=alt.Text("value:Q", format=".3f")
    )
    return (bars + errs + labels).properties(title=title, height=32 * len(df))


def results_page() -> None:
    st.title("Measured results")
    st.caption(
        f"Every number is read now from `{RESULTS_DIR}/*.json`, the files committed by real runs "
        f"(hover a bar for its source). Bars show 95% bootstrap confidence intervals. "
        f"Reports: [{REPO}/tree/main/docs/reports]({REPO}/tree/main/docs/reports)."
    )
    try:
        head = summary.headline(RESULTS_DIR)
    except (OSError, KeyError, ValueError) as e:
        st.error(f"Cannot read results from `{RESULTS_DIR}`: {e}")
        return

    c = st.columns(4)
    c[0].metric("Retrieval MRR@10 (validation)", f"{head['retrieval_mrr']['value']:.3f}")
    c[1].metric(
        "Answer F1 with retrieval (held-out)",
        f"{head['rag_f1']['value']:.3f}",
        f"{head['rag_f1']['value'] - head['closed_book_f1']['value']:+.3f} vs no retrieval",
    )
    c[2].metric("Served model overall F1 (held-out)", f"{head['served_overall_f1']['value']:.3f}")
    c[3].metric("Milestones released", "M1-M6")

    st.subheader("1. Retrieval")
    st.altair_chart(
        ci_chart(
            pd.DataFrame(summary.rows(summary.RETRIEVAL, RESULTS_DIR)),
            "MRR@10, validation, 2,653 answerable questions",
            "MRR@10",
        ),
        use_container_width=True,
    )
    st.subheader("2. Does retrieval help the answers?")
    st.altair_chart(
        ci_chart(
            pd.DataFrame(summary.rows(summary.ANSWERING, RESULTS_DIR)),
            "Answer F1, held-out answerable questions, Qwen3.5-9B 4-bit",
            "F1",
        ),
        use_container_width=True,
    )
    st.subheader("3. Systems compared (incl. unanswerable questions)")
    st.altair_chart(
        ci_chart(
            pd.DataFrame(summary.rows(summary.SYSTEMS, RESULTS_DIR)),
            "Overall F1 (SQuAD 2.0 style), held-out, 1,500 questions",
            "overall F1",
        ),
        use_container_width=True,
    )
    st.subheader("4. Served models: quality vs cost (Kaggle T4)")
    served = pd.DataFrame(summary.served_rows(RESULTS_DIR))
    measured = served.dropna(subset=["gpu_gib"])
    scatter = (
        alt.Chart(measured)
        .mark_circle(size=220)
        .encode(
            x=alt.X("gpu_gib:Q", title="GPU memory (GiB)"),
            y=alt.Y("overall_f1:Q", title="overall F1, validation", scale=alt.Scale(zero=False)),
            color=alt.Color("selected:N", title="default in service"),
            tooltip=["system", "overall_f1", "gpu_gib", "p50_s", "source"],
        )
    )
    limit = alt.Chart(pd.DataFrame({"x": [3.5]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
    text = (
        alt.Chart(measured)
        .mark_text(align="left", dx=10)
        .encode(x="gpu_gib:Q", y="overall_f1:Q", text="system:N")
    )
    st.altair_chart((scatter + limit + text).properties(height=320), use_container_width=True)
    st.caption("Dashed line: the 3.5 GiB limit used to pick a model for a 4 GB GPU.")
    st.dataframe(
        served[["system", "overall_f1", "gpu_gib", "p50_s", "selected"]],
        hide_index=True,
        use_container_width=True,
    )


results_page()
