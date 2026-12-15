"""Ask page: question -> API /ask -> answer, abstention, highlighted passages, timings."""

from __future__ import annotations

import os

import altair as alt
import pandas as pd
import streamlit as st

from vi_rag_agent.demo import client
from vi_rag_agent.demo.render import highlight_html, timing_rows

API_URL = os.environ.get("API_URL", "http://localhost:8000")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
REPO = "https://github.com/itsmarcusduong/vi-rag-agent"
SAMPLES = [
    "Sông Hồng chảy qua những tỉnh nào?",
    "Thủ đô của Việt Nam là gì?",
    "Nhiệm kỳ của Chủ tịch nước Việt Nam là bao nhiêu năm?",
    "Ai vô địch World Cup 2022?",
]


def ask_page() -> None:
    st.title("Vietnamese RAG question answering")
    st.caption(
        "Hybrid retrieval (BM25 + e5, RRF) over 5,317 Vietnamese Wikipedia passages "
        "(UIT-ViQuAD 2.0, about 2018), then a local LLM answers from the top-3 passages "
        "or abstains."
    )
    try:
        info = client.health(API_URL)
        st.success(
            f"API ready: backend `{info['backend']}`, model `{info['model']}`, "
            f"{info['passages']:,} passages, version {info['version']}",
            icon="✅",
        )
    except client.ApiError as e:
        st.error(f"{e}. Start it with `docker compose up` and wait for it to finish loading.")
        return

    st.write("Try a sample question, or type your own:")
    cols = st.columns(len(SAMPLES))
    clicked = None
    for i, (col, sample) in enumerate(zip(cols, SAMPLES, strict=True)):
        if col.button(sample, key=f"sample{i}", use_container_width=True):
            st.session_state["question"] = sample
            clicked = sample
    with st.form("ask"):
        question = st.text_input("Question (Vietnamese)", key="question", max_chars=500)
        submitted = st.form_submit_button("Ask", type="primary")
    question = clicked or question
    if not (submitted or clicked) or not question.strip():
        st.info(
            "Answers come only from the passages, so questions about today's news are out of scope."
        )
        return

    with st.spinner(
        "Retrieving passages and generating the answer (the first question also loads the model)..."
    ):
        try:
            res = client.ask(API_URL, question.strip())
        except client.ApiError as e:
            st.error(str(e))
            return

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Answer")
        if res["abstained"]:
            st.warning("The system abstained: the passages do not contain the answer.", icon="🤚")
        st.markdown(f"### {res['answer']}")
        st.caption(f"{res['backend']} · {res['model']}")
    with right:
        t = res["timings"]
        st.metric("Total time", f"{t['total_s']:.2f} s")
        chart = (
            alt.Chart(pd.DataFrame(timing_rows(t)))
            .mark_bar()
            .encode(
                x=alt.X("sum(seconds):Q", title="seconds"),
                color=alt.Color("stage:N", sort=["retrieval", "generation"]),
                order=alt.Order("stage:N", sort="descending"),
            )
            .properties(height=70)
        )
        st.altair_chart(chart, use_container_width=True)

    st.subheader("Passages read (answer highlighted)")
    for p in res["passages"]:
        with st.container(border=True):
            st.caption(f"#{p['rank']} · `{p['id']}`")
            st.markdown(
                highlight_html(p["text"], res["answer"], res["abstained"]), unsafe_allow_html=True
            )


ask_page()
