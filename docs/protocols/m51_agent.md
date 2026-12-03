# Protocol M5.1: agent vs plain RAG (issue #44)

Written and merged before any run (ADR-0004). Not to be changed after results exist; any change is an
appended amendment with an ADR, as in M5.

## Questions
1. Does a tool-using agent, which may search again with its own queries and may decline to answer, give
   better answers than plain RAG on the same questions, including questions that have no answer?
2. What does it cost: LLM calls, generated tokens, latency per question?
3. Are the answers grounded in the passages the system saw (faithfulness)?

## Fixed settings (inherited from M5 unless stated)
- **Reader:** `Qwen/Qwen3.5-9B` in 4-bit NF4 (ADR-0007), with `transformers==5.24.0` and
  `bitsandbytes==0.50.2`. Thinking disabled, greedy decoding. The model revision (commit hash) is
  recorded.
- **Retriever:** ADR-0003 hybrid (BM25 + e5-base, RRF k = 10), with passages truncated to 1,200
  characters.
- **Data:** UIT-ViQuAD 2.0 as in M5. The test split has no answers (ADR-0006), so decisions use
  held-out train articles: articles with no passage in validation or test.
- **Question types:** answerable questions, plus **unanswerable** questions (`is_impossible`), which
  M5 left out. Every unanswerable question still has the passage it was written on, which is used as
  its bootstrap cluster.
- **Orchestration:** the agent's control flow is a LangGraph `StateGraph` (`langgraph==1.2.25`) whose
  nodes call the same local generator and retriever as plain RAG. No hosted API is used.
- **Saved per question** (fixes from the M5 report):
  - id, system, prediction, abstained flag, generated tokens, LLM calls, searches, and the ids of
    every passage shown;
  - latency, for the latency subset.

  Question and passage texts are not saved (the dataset is not committed).

## Systems
Each system changes one thing compared with the previous one.

| ID | System | Change |
|---|---|---|
| P0 | Plain RAG, top-3, M5 prompt, at most 48 new tokens | reference (= ADR-0007) |
| P1 | P0 + abstention instruction | may answer "không có câu trả lời" |
| A1 | P1 + agent loop: may run up to 2 extra searches with its own queries before answering | extra retrieval steps |

**P1 system prompt** (the M5 prompt, plus one sentence):
> Bạn là trợ lý hỏi đáp tiếng Việt. Chỉ dùng thông tin trong các đoạn văn được cung cấp. Trả lời bằng một
> cụm từ ngắn, trích nguyên văn từ đoạn văn nếu có thể, không giải thích. Nếu các đoạn văn không chứa câu
> trả lời, chỉ trả lời: không có câu trả lời

**A1 system prompt:**
> Bạn là trợ lý hỏi đáp tiếng Việt. Chỉ dùng thông tin trong các đoạn văn được cung cấp. Nếu các đoạn văn
> chứa câu trả lời, viết đúng một dòng "TRẢ LỜI: <cụm từ ngắn, trích nguyên văn nếu có thể>". Nếu chưa đủ
> thông tin, viết đúng một dòng "TÌM: <truy vấn tìm kiếm mới>" để tìm thêm đoạn văn (tối đa 2 lần). Nếu
> vẫn không có câu trả lời, viết "TRẢ LỜI: không có câu trả lời". Không giải thích.

**How A1 works**

*Graph.* The state holds the question, the passages shown so far, the messages, and the count of
searches. The graph has these nodes:
- `generate`: one LLM call.
- `route`: parses the last output.
  - A line that starts with `TRẢ LỜI:` ends the run, and the text after the prefix is the answer.
  - A line that starts with `TÌM:` goes to `search`, unless 2 searches have already been made.
  - Any other output is taken as the answer.
- `search`: the hybrid retriever runs on the query text and returns the top 3 passages that were not
  shown before. They are appended as a user message, `Kết quả tìm kiếm cho "<truy vấn>":`, numbered
  after the passages already shown.

*Limits.*
- A third search request gets the message "Hết lượt tìm. Trả lời ngay." and one more `generate`. If
  that output also lacks `TRẢ LỜI:`, it is taken as the answer.
- At most 64 new tokens per step, and at most 4 LLM calls per question.

*Starting state.* The first message holds the same top-3 passages as P0 and P1, so A1 starts from
exactly what P1 sees.

*Answer cleaning.* The same as M5 (`clean_answer`) for every system.

*Abstention.* An answer counts as an abstention if its normalised form equals
`không có câu trả lời`.

## Metrics
- **Overall F1 (primary, SQuAD 2.0 style).**
  - Answerable question: F1 of the answer, or 0 if the system abstains.
  - Unanswerable question: 1 if the system abstains, else 0.
  - Overall EM is defined the same way.
- **Components** (reported for every system):
  - answerable F1 and EM;
  - abstention rate on unanswerable questions (higher is better);
  - false-abstention rate on answerable questions (lower is better).
- **Groundedness (automatic):** an answer that is not an abstention is grounded if its normalised
  text is a non-empty substring of the normalised concatenation of all passages shown to the system.
  It is reported as a rate over non-abstained answers.
- **Faithfulness (human).** The labels are fixed before anyone sees which system produced which
  answer.
  - *Sample.* 50 non-abstained held-out answers per system, for the selected plain system and A1,
    drawn with `default_rng(52)`.
  - *Sheet.* A script builds a blind sheet on the author's machine. Systems are shuffled and hidden,
    and each row shows the question, the passages shown and the answer.
  - *Labels.* `supported`, `partial` or `unsupported`, given by the author (Dương Minh Quang).
  - *Committed.* Only question ids, a hidden system token and the labels are committed.
  - *Reported.* Supported rate per system with a Wilson 95% CI, and the agreement between the
    automatic groundedness check and the human `supported` label.
- **Cost:** LLM calls, searches and generated tokens per question (mean).
- **Latency.**
  - *What is timed.* Seconds per question at batch size 1, after 5 warm-up questions, on a fixed
    subset of 200 validation questions. The same subset is used for every system.
  - *What is reported.* p50 and p95.
  - *Throughput* (questions per second) for the batched runs is reported too, but it is not used for
    decisions.
- **Uncertainty:** paired cluster bootstrap over passages, 2,000 resamples, 95% percentile interval.
  A difference whose CI contains 0 is a tie.

## Samples
All samples are drawn once, in this order, with `numpy.random.default_rng(51)`, without replacement:
1. **Validation answerable, 600 questions:** from the M5 validation sample (1,000 questions,
   `default_rng(0)`).
2. **Validation unanswerable, 300 questions:** from all 1,161 unanswerable validation questions.
3. **Held-out answerable, 1,000 questions:** from the M5 held-out sample (2,000 questions).
4. **Held-out unanswerable, 500 questions:** from the unanswerable train questions whose article has
   no passage in validation or test (the same rule as ADR-0006).
5. **Latency subset, 200 questions:** from the 900 validation questions of samples 1 and 2.

The 2:1 mix of answerable to unanswerable questions is close to validation (2,653 : 1,161).

## Reproduction gates (stop with FAILED if either fails)
1. **Retrieval:** hybrid MRR@10 on the full validation set equals 0.8054 within 5e-5
   (`results/m3_ablation.json`).
2. **Generation:** P0 on the full M5 validation sample (1,000 answerable questions, run batched as
   in M5) reproduces the M5 B0 F1 of 0.7624 within 0.003 (`results/m5_generation.json`). The
   tolerance allows for GPU kernel differences between runs.

## Selection on validation (900 questions)
- **Plain system.** The best of P0 and P1 by overall F1 is selected. If the CI of the P1 − P0
  difference contains 0, P0 is kept, because it is the adopted system.
- **A1 on validation.** A1 is reported against the selected plain system for information only. A1
  has no settings that are tuned.

## Decision (held-out, 1,500 questions, run once)
A1 is adopted as the answering system only if both conditions hold:
1. Overall F1 of A1 minus the selected plain system has a 95% CI above 0 on held-out.
2. The p50 latency of A1 is at most 2.0 times that of the selected plain system (latency subset).

Otherwise the selected plain system stays, and an agent is not used. Either way the outcome is
recorded in an ADR.

## Report
Every system and its components are reported, with:
- the cost table and the faithfulness table;
- the gates;
- 30 randomly drawn answers per system (`default_rng(53)`), as ids plus predictions;
- failures and deviations.

The tables are generated by a script from the results file.

## Budget (estimate, not measured)
T4, 4-bit 9B: about 0.66 questions/s batched (M5); batch-size-1 speed and agent steps are not
measured yet. Rough plan, about 5–6 hours in one Kaggle session (12-hour limit):
- gate P0 on 1,000 questions: about 25 minutes;
- P0 and P1 batched on 2,400 questions: about 2 × 60 minutes;
- A1 at batch size 1 on 2,400 questions: about 3 hours;
- latency for 3 systems × 200 questions: about 30 minutes.

## Threats to validity (known before running)
- **The agent's text protocol may be ignored by the model.** The share of outputs without a valid
  prefix is reported.
- **Held-out is not the test split** (ADR-0006).
- **Unanswerable questions in ViQuAD 2.0 are adversarial** (written to look answerable). The
  abstention results may not transfer to real users' questions.
- **The human faithfulness labels come from one annotator, who is also the author.** The labels are
  given blind and before unblinding, and the agreement with the automatic check is reported.
