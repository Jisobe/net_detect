# ML + RAG Assistant for Wired Network Fault Diagnosis

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6446)
![Ollama](https://img.shields.io/badge/Ollama-Mistral%207B-000000?logo=ollama&logoColor=white)
![uv](https://img.shields.io/badge/uv-DE5FE9?logo=uv&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-D7FF64?logo=ruff&logoColor=black)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white)
![Status: completed course project](https://img.shields.io/badge/status-completed%20course%20project-lightgrey)

> [!NOTE]
> **Completed course project, Fall 2026.** Built for Perspective of Data Science at [Wichita State University](https://www.wichita.edu/). The repo is no longer maintained.

A two-stage prototype that goes from raw switch telemetry to a cited root-cause and remediation report:

1. **Fault detector (stage 1):** a supervised classifier trained on the SOFI dataset's symptom features. Gradient-boosted trees, a random forest and a neural network (MLP) are compared against three baselines.
2. **Retrieval-augmented diagnosis (stage 2):** the detected sample is profiled into a fault category and described in plain language. A structured query retrieves troubleshooting passages from a vector index (sentence-transformers + ChromaDB) of public documentation; when retrieval confidence is low, an agentic step reformulates the query. A local LLM (Ollama Mistral, or any Hugging Face chat model via `transformers`) then writes a cited root cause and remediation plan. An LLM-free extractive generator is the groundedness baseline.

![System architecture](artifacts/figures/architecture.png)

## Quick start

```bash
uv sync --extra dev                  # or: uv venv --python 3.12 && uv pip install -e ".[dev]"
source .venv/bin/activate

netdiag all                          # everything below, in order (~20 min on a laptop)
# or step by step:
netdiag download-data                # SOFI CSVs from Mendeley Data (SHA-256 verified)
netdiag train                        # baselines + GBDT / RF / MLP, grouped CV, leakage check; saves the detector
netdiag fetch-kb && netdiag build-kb # download docs, chunk (≤254 tokens), embed, index
netdiag eval-retrieval               # three-arm retrieval ablation: P@k / R@k / Hit@k / MRR
netdiag eval-rag                     # classifier alone vs classifier + RAG; groundedness per backend
netdiag figures                      # EDA, results and architecture figures -> artifacts/figures/

netdiag diagnose --device CoreSwitch-I --timestamp 1561739580 --groundedness
netdiag diagnose --example fault --backend extractive
netdiag diagnose --csv my_switch.csv # your own CSV with SOFI columns (diagnoses the last row)
```

**Generation backends** (`--backend`, default `auto`):

| backend | what runs | setup |
|---|---|---|
| `ollama` | local Mistral 7B, as in the proposal (used for the reported results) | install [Ollama](https://ollama.com), `ollama pull mistral` (`NETDIAG_OLLAMA_MODEL` to change) |
| `transformers` | any Hugging Face chat model in-process; default `Qwen/Qwen2.5-1.5B-Instruct` | nothing (downloads on first use); `NETDIAG_HF_MODEL=mistralai/Mistral-7B-Instruct-v0.3` for Mistral without Ollama |
| `extractive` | no LLM; quotes the best retrieved sentences | nothing |

`auto` picks a running Ollama, else a locally cached `transformers` model, else extractive. To compare backends: `netdiag eval-rag --backends extractive,transformers,ollama`.

**Judged retrieval relevance:** `netdiag label-sample` writes 60 query–passage pairs (12 queries × top 5) to `artifacts/labels/relevance_sample.csv`, shuffled and without the keyword-proxy label. Fill the `relevant` column with 1/0, then `netdiag score-labels` reports P@1 / P@5 / MRR from those judgments and their agreement with the keyword proxy (Cohen's κ). The labels in the repository were drafted by AI then validated and edited/updated manually.

## Layout

```txt
src/                  installed as the `netdiag` package
  config.py           paths, dataset URLs/hashes, retrieval + generation settings
  data.py             SOFI loading, sentinel cleanup, causal features, episode-aware splits
  classifier.py       baselines + GBDT / RF / MLP, grouped CV, OOF thresholds, leakage check, bootstrap CIs
  taxonomy.py         fault categories (mapped to the proposal's fault list) + relevance patterns
  symptoms.py         symptom profiler: category evidence scores + plain-language description
  kb/                 source list, downloader, RFC/Wikipedia/HTML/PDF parsing, token-budget chunking
  retrieval.py        embeddings, vector store, agentic query reformulation
  generation.py       Ollama / transformers / extractive backends, prompt
  pipeline.py         DiagnosisAssistant: detect -> profile -> retrieve -> generate
  evaluation/         retrieval ablation, groundedness, classifier-vs-RAG comparison, relevance-label tools
  figures.py          report figures
  cli.py              `netdiag` command
artifacts/reports/    generated metrics (markdown + JSON), per-sample test predictions, retrieval runs
artifacts/figures/    generated figures
artifacts/labels/     judged relevance sample (`netdiag score-labels` scores it)
data/kb/local/        drop your own vendor PDFs/HTML here, then `netdiag build-kb`
```

## Data and design decisions

The [SOFI dataset](https://data.mendeley.com/datasets/tc6ysmh5j8/2) (Vargas Arcila et al., 2022; CC BY 4.0) has two CSVs, one per core switch, each with 12,971 samples polled every 180 s on 38 days between 30 April and 20 September 2019 (about 27 days of polling time in total). Faults occur on 16 of those days.

- **The labels are binary.** `class` is only `NE` (no error) or `F` (fault): 196 fault samples per switch (1.5%), in 38 device-level episodes. Both switches share the same episodes and timestamps. The proposal's fault categories are therefore not labelled: stage 1 is a fault **detector**, and the category is inferred by a transparent rule-based **symptom profiler** (`symptoms.py`, `taxonomy.py`). Treat the category as a hypothesis for the engineer, not a classifier output.
- **Faults mostly look like traffic collapse with links up.** Bits sent and received drop by more than 95% while every interface stays operationally up. Every correctly detected test fault is profiled as `traffic_loss`.
- **Cleaning.** `-1`/`-2` are sentinels for "not collected", as is `IN_Operational_status = 0`; they become NaN plus missing-value flags. `ICMP_loss` values above 100% are discarded. `timestamp`, `range` and absolute `Device_uptime` are not model inputs (identifier-like or spuriously correlated).
- **Causal features.** Each traffic metric is compared with its rolling median over the previous 30 minutes, within contiguous polling segments, plus forwarding-balance, per-poll change and short-memory features. A unit test checks that changing a future sample never changes earlier features, so the detector can run online.
- **Leakage-safe, episode-aware splits.** A random row split would put adjacent samples of one episode, and the same episode seen from the other switch, on both sides. Rows are grouped into one-day blocks shared by both switches, and blocks that one fault episode spans (one episode crosses midnight) are merged. Only 15 of the 37 resulting groups contain any fault, so the test split is stratified at group level: it draws 3 fault-bearing groups and then fault-free groups at random (seed 42) until it holds 15% of rows. Result: train 21,742 rows / 328 faults, test 4,200 rows / 64 faults in 14 device-level episodes.
- **Validation and thresholds.** Model selection and decision thresholds use grouped 5-fold cross-validation inside the training split. Each threshold maximises fault-class F1 on the pooled out-of-fold predictions (328 faults) rather than on a small validation split. The model scored on test is the deployed model.
- **Knowledge base.** 2,133 chunks from 16 RFCs (IF-MIB, Ethernet-like MIB, SNMPv2 MIB, ICMP, OAM, BFD, IPPM loss / delay metrics, …), 29 Wikipedia articles, the Linux interface-statistics docs and four VyOS troubleshooting pages. Chunks are packed to at most 254 word pieces including the `title - section:` prefix, because `all-MiniLM-L6-v2` silently truncates input at 256 tokens. Previously 48% of chunks were truncated.

## Results

All numbers come from `artifacts/reports/` and are regenerated by the commands above.

### Stage 1: fault detector

Held-out test split (4,200 rows, 64 faults, 14 device-level episodes). 95% confidence intervals come from a bootstrap over the test split's day groups. Grouped CV is on the training split.

| model | test accuracy | fault precision | fault recall | fault F1 (95% CI) | test PR-AUC | episodes flagged | CV PR-AUC (mean ± sd) | CV ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Always "no fault" | 0.985 | n/a | 0.00 | 0.00 | 0.02 | 0/14 | 0.02 ± 0.00 | 0.50 |
| Traffic-drop heuristic | 0.970 | 0.20 | 0.33 | 0.25 (0.00–0.37) | 0.31 | 7/14 | 0.18 ± 0.12 | 0.74 ± 0.06 |
| Logistic regression | 0.989 | 0.85 | 0.34 | 0.49 (0.40–0.59) | 0.47 | 6/14 | 0.34 ± 0.19 | 0.91 ± 0.05 |
| GBDT (HistGradientBoosting) | 0.990 | 0.72 | 0.53 | 0.61 (0.32–0.84) | 0.60 | 10/14 | 0.42 ± 0.11 | 0.91 ± 0.06 |
| **Random forest (selected)** | **0.992** | **0.88** | **0.55** | **0.67 (0.40–0.84)** | **0.64** | 9/14 | **0.46 ± 0.15** | **0.94 ± 0.05** |
| MLP | 0.990 | 0.84 | 0.41 | 0.55 (0.47–0.67) | 0.55 | 7/14 | 0.36 ± 0.15 | 0.91 ± 0.05 |

- **Accuracy is not informative here.** Every model clears the proposal's 85% accuracy target, but always predicting "no fault" scores 98.5%. Fault-class F1, PR-AUC and episode recall are the meaningful measures.
- **The random forest is selected** by mean grouped-CV PR-AUC. It is also best on the test split, but the CV fold spread (sd ≈ 0.11–0.19) and the wide test CIs mean the three learned models are not significantly different. All three clearly beat the heuristic and the majority baseline, and the tree ensembles beat logistic regression on CV.
- **Why fault recall is limited:** the first labelled sample of most episodes still looks normal (the label starts before the symptom), and comparable traffic drops also occur in normal samples, because traffic on these switches is low-volume and bursty. The selected detector flags 35 of 64 test fault samples, in 9 of 14 episodes, with 5 false alarms in 4,136 normal samples.
- **Split leakage:** with the identical protocol on a random row split, CV PR-AUC rises from 0.42 / 0.46 / 0.36 to 0.56 / 0.64 / 0.47 (GBDT / RF / MLP), and the fold spread shrinks from about 0.14 to about 0.06, so a leaky evaluation looks both better and more certain. Test-split numbers are not comparable between the two protocols, because each protocol has a different test set.

### Stage 2: retrieval (`netdiag eval-retrieval`, k = 10)

Three-arm ablation on the same index:

1. **raw:** the free text alone.
2. **structured:** the pipeline's category + evidence query.
3. **structured + reformulation:** arm 2 plus the agentic re-query when best cosine < 0.45.

For hand-written queries, arms 2 and 3 are given the gold category. Relevance is judged by per-category keyword patterns (`qrels.json`).

| query set | arm | reformulation triggered | P@1 | P@5 | Hit@5 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| 21 hand-written symptom reports (7 categories) | raw | – | 0.57 (12/21) | 0.49 | 0.81 (17/21) | 0.69 |
| | structured | – | 0.95 (20/21) | 0.68 | 1.00 (21/21) | 0.97 |
| | structured + reformulation | 2/21 | 0.95 (20/21) | 0.67 | 1.00 (21/21) | 0.97 |
| 15 detected SOFI test faults | raw (profiler description) | – | 0.00 (0/15) | 0.00 | 0.00 (0/15) | 0.00 |
| | structured | – | 1.00 (15/15) | 0.60 | 1.00 (15/15) | 1.00 |
| | structured + reformulation | 0/15 | 1.00 (15/15) | 0.60 | 1.00 (15/15) | 1.00 |

- **The category in the query does the work; reformulation does not.** Structuring raises P@1 from 0.57 to 0.95 on hand-written queries. Reformulation triggers on only 2 of 21 hand-written and 0 of 15 SOFI queries, and it changes no metric. The +0.09 P@1 attributed to "agentic mode" in the progress update came from giving that arm the gold category, not from reformulation.
- **Raw telemetry descriptions retrieve nothing relevant.** The profiler's description is dominated by counter values, so it matches counter-definition passages (RFC 3635, Linux interface statistics) instead of troubleshooting guidance.
- **Weakest categories** were device restart and high latency (MRR 0.27 and 0.50 in the update). After adding RFC 2681 / 7679, latency and reboot / watchdog / crash articles, and the VyOS pages, every category reaches Hit@5 = 1.0 in the structured arms. `device_restart` (P@5 0.20) and `device_unreachable` (P@5 0.20) remain the thinnest.
- **SOFI queries cover one category:** all 15 detected faults are profiled as `traffic_loss`.
- **No truncation:** 0 of 2,133 chunks exceed the encoder's 256-token limit (median 251).

#### Checking the keyword proxy against judged relevance (`netdiag score-labels`)

60 query–passage pairs were judged for relevance: the top 5 of the structured + reformulation arm for 12 queries (9 hand-written, 3 SOFI), drawn as a stratified, seeded sample. A passage counts as relevant if it would help an on-call engineer diagnose or fix the problem in that query, not merely share its topic. **Labelling process:** an AI assistant (Claude) labeled the 60 judgments, blind to the proxy labels. The author then reviewed every pair and made updates as necessary . This was done to reduce single-annotator bias and gaps in log-analysis knowledge.

| query set | relevance source | P@1 | P@5 | MRR |
| --- | --- | --- | --- | --- |
| 9 hand-written queries | judged | 0.67 | 0.58 | 0.76 |
| | keyword proxy | 0.89 | 0.60 | 0.93 |
| 3 SOFI fault queries | judged | **0.00** | **0.07** | **0.07** |
| | keyword proxy | 1.00 | 0.60 | 1.00 |

Agreement between judged and proxy labels: accuracy 0.62, Cohen's κ 0.25 (fair). Of the passages the proxy calls relevant, 56% were judged relevant; of the passages judged relevant, the proxy found 74%.

- **The proxy hides a real gap for SOFI faults.** For traffic collapse with links up and no errors, retrieval returns passages on congestion, duplex mismatch and link flapping. They contain "loss", "drop" and "forwarding", so the proxy scores them relevant, but the telemetry rules each of those causes out. The corpus has no guidance on black-holing or forwarding failures (FIB / ARP problems, a downstream failure, STP blocking, ACLs), so the retrieval figures above for SOFI queries are not meaningful. The one useful passage across the three SOFI queries was on Ethernet pause frames and head-of-line blocking in core switches.
- **For hand-written queries the proxy is optimistic** (P@1 0.89 vs 0.67). The misses are SNMP table-traversal examples returned for "SNMP unreachable" queries, loss / congestion passages returned for a "black-holed traffic, no errors" query, and generic OS reboot articles returned for a coldStart-trap query.

### Stage 2: generation and what RAG adds (`netdiag eval-rag`)

20 detector-flagged samples from the test split (16 true faults, 4 false alarms; 18 profiled as `traffic_loss`, 2 unclassified). Every arm sees the same samples, and the generation arms share the same retrieved passages, so differences between C arms come from generation alone.

| arm | words | report sections (of 4) | remediation steps | category-term coverage | citations | passage-grounded claims | ungrounded claims | citation accuracy | latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A detector verdict only | 5 | 0 | 0 | 0.00 | 0 | – | – | – | 0.06 s |
| B + symptom profile | 38 | 0 | 0 | 0.20 | 0 | – | – | – | 0.13 s |
| C + RAG, extractive | 181 | 4 | 3.0 | 0.43 | 6.0 | **75%** | **14%** | **100%** (20/20 reports cite) | 0.4 s |
| **C + RAG, Mistral 7B (`ollama`)** | 263 | 4 | 4.4 | 0.42 | 6.5 | 53% | 38% | 55% (20/20 reports cite) | 46 s |
| C + RAG, Qwen2.5-1.5B (`transformers`) | 371 | 4 | 5.0 | 0.43 | 0.2 | 31% | 62% | 67%, but only 1/20 reports cite | 30 s |

![Groundedness](artifacts/figures/rag_groundedness.png)

- **What RAG adds.** Compared with the detector verdict (A) or the profile (B), the RAG arms give a structured report with a root cause, an explanation, 3–5 remediation steps and source references, and they double the category terminology the engineer sees. A and B offer no remediation at all. These are automatic proxies: whether the reports shorten diagnosis needs the user study below.
- **Mistral 7B (the proposal's model) is the best LLM, but still trails extraction on grounding.** It follows the report format, cites passages in every report and writes actionable remediation steps (4.4 per report). Still, 38% of its claims are not traceable to the passages or the telemetry, and only 55% of its citations point to a passage that supports the claim. Typical failure: it attributes general congestion advice to a passage about packet loss. It takes about 46 s per report on a laptop.
- **Model size matters.** The 1.5B Qwen model ignores the citation instruction (1 of 20 reports cite anything), 62% of its claims are ungrounded, and it sometimes invents details, such as a wrong expansion of "CUBIC".
- **Extraction is grounded but reads poorly.** The extractive baseline is 75% passage-grounded with every citation correct, but its "remediation steps" are sentences quoted from the sources, so many are not actionable.
- **The trade-off.** Extraction is grounded but not readable; LLMs are readable but less grounded. The groundedness metric makes that trade-off measurable.
- **The groundedness metric does its job.** It ranks the three generators consistently (75% > 53% > 31% passage-grounded) and flags the hallucinating output, which is the check the project proposed running before a report reaches an operator. It is an embedding / lexical-overlap heuristic, not a human judgment, and it has not been validated against human ratings.
- **Reproduce:** `netdiag eval-rag --backends extractive,transformers,ollama` (Ollama running with `mistral` pulled). Generation is greedy or temperature 0, so reruns give the same numbers.

## Limitations

- **No ground-truth fault types.** The category is inferred by rules, not learned. A dataset with typed fault labels would allow a real multi-class classifier; `taxonomy.py` and `symptoms.py` were written so one can be swapped in.
- **Small test set.** 14 device-level episodes (7 distinct incidents seen by both switches). Test metrics have wide CIs; the CV figures are the more reliable comparison.
- **Retrieval relevance is mostly a keyword proxy**, which shares vocabulary with the query-expansion terms and agrees only fairly with judged relevance (κ 0.25). The judged sample covers 60 pairs from a single reviewer (AI drafted, author reviewed/edited). Judged that way, retrieval for the detected SOFI faults is poor (P@1 0.00), because the corpus lacks black-holing and forwarding-failure guidance. Adding that material (e.g. vendor guides in `data/kb/local/`) is the most valuable next step for stage 2.
- **Generation grounding.** Even Mistral 7B leaves 38% of claims ungrounded. Its citations are right only 55% of the time. Groundedness is an automatic heuristic that has not been checked against human ratings, and 20 samples, almost all `traffic_loss`, is a small evaluation.
- **Generalisability.** SOFI covers two core switches on one network, so results may not transfer to other topologies or traffic profiles.
- **Diagnosis-time claim.** The proposal's "faster than a junior engineer" claim needs a timed user study, which has not been run. Suggested protocol: give engineers the same SOFI episodes with (a) the raw dashboard, (b) the detector verdict, (c) the full RAG report. Measure time to a correct root-cause hypothesis and rate the remediation quality.
- **Vendor guides are not fetched automatically.** Cisco TAC notes block scripted downloads. Save them from a browser into `data/kb/local/` and run `netdiag build-kb`.

## References

- A. Vargas Arcila, J. C. Corrales, A. Rendón Gallón, A. Sanchis de Miguel, "SOFI dataset: Symptom-fault relationship for IP-Network," Mendeley Data, v2, 2022, doi:10.17632/tc6ysmh5j8.2.
- P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," NeurIPS 2020, arXiv:2005.11401.
- N. Reimers, I. Gurevych, "Sentence-BERT," EMNLP 2019 (`sentence-transformers/all-MiniLM-L6-v2`).
- Libraries: scikit-learn, pandas, ChromaDB, sentence-transformers, Hugging Face transformers, matplotlib. LLMs: Mistral 7B Instruct (via Ollama), Qwen2.5-1.5B-Instruct.
