# Finance App

Personal finance dashboard built with Streamlit: upload a bank CSV, categorize expenses with a cache → rules → Claude cascade, set budgets, ask questions in plain English, and track recurring payments.

**Live app:** https://urfinance.streamlit.app/

```bash
pip install -r requirements.txt
streamlit run main.py
```

AI features need an Anthropic API key in a `.env` file (`ANTHROPIC_API_KEY=sk-ant-...`); without one the app runs with AI disabled.

Full documentation (features, tools, how to use, backlog): see [NOTES.md](NOTES.md).

## Architecture

```mermaid
flowchart LR
    CSV[Bank CSV] --> N[normalize<br/>merchant key]
    N --> C{Merchant cache}
    C -- hit --> OUT[Category]
    C -- miss --> R{Rules}
    R -- match --> OUT
    R -- miss --> M{Local DistilBERT<br/>confidence ≥ 0.80?}
    M -- yes --> OUT
    M -- no --> L[Claude Haiku<br/>batched, JSON-schema output]
    L -- confidence ≥ 0.7 --> W[Write to cache]
    L -- confidence < 0.7 --> Q[Review queue]
    W --> OUT
    Q -- user correction --> RU[New rule + cache entry]
    RU --> R
    OUT --> D[Dashboard, budgets, Q&A]
```

Every stage is cheaper and more deterministic than the next, so the LLM only sees merchants that nothing else resolved. The local classifier is optional (`requirements-ml.txt`, enabled with `USE_LOCAL_CLASSIFIER=1`); without it the cascade is cache → rules → Claude. User corrections become permanent rules, which is what makes the cost per 1000 transactions fall over time.

## Categorization evaluation

```bash
python -m eval.run_eval --make-template statement1.csv statement2.csv  # build eval/labels.csv to hand-label
python -m eval.run_eval                                                # rules + Claude, rewrite the real-results block
pip install -r requirements-ml.txt                                     # PyTorch + transformers (optional)
python -m eval.run_eval --classifier --epochs 20     --extra-train eval/synthetic_labels.csv eval/synthetic_local.csv  # also fine-tune and evaluate DistilBERT
python -m ai.train_classifier --extra eval/synthetic_labels.csv eval/synthetic_local.csv  # save the model for the app
python -m eval.make_synthetic [--local]                                # regenerate the synthetic sets
```

"Rules only" is a cold-start test: the rule store holds the training merchants, and the test merchants are ones it has never seen, so it shows how little a rule/cache system generalizes without a model. "Majority class" is the floor any model must beat.

### Results on real merchants (99 hand-labelled)

> **Read this before trusting the numbers.** The test set is only **25 merchants**, so one merchant is 4 points of accuracy and several categories have a single test example (the per-category F1 is close to anecdotal). Differences of a few points are noise. The classifier was fine-tuned on the 74 real training merchants plus ~700 *synthetic* ones (`eval/synthetic_labels.csv`, `eval/synthetic_local.csv`: hand-written Montreal / South Shore merchant names with generated bank-style noise, test merchants removed). Fine-tuning ran 20 epochs, chosen because the training loss had converged (0.003), not by looking at test accuracy; an earlier 8-epoch run was clearly undertrained (loss 0.29, 32% accuracy on its own).

**What it shows.** Claude Haiku gets 80% on its own. The local DistilBERT answers 84% of merchants itself (4 ms each, free) but is only 62% right when it does, because 700 of its ~770 training examples are synthetic and real statement strings are noisier. In front of Haiku it cuts API cost by about two thirds ($0.095 → $0.031 per 1000 transactions) at a 12-point accuracy cost (80% → 68%); the model is overconfident, so raising the threshold barely helps (see the sweep). That is a bad trade today. It should improve with more real labels, calibration (e.g. temperature scaling on a validation split) and a better threshold; none of that has been done yet.

<!-- EVAL_START -->
_Dataset: `labels.csv`. Seeded 74/25 train/test split (seed 42), measured on the held-out set. Regenerate with `python -m eval.run_eval`._

| Config | Accuracy | API calls / 1000 txns | Cost / 1000 txns | p50 latency |
|---|---|---|---|---|
| Majority class (floor) | 28.0% | 0.0 | $0.0000 | — |
| Rules only | 4.0% | 0.0 | $0.0000 | — |
| + Haiku (claude-haiku-4-5-20251001) | 80.0% | 23.3 | $0.0946 | 4670 ms |
| + Sonnet (claude-sonnet-5) | 80.0% | 23.3 | $0.4378 | 7260 ms |
| + corrections after simulated month | 88.0% | 30.8 | $0.0799 | 3003 ms |
| + DistilBERT only (local, no API) | 52.0% | 0.0 | $0.0000 | 4 ms |
| + DistilBERT → Haiku | 68.0% | 23.3 | $0.0305 | 1796 ms |

_Local classifier: `distilbert-base-multilingual-cased` fine-tuned on 766 merchants (the 74 train merchants plus extra sets: `synthetic_labels.csv`, `synthetic_local.csv`; test merchants removed). It answers when confidence ≥ 0.80; the rest goes to Haiku. In the DistilBERT-only row the latency is one local forward pass per merchant, not an API call._

**Per-stage breakdown** (share of test merchants resolved by each stage, and that stage's own accuracy)

| Config | Stage | Merchants | Share | Stage accuracy |
|---|---|---|---|---|
| Majority class (floor) | baseline | 25 | 100% | 28.0% |
| Rules only | fallback | 25 | 100% | 4.0% |
| + Haiku (claude-haiku-4-5-20251001) | llm | 25 | 100% | 80.0% |
| + Sonnet (claude-sonnet-5) | llm | 25 | 100% | 80.0% |
| + corrections after simulated month | cache | 12 | 48% | 100.0% |
| + corrections after simulated month | llm | 13 | 52% | 76.9% |
| + DistilBERT only (local, no API) | model | 21 | 84% | 61.9% |
| + DistilBERT only (local, no API) | fallback | 4 | 16% | 0.0% |
| + DistilBERT → Haiku | model | 21 | 84% | 61.9% |
| + DistilBERT → Haiku | llm | 4 | 16% | 100.0% |

**Per-category F1** (support = merchants of that category in the test set)

| Category | Support | Majority class (floor) | Rules only | + Haiku (claude-haiku-4-5-20251001) | + Sonnet (claude-sonnet-5) | + corrections after simulated month | + DistilBERT only (local, no API) | + DistilBERT → Haiku |
|---|---|---|---|---|---|---|---|---|
| Épicerie | 3 | 0.00 | 0.00 | 0.80 | 0.80 | 1.00 | 0.67 | 0.67 |
| Restaurant | 7 | 0.44 | 0.00 | 0.86 | 0.80 | 1.00 | 0.44 | 0.92 |
| Achats | 7 | 0.00 | 0.00 | 0.88 | 0.92 | 0.92 | 0.50 | 0.50 |
| Transport | 1 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Services publics | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Loisirs | 1 | 0.00 | 0.00 | 1.00 | 0.50 | 0.40 | 0.33 | 0.33 |
| Abonnements | 3 | 0.00 | 0.00 | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 |
| Transfert | 1 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Autre | 1 | 0.00 | 0.08 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| **Macro-F1** | | **0.05** | **0.01** | **0.60** | **0.67** | **0.70** | **0.55** | **0.60** |

**Classifier confidence threshold** (what the local model would answer on the test set, and how often it is right when it does)

| Threshold | Answered locally | Accuracy on those |
|---|---|---|
| 0.50 | 25/25 | 56.0% |
| 0.70 | 24/25 | 54.2% |
| 0.80 | 21/25 | 61.9% |
| 0.90 | 19/25 | 68.4% |
| 0.95 | 19/25 | 68.4% |

**Confusion matrix — + Haiku (claude-haiku-4-5-20251001)** (rows = true, columns = predicted)

| true \ predicted | Épicerie | Restaurant | Achats | Transport | Services publics | Loisirs | Abonnements | Transfert | Autre |
|---|---|---|---|---|---|---|---|---|---|
| **Épicerie** | 2 | 1 | · | · | · | · | · | · | · |
| **Restaurant** | · | 6 | 1 | · | · | · | · | · | · |
| **Achats** | · | · | 7 | · | · | · | · | · | · |
| **Transport** | · | · | · | 1 | · | · | · | · | · |
| **Services publics** | · | · | · | · | · | · | 1 | · | · |
| **Loisirs** | · | · | · | · | · | 1 | · | · | · |
| **Abonnements** | · | · | · | · | · | · | 3 | · | · |
| **Transfert** | · | · | · | · | · | · | · | · | 1 |
| **Autre** | · | · | 1 | · | · | · | · | · | · |
<!-- EVAL_END -->

### Results on the synthetic set (harness check only)

> The results below come from `eval/synthetic_labels.csv`, a *generated* set of 320 merchant keys, not from real statements. The LLM rows are real API runs (Haiku and Sonnet, measured cost and latency) but on clean, well-known merchant names, so they are optimistic. The classifier rows are not included here (the classifier was only evaluated on the real set above).

<!-- EVAL_SYNTHETIC_START -->
_Dataset: `synthetic_labels.csv`. Seeded 240/80 train/test split (seed 42), measured on the held-out set. Regenerate with `python -m eval.run_eval`._

| Config | Accuracy | API calls / 1000 txns | Cost / 1000 txns | p50 latency |
|---|---|---|---|---|
| Majority class (floor) | 5.0% | 0.0 | $0.0000 | — |
| Rules only | 6.2% | 0.0 | $0.0000 | — |
| + Haiku (claude-haiku-4-5-20251001) | 92.5% | 13.9 | $0.0518 | 5566 ms |
| + Sonnet (claude-sonnet-5) | 95.0% | 13.9 | $0.3091 | 7923 ms |
| + corrections after simulated month | 96.2% | 12.5 | $0.0389 | 4075 ms |

**Per-stage breakdown** (share of test merchants resolved by each stage, and that stage's own accuracy)

| Config | Stage | Merchants | Share | Stage accuracy |
|---|---|---|---|---|
| Majority class (floor) | baseline | 80 | 100% | 5.0% |
| Rules only | rule | 3 | 4% | 66.7% |
| Rules only | fallback | 77 | 96% | 3.9% |
| + Haiku (claude-haiku-4-5-20251001) | rule | 3 | 4% | 66.7% |
| + Haiku (claude-haiku-4-5-20251001) | llm | 77 | 96% | 93.5% |
| + Sonnet (claude-sonnet-5) | rule | 3 | 4% | 66.7% |
| + Sonnet (claude-sonnet-5) | llm | 77 | 96% | 96.1% |
| + corrections after simulated month | cache | 39 | 49% | 100.0% |
| + corrections after simulated month | rule | 2 | 2% | 100.0% |
| + corrections after simulated month | llm | 39 | 49% | 92.3% |

**Per-category F1** (support = merchants of that category in the test set)

| Category | Support | Majority class (floor) | Rules only | + Haiku (claude-haiku-4-5-20251001) | + Sonnet (claude-sonnet-5) | + corrections after simulated month |
|---|---|---|---|---|---|---|
| Épicerie | 8 | 0.00 | 0.22 | 1.00 | 0.86 | 0.93 |
| Restaurant | 9 | 0.00 | 0.00 | 1.00 | 0.95 | 1.00 |
| Achats | 11 | 0.00 | 0.17 | 0.96 | 0.96 | 0.96 |
| Transport | 3 | 0.00 | 0.00 | 1.00 | 1.00 | 0.80 |
| Logement | 3 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| Services publics | 7 | 0.00 | 0.00 | 0.92 | 1.00 | 0.93 |
| Santé | 9 | 0.00 | 0.00 | 0.94 | 1.00 | 1.00 |
| Loisirs | 4 | 0.10 | 0.00 | 1.00 | 1.00 | 1.00 |
| Abonnements | 13 | 0.00 | 0.00 | 0.96 | 1.00 | 1.00 |
| Revenu | 6 | 0.00 | 0.00 | 0.60 | 0.80 | 0.91 |
| Transfert | 4 | 0.00 | 0.00 | 0.67 | 0.89 | 0.89 |
| Autre | 3 | 0.00 | 0.07 | 0.86 | 0.86 | 1.00 |
| **Macro-F1** | | **0.01** | **0.04** | **0.91** | **0.94** | **0.95** |

**Confusion matrix — + Haiku (claude-haiku-4-5-20251001)** (rows = true, columns = predicted)

| true \ predicted | Épicerie | Restaurant | Achats | Transport | Logement | Services publics | Santé | Loisirs | Abonnements | Revenu | Transfert | Autre |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Épicerie** | 8 | · | · | · | · | · | · | · | · | · | · | · |
| **Restaurant** | · | 9 | · | · | · | · | · | · | · | · | · | · |
| **Achats** | · | · | 11 | · | · | · | · | · | · | · | · | · |
| **Transport** | · | · | · | 3 | · | · | · | · | · | · | · | · |
| **Logement** | · | · | · | · | 3 | · | · | · | · | · | · | · |
| **Services publics** | · | · | · | · | · | 6 | · | · | 1 | · | · | · |
| **Santé** | · | · | 1 | · | · | · | 8 | · | · | · | · | · |
| **Loisirs** | · | · | · | · | · | · | · | 4 | · | · | · | · |
| **Abonnements** | · | · | · | · | · | · | · | · | 13 | · | · | · |
| **Revenu** | · | · | · | · | · | · | · | · | · | 3 | 2 | 1 |
| **Transfert** | · | · | · | · | · | · | · | · | · | 1 | 3 | · |
| **Autre** | · | · | · | · | · | · | · | · | · | · | · | 3 |
<!-- EVAL_SYNTHETIC_END -->
