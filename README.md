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
    R -- miss --> L[Claude Haiku<br/>batched, JSON-schema output]
    L -- confidence ≥ 0.7 --> W[Write to cache]
    L -- confidence < 0.7 --> Q[Review queue]
    W --> OUT
    Q -- user correction --> RU[New rule + cache entry]
    RU --> R
    OUT --> D[Dashboard, budgets, Q&A]
```

Every stage is cheaper and more deterministic than the next, so the LLM only sees merchants that nothing else resolved. User corrections become permanent rules, which is what makes the cost per 1000 transactions fall over time.

## Categorization evaluation

```bash
python -m eval.run_eval --make-template statement1.csv statement2.csv  # build eval/labels.csv
python -m eval.run_eval                                                # measure, rewrite the table below
python -m eval.make_synthetic                                          # regenerate the synthetic stand-in set
python -m eval.run_eval --labels eval/synthetic_labels.csv             # evaluate the synthetic set
```

> **Read this before trusting the numbers.** The results below come from `eval/synthetic_labels.csv`, a *generated* set of 320 merchant keys (real Quebec/Canada chains plus bank-style noise, written by hand per category), not from real statements. The LLM rows are blank because no `ANTHROPIC_API_KEY` was available when this was produced. Treat the table as proof the harness works, not as the system's real accuracy. Run `python -m eval.run_eval` with a key and your own ~300+ labelled merchants in `eval/labels.csv` for the real figures.

"Rules only" is a cold-start test: the rule store holds the training merchants, and the test merchants are ones it has never seen, so it shows how little a rule/cache system generalizes without the LLM. "Majority class" is the floor any model must beat.

<!-- EVAL_START -->
_Dataset: `synthetic_labels.csv`. Seeded 240/80 train/test split (seed 42), measured on the held-out set. Regenerate with `python -m eval.run_eval`._

| Config | Accuracy | API calls / 1000 txns | Cost / 1000 txns | p50 latency |
|---|---|---|---|---|
| Majority class (floor) | 5.0% | 0.0 | $0.0000 | — |
| Rules only | 6.2% | 0.0 | $0.0000 | — |
| + Haiku (claude-haiku-4-5-20251001) | _no API key_ | — | — | — |
| + Sonnet (claude-sonnet-5) | _no API key_ | — | — | — |
| + corrections after simulated month | _no API key_ | — | — | — |

**Per-stage breakdown** (share of test merchants resolved by each stage, and that stage's own accuracy)

| Config | Stage | Merchants | Share | Stage accuracy |
|---|---|---|---|---|
| Majority class (floor) | baseline | 80 | 100% | 5.0% |
| Rules only | rule | 3 | 4% | 66.7% |
| Rules only | fallback | 77 | 96% | 3.9% |

**Per-category F1** (support = merchants of that category in the test set)

| Category | Support | Majority class (floor) | Rules only |
|---|---|---|---|
| Épicerie | 8 | 0.00 | 0.22 |
| Restaurant | 9 | 0.00 | 0.00 |
| Achats | 11 | 0.00 | 0.17 |
| Transport | 3 | 0.00 | 0.00 |
| Logement | 3 | 0.00 | 0.00 |
| Services publics | 7 | 0.00 | 0.00 |
| Santé | 9 | 0.00 | 0.00 |
| Loisirs | 4 | 0.10 | 0.00 |
| Abonnements | 13 | 0.00 | 0.00 |
| Revenu | 6 | 0.00 | 0.00 |
| Transfert | 4 | 0.00 | 0.00 |
| Autre | 3 | 0.00 | 0.07 |
| **Macro-F1** | | **0.01** | **0.04** |

**Confusion matrix — Rules only** (rows = true, columns = predicted)

| true \ predicted | Épicerie | Restaurant | Achats | Transport | Logement | Services publics | Santé | Loisirs | Abonnements | Revenu | Transfert | Autre |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Épicerie** | 1 | · | · | · | · | · | · | · | · | · | · | 7 |
| **Restaurant** | · | · | · | · | · | · | · | · | · | · | · | 9 |
| **Achats** | · | · | 1 | · | · | · | · | · | · | · | · | 10 |
| **Transport** | · | · | · | · | · | · | · | · | · | · | · | 3 |
| **Logement** | · | · | · | · | · | · | · | · | · | · | · | 3 |
| **Services publics** | · | · | · | · | · | · | · | · | · | · | · | 7 |
| **Santé** | · | · | · | · | · | · | · | · | · | · | · | 9 |
| **Loisirs** | · | · | · | · | · | · | · | · | · | · | · | 4 |
| **Abonnements** | · | · | · | · | · | · | · | · | · | · | · | 13 |
| **Revenu** | · | · | · | · | · | · | · | · | · | · | · | 6 |
| **Transfert** | · | · | · | · | · | · | · | · | · | · | · | 4 |
| **Autre** | · | · | · | · | · | · | · | · | · | · | · | 3 |
<!-- EVAL_END -->
