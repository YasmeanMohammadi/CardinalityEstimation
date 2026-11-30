# Phase 1 — Recommendations pilot dataset

Reproducible collector for measured Cypher queries (true cardinality + Neo4j's
pre-execution estimate), feeding the MLP-vs-GNN cardinality-estimation study.

## Setup

```bash
# from the project root, using the project venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env     # then edit .env with your Neo4j Sandbox details
```

Connection details come from `.env`, from `NEO4J_URI` / `NEO4J_USERNAME` /
`NEO4J_PASSWORD` environment variables, or from `--uri/--user/--password` flags.

## Run

```bash
# 1) validate the first 5 instances (compare against Neo4j Browser by hand)
.venv/bin/python build_pilot_dataset.py --validate 5

# 2) generate the full pilot (50-100 instances)
.venv/bin/python build_pilot_dataset.py
```

## Outputs

| file | contents |
|------|----------|
| `schema_report.json` | version, db name, node/rel counts, label & RATED-value frequencies |
| `pilot_dataset.csv` | one row per query: `query_id, template_id, pattern_family, cypher, parameters_json, actual_cardinality, neo4j_estimate, estimate_operator` |
| `pilot_summary.json` | per-family counts, zero-result counts, cardinality distribution, Neo4j median/p90 Q-error |
| `errors.log` | queries that raised an error (if any) |
| `ambiguous_plans.log` | queries where the matched-pattern operator was ambiguous (if any) |

## Method notes

- **Ground truth** comes from a `RETURN count(*)` query; `0` is a valid measured count.
- **Neo4j estimate** is the `EstimatedRows` of the shallowest non-projection plan
  operator (from `EXPLAIN`) whose identifiers cover every returned pattern
  variable — i.e. the operator that emits the complete pattern *after* filters.
  The chosen operator name is saved in `estimate_operator` for auditing.
- **Q-error** uses the proposal's zero-safe definition
  `Q = max((c+1)/(ĉ+1), (ĉ+1)/(c+1))`.
- **Templates** group queries by structure (`template_id`) so entire templates can
  be held out for the Phase 2 train/val/test split.
- Everything is seeded (`SEED = 42`) and the schema is discovered at runtime, so a
  re-run on the same graph reproduces the same workload.

## Phase 2 — expanded workload, MLP and XGBoost

Install the additional dependencies in the PyCharm interpreter:

```bash
.venv/bin/python -m pip install -r requirements-phase2.txt
.venv/bin/python phase2.py discover
.venv/bin/python phase2.py generate --size 30000
.venv/bin/python phase2.py collect --limit 300 --timeout 60
```

Inspect `phase2_output/dataset.csv` and the plans in `measured.json` after
this first batch. Continue collection with the same workload:

```bash
.venv/bin/python phase2.py collect --limit 30000 --timeout 60
.venv/bin/python phase2.py split
.venv/bin/python train_phase2.py
```

Collection commits each outcome to SQLite. Reruns skip attempted queries;
`--retry-failed` retries failures. Failed queries have no fabricated counts.
`collection_seconds` includes planning and counting. The output manifest is
immutable within an experiment directory; use `--out` for another experiment.
When using a custom directory, also pass its domain file with `--domains`.

The generator extends the Phase 1 structures with observed numeric Movie
properties, equality and threshold predicates. It samples across templates
using seed 42 and refuses a target exceeding the available unique candidates.
It includes explicitly marked impossible rating conditions. The numeric
property discovery caps distinct values at 2,000 per property; expand this
sampling strategy if the resulting domain coverage is insufficient.

Splits group templates by structural hash, including original node inequality
guards, so impossible-value cases and ordinary values share a template.
Approximately 70/15/15 percent of templates within each edge-count family are
assigned to training/validation/test. A changed measurement set requires a new
experiment directory after splits have been frozen.

The MLP uses scikit-learn's Adam implementation with hidden layers (64, 32),
explicit epoch-by-epoch validation and checkpoint selection. XGBoost uses the
same features and external validation early stopping. Preprocessing is fitted
only to training rows. Both predict log1p(cardinality). Three seeds are used
by default. Test examples are reserved for Phase 3.

Artifacts include saved models and preprocessing, validation predictions,
per-family and zero/positive Q-error metrics, and MLP learning curves.
The initial implementation uses fixed hyperparameters. Hyperparameter search,
additional workload shapes, broader diagnostics, and the GNN remain subsequent
work. Live plan validation and model training must be completed before reporting
Phase 2 results.
