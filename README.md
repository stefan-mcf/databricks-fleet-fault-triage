# Fleet Fault Triage

[![Checks](https://github.com/stefan-mcf/databricks-fleet-fault-triage/actions/workflows/checks.yml/badge.svg)](https://github.com/stefan-mcf/databricks-fleet-fault-triage/actions/workflows/checks.yml)

**Machine learning for routing recorded heavy-truck faults to the right review queue.**

A recorded truck fault may require an **Air Pressure System (APS)** specialist, general component review or better input data. Fleet Fault Triage evaluates that routing decision on Scania’s public benchmark. The project covers data validation, model selection and calibration in Python and scikit-learn, followed by training and batch scoring on **Azure Databricks** with MLflow, Unity Catalog and Delta Lake.

On the external test, the classifier referred **346 of 368 scored APS faults** to specialists. The **656 referrals** also included **310 other faults**. The remaining **22 scored APS faults** went to general review. A further 128 records lacked enough data for a score.

[Engineering case study](docs/case-study.md) · [Benchmark results](#measured-external-benchmark) · [Databricks implementation](docs/databricks.md) · [Run the demo](#run-the-synthetic-demo)

## The triage problem

Each record contains **170 anonymised numeric predictors**. The input check runs first. Eligible records receive a calibrated APS probability, which determines the [review route](src/fleet_fault_triage/scoring.py#L26-L60).

| Review route | Decision |
| :--- | :--- |
| **APS review** | Refer the case to a specialist when its score reaches the fixed threshold of approximately **0.02764**. |
| **Other fault review** | Route an eligible record below the threshold to general component review. |
| **Insufficient evidence** | Hold the case for input review when **more than 80 of 170** predictors are missing. This training-derived limit (47.06%) keeps abstentions visible in coverage. |

**Scope.** Both classes represent recorded faults. The dataset has no healthy-fleet comparison group, vehicle identifiers or time-to-failure information. It supports retrospective triage only. [Method and limitations](docs/limitations.md)

## Scope and architecture

The **60,000 training records** were split by exact feature group so identical inputs stayed together. Separate partitions supported fitting, calibration and threshold selection. After the model and threshold were fixed, the classifier was **evaluated once** on the 16,000 external test records.

```mermaid
flowchart TB
    A["60,000 training records<br/>Group exact duplicates"] --> B["Development<br/>42,000 records"]
    A --> C["Calibration<br/>6,000 records"]
    A --> D["Decision<br/>12,000 records"]
    B --> R["Select model, calibrate and freeze threshold"]
    C --> R
    D --> R
    R --> E["Azure Databricks · single CPU node<br/>Check 11,910 scores against local predictions"]
    E --> F["MLflow reload check<br/>Unity Catalog v1 READY"]
    F --> G["External test · one evaluation<br/>15,872 scores + 128 abstentions"]
    F --> H["Delta replay · training cases<br/>119 scores + 1 abstention"]
    classDef default fill:#f1f3f3,stroke:#536974,color:#121617
    classDef verified fill:#d9e3e7,stroke:#354d59,color:#121617
    class E,F verified
```

| Workstream | Engineering decisions | Implementation | Evidence |
| :--- | :--- | :--- | :--- |
| **Data contracts and splits** | Validate schema and numeric inputs, account for quarantined rows and keep exact duplicates together. Derive the missing-data limit from the 99th percentile of the development set. | [Data](src/fleet_fault_triage/data.py) · [Contracts](src/fleet_fault_triage/contracts.py) | [Partitions](docs/methodology.md#data-and-partitioning) |
| **Model selection and calibration** | Compare **14 configurations** across five grouped folds. Calibrate the selected histogram gradient boosting model with a sigmoid and fix the threshold on a separate partition. | [Model](src/fleet_fault_triage/model.py) | [Selection rule](docs/methodology.md#model-selection-and-freeze) |
| **External evaluation** | Reserve the test file by hash before parsing it. Check for exact feature overlap on scored rows and report uncertainty alongside coverage. | [Evaluator](src/fleet_fault_triage/evaluation.py#L34-L137) | [Benchmark](evidence/classifier-benchmark.json) |
| **Azure Databricks** | Run a packaged Python job on one CPU node. Check the workspace and identity, verify the Delta training copy, record fits and compare predictions before registration. | [Jobs](databricks.yml) · [Training](src/fleet_fault_triage/cloud.py#L282) | [Delivery](evidence/databricks-delivery.json) |
| **Delta batch scoring** | Accept only the ordered feature list and record ID. Preserve abstentions, write one batch payload and verify its hash on readback. | [Scorer](src/fleet_fault_triage/scoring.py) · [Storage](src/fleet_fault_triage/cloud.py#L375-L419) | [Replay](evidence/delta-scoring.json) |
| **Local lifecycle controls** | Check repeat submissions, append-only review corrections, blocked promotion, rollback and monitoring that requires labels. | [Lifecycle](src/fleet_fault_triage/lifecycle.py) · [Monitoring](src/fleet_fault_triage/monitoring.py) | [Local demo](#run-the-synthetic-demo) |
| **Investigation assistant** | Restrict retrieval and draft briefs to approved sources. A separate hosted study assessed two retrieval methods and rejected both for omissions. | [Local module](src/fleet_fault_triage/investigation.py) | [Study](evidence/assistant-status.json) · [Decision](docs/case-study.md#the-release-decision) |

## Measured external benchmark

A missed APS fault carries **50 times the benchmark penalty** of an unnecessary referral. The threshold search minimised `10 × FP + 500 × FN` with a recall floor of **85%**. The weights are benchmark units and carry no monetary value.

**Recall** measures how many scored APS faults reached the specialist. **Precision** measures how many cases in that queue were APS faults.

| Metric | Result | Denominator / scope |
| :--- | ---: | :--- |
| **Scoring coverage** | **99.2%** | 15,872 scored of 16,000 input records (128 abstentions, 0 quarantined) |
| **Recall** | **94.02%** | 346 / 368 scored APS records (95% Wilson interval 91.11%–96.02%) |
| **Precision** | **52.74%** | 346 / 656 scored records flagged for APS review (95% Wilson interval 48.92%–56.54%) |
| **Average precision** | **0.9091** | 15,872 scored records |
| **Confusion counts (TP / FP / FN / TN)** | **346 / 310 / 22 / 15,194** | All 15,872 scored records |
| **Exact-feature cross-file overlap** | **0 rows** | Checked across the 15,872 scored test records (128 unscored excluded) |

![The same 346 correctly referred APS faults account for 346 of 656 specialist referrals and 346 of 368 scored APS faults. There were 310 unnecessary referrals and 22 missed APS faults.](assets/aps-routing.svg)

**Review workload.** At this threshold, the specialist queue contained about **1.9 referrals per correctly flagged APS fault**. A workshop would need to assess that volume against its own staffing and the consequences of missed cases.

[Confusion matrix and confidence intervals](assets/benchmark.png) · [Original queue analysis](assets/review-tradeoff.png) · [Methodology](docs/methodology.md) · [Benchmark evidence](evidence/classifier-benchmark.json)

## Databricks delivery and engineering controls

Scikit-learn trained the model on a single CPU node. Databricks supplied job orchestration, tracking, registration and Spark/Delta persistence.

| Engineering control | Recorded result | Inspect |
| :--- | :--- | :--- |
| **Training and lineage** | A Python wheel job verified the Delta training copy and logged the recipe, input metadata and fit history with MLflow and Delta. | [Training](src/fleet_fault_triage/cloud.py#L282-L346) · [Delivery](evidence/databricks-delivery.json) |
| **Local and Azure predictions** | Across **11,910 eligible decision records**, the maximum absolute difference between the local reference and the freshly fitted Azure model was **`2.22e-16`**. | [Comparison](src/fleet_fault_triage/cloud.py#L347-L362) · [Evidence](evidence/databricks-delivery.json) |
| **MLflow reload and registration** | The reloaded model’s predictions matched the Azure predictions from before saving within **`1e-6`**. Unity Catalog then registered version 1 in **`READY`** state. | [Reload check](src/fleet_fault_triage/cloud.py#L347-L362) · [Registry](docs/databricks.md) |
| **Delta scoring and readback** | A replay of **120 training cases** produced **119 scores and one abstention**. The scorer read back the single saved batch and verified its hash. | [Scoring](src/fleet_fault_triage/cloud.py#L375-L419) · [Replay](evidence/delta-scoring.json) |
| **Execution and access** | Separate trainer, evaluator and scorer identities, serial jobs, time limits and zero automatic retries. | [Bundle](databricks.yml) · [Guards](src/fleet_fault_triage/cloud_tasks.py#L18-L65) |

The replay verified storage and retrieval under serial execution. Only the external test measured model quality. Native promotion and rollback remain unverified. [Databricks implementation](docs/databricks.md) · [Registered model preservation](evidence/preservation.json)

## Separate assistant study

A downstream assistant drafted investigation briefs from approved sources. Two independent AI reviews each examined **40 outcomes per method**. Both found that keyword and hybrid retrieval each produced only **18 complete responses out of 25 answerable cases**.

**Release decision.** Both methods failed the completeness requirement. The cited facts could be accurate while required parts of the brief were missing. Human acceptance remains outstanding. A later candidate reached local checks only. [Decision and review criteria](docs/case-study.md#the-release-decision) · [Assistant evidence](evidence/assistant-status.json)

## Run the synthetic demo

Requires **Git**, **Make**, **Python 3.12** and [uv](https://docs.astral.sh/uv/). Installation requires internet access. The demo runs locally without cloud credentials, Scania data, trained research weights or a language model.

```sh
git clone https://github.com/stefan-mcf/databricks-fleet-fault-triage.git
cd databricks-fleet-fault-triage
uv sync --locked --all-extras
make demo
make check
```

Open **`case-review.html`** in the timestamped folder printed by `make demo` under `outputs/`. It shows three synthetic cases covering `aps_review`, `other_fault_review` and `insufficient_evidence`.

The [local rehearsal](src/fleet_fault_triage/rehearsal.py) checks batch replay, label rejection, persisted review corrections, stale reviews, blocked promotion, rollback and investigation access. It also generates synthetic monitoring and cost records. [Automated tests](tests/) · [CI history](https://github.com/stefan-mcf/databricks-fleet-fault-triage/actions/workflows/checks.yml)

## Review in 2, 5 or 15 minutes

- **2 minutes** — Scan the triage problem, figure and tables above, then read [limitations and stopping point](docs/limitations.md).
- **5 minutes** — Read the [engineering case study](docs/case-study.md) and inspect [Databricks delivery](docs/databricks.md), [databricks.yml](databricks.yml) and [evidence provenance](evidence/provenance.json).
- **15 minutes** — Run `make demo` and `make check`, then trace the implementation from [data.py](src/fleet_fault_triage/data.py) and [model.py](src/fleet_fault_triage/model.py) through [evaluation.py](src/fleet_fault_triage/evaluation.py), [cloud.py](src/fleet_fault_triage/cloud.py) and [lifecycle.py](src/fleet_fault_triage/lifecycle.py).

## Evidence, dataset notices and reuse

- **Source and evidence.** The [source manifest](evidence/source-provenance.json) identifies the **22 unchanged runtime modules** and records dependency maintenance separately. The [evidence manifest](evidence/provenance.json) lists the source revisions, hashes and redactions for the five public extracts. The hashes alone cannot verify the withheld originals.
- **Dataset.** Scania CV AB via UCI, [APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks), DOI [10.24432/C51S51](https://doi.org/10.24432/C51S51). The public package excludes raw records, row-level derivatives, fitted weights and model examples. The [dataset notices](docs/methodology.md#dataset-notices) record both UCI’s CC BY 4.0 declaration and the older GPL v3-or-later donor notice.
- **Licence and citation.** The original code is available for portfolio inspection with **all rights reserved**. [Licence](LICENSE.md) · [Research snapshot](docs/snapshot-status.md) · [Citation](CITATION.cff)

**Stefan McFeeters** · [SM Systems](https://smsystems.au/) · [GitHub](https://github.com/stefan-mcf)
