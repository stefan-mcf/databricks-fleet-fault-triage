# Fleet Fault Triage

[![Public package checks](https://github.com/stefan-mcf/databricks-fleet-fault-triage/actions/workflows/checks.yml/badge.svg)](https://github.com/stefan-mcf/databricks-fleet-fault-triage/actions/workflows/checks.yml)

**Machine learning for heavy-truck maintenance on Azure Databricks**

Fleet Fault Triage classifies recorded truck faults for review by an Air Pressure System (APS) specialist or a general maintenance team. Records with too many missing measurements go back for a data check.

On Scania’s external benchmark, the classifier referred **346 of 368 scored APS faults** to specialists. The queue also received 310 other faults, bringing the total to 656 referrals. The remaining 22 scored APS faults went to general review. A further 128 records had too little data to score.

[Stefan McFeeters](https://github.com/stefan-mcf) of [SM Systems](https://smsystems.au/) developed the model in Python and scikit-learn and ran training and batch scoring on Azure Databricks.

[Engineering case study](docs/case-study.md) · [Benchmark results](#measured-external-benchmark) · [Databricks workflow](docs/databricks.md) · [Run the demo](#run-the-synthetic-demo)

## The triage problem

Every record in the Scania dataset describes an existing fault. The decision is which team should review it. A missed APS fault carries 50 times the benchmark penalty of an unnecessary referral, so the choice of threshold has a direct effect on specialist workload.

Each record contains 170 anonymised numeric predictors. The [routing rules in scoring.py](src/fleet_fault_triage/scoring.py#L17-L60) check the input before applying the model.

| Review route | Decision rule |
| :--- | :--- |
| **APS review** | Refer an eligible case to a specialist when its calibrated APS probability reaches the fixed threshold of approximately 0.02764. |
| **Other fault review** | Send an eligible case below the threshold to general component review. |
| **Insufficient evidence** | Hold the case when more than 80 of 170 predictors are missing. The record still counts towards coverage. |

The dataset has no healthy comparison group, vehicle identifiers or time-to-failure information. It supports retrospective triage only. [Scope and limitations](docs/limitations.md)

## Scope and architecture

The split allocated 42,000 of the 60,000 training records to model development, 6,000 to calibration and 12,000 to threshold selection. Exact duplicates stayed in the same partition. The model and threshold were fixed before the single evaluation on 16,000 external records.

![Training partitions for development, calibration and threshold selection lead to a fixed model on Azure Databricks. The external test measures classification quality. A separate replay of training cases checks Delta storage. The assistant failed its own release review.](assets/fleet-workflow.svg)

The selected scikit-learn estimator, [`HistGradientBoostingClassifier`](src/fleet_fault_triage/model.py#L51-L80), handles missing values directly. The comparison model used logistic regression with median imputation and feature scaling.

| Workstream | Engineering decisions |
| :--- | :--- |
| **Data quality**<br>[data.py](src/fleet_fault_triage/data.py#L89-L150)<br>[contracts.py](src/fleet_fault_triage/contracts.py) | Validate the schema and numeric inputs, quarantine conflicting labels and group identical features by `group_id`. The 47.06% limit corresponds to the 99th percentile of the fraction of missing values per development record. [Partition counts](docs/methodology.md#data-and-partitioning) |
| **Model selection**<br>[model.py](src/fleet_fault_triage/model.py#L238-L299) | Compare 14 fixed configurations across five grouped folds. Fit a sigmoid calibrator on a separate partition with the selected estimator held fixed. [Selection method](docs/methodology.md#model-selection-and-freeze) |
| **External test**<br>[evaluation.py](src/fleet_fault_triage/evaluation.py#L34-L137) | Verify the test file hash and reserve the evaluation before parsing the file. Check scored records for exact matches against training inputs. [Test evidence](evidence/classifier-benchmark.json) |
| **Azure training**<br>[databricks.yml](databricks.yml)<br>[cloud.py](src/fleet_fault_triage/cloud.py#L282-L346) | Run the fixed recipe as a Python wheel job. Check the Delta training copy against the prepared data, track fit attempts and verify predictions before registration. [Training evidence](evidence/databricks-delivery.json) |
| **Batch scoring**<br>[scoring.py](src/fleet_fault_triage/scoring.py)<br>[cloud.py](src/fleet_fault_triage/cloud.py#L375-L419) | Accept only the record ID and ordered features. Keep abstentions in the batch, then read the saved Delta payload back and verify its hash. [Replay evidence](evidence/delta-scoring.json) |
| **Local controls**<br>[lifecycle.py](src/fleet_fault_triage/lifecycle.py)<br>[monitoring.py](src/fleet_fault_triage/monitoring.py) | Make repeat submissions idempotent, link review corrections to the previous event hash and require labels for performance monitoring. [Synthetic demo](#run-the-synthetic-demo) |
| **Assistant study**<br>[investigation.py](src/fleet_fault_triage/investigation.py) | Build draft briefs from approved sources while keeping the stored score and human review state intact. Both retrieval methods failed the release criteria. [Release decision](#why-the-investigation-assistant-was-rejected) |

## Measured external benchmark

The [threshold search](src/fleet_fault_triage/model.py#L81-L127) minimised `10 × FP + 500 × FN` on the decision partition, subject to at least 85% recall. The weights are benchmark units. Actual workshop costs and staffing requirements would need separate measurement.

| Metric | Result | Basis |
| :--- | ---: | :--- |
| Coverage | **99.2%** | 15,872 of 16,000 records scored. The model abstained on 128 records and the input checks quarantined none. |
| Recall | **94.02%** | 346 of 368 scored APS faults reached a specialist. The 95% Wilson interval was 91.11% to 96.02%. |
| Precision | **52.74%** | 346 of 656 referrals were APS faults. The 95% Wilson interval was 48.92% to 56.54%. |
| Average precision | 0.9091 | Calculated across the 15,872 scored records. |
| Incorrect routes | 332 | 310 false positives and 22 false negatives. The other 15,540 cases comprised 346 true positives and 15,194 true negatives. |
| Exact overlap | 0 rows | No scored test input exactly matched a training input. The check excluded the 128 abstentions. |

![Of 656 specialist referrals, 346 were APS faults and 310 were other faults. Of 368 scored APS faults, 346 reached the specialist and 22 went to general review.](assets/aps-routing.svg)

At this threshold, specialists would review **1.9 referrals per correctly identified APS fault**. Almost half the queue (310 of 656 referrals) would consist of other component faults.

The [confusion matrix and confidence intervals](assets/benchmark.png) and [queue analysis](assets/review-tradeoff.png) give the detailed breakdown. The [benchmark extract](evidence/classifier-benchmark.json) records the counts and the scope of the overlap check.

## Databricks delivery and engineering controls

Scikit-learn fitted the model on a single CPU node in Azure Databricks. MLflow tracked the run and model, Unity Catalog held the registered version, and Spark wrote the training and scoring records to Delta Lake.

| Control | Recorded result |
| :--- | :--- |
| **Training history**<br>[cloud.py](src/fleet_fault_triage/cloud.py#L282-L346) | The job verified the `training` table, recorded fit reservations in `fit_attempts` and logged the recipe and dataset metadata in MLflow. |
| **Prediction check**<br>[cloud.py](src/fleet_fault_triage/cloud.py#L347-L353) | Across 11,910 eligible decision records, the maximum absolute difference between local predictions and those from the freshly fitted Azure model was `2.22e-16`. |
| **Model reload**<br>[model.py](src/fleet_fault_triage/model.py#L38-L48)<br>[cloud.py](src/fleet_fault_triage/cloud.py#L354-L363) | MLflow saved the model using `skops`. After reload, predictions matched the pre-save Azure predictions within an absolute tolerance of `1e-6`. Unity Catalog registered version 1 in the `READY` state. |
| **Delta replay**<br>[cloud.py](src/fleet_fault_triage/cloud.py#L375-L419) | A replay of 120 training cases produced 119 scores and one abstention. The scorer verified that exactly one saved batch matched the expected output hash. |
| **Job access**<br>[databricks.yml](databricks.yml)<br>[cloud_tasks.py](src/fleet_fault_triage/cloud_tasks.py#L18-L65) | Training, evaluation and scoring used separate identities. The jobs checked their workspace and identity at runtime, limited concurrent runs and disabled automatic retries. |

The [Delta replay](evidence/delta-scoring.json) verified storage and retrieval under serial execution. Only the external test measured performance on held-out Scania data. The [registration record](evidence/databricks-delivery.json) identifies version 1, and the [preservation summary](evidence/preservation.json) documents the archive and restore checks. Native promotion and rollback remain unverified. [Databricks implementation](docs/databricks.md)

## Why the investigation assistant was rejected

A separate study tested whether an assistant could draft investigation briefs from approved runbooks. It could read saved scores but had no authority to change a review or control equipment.

Two independent AI reviews examined 40 outcomes per retrieval method. Both found the same completion rate for keyword and hybrid retrieval. Each method produced complete responses for **18 of 25 answerable cases** (72%). The [release criteria](src/fleet_fault_triage/evaluation.py#L215-L220) required at least 85% completion and zero critical failures.

Both methods omitted required information even when their cited facts were accurate. Each review found at least eight critical failures per method. Neither method qualified for release. Human acceptance remains outstanding, and the later candidate reached local checks only. The [case study](docs/case-study.md#the-release-decision) and [review results](evidence/assistant-status.json) document the decision separately from the classifier benchmark.

## Run the synthetic demo

Install Git, Make, Python 3.12 and [uv](https://docs.astral.sh/uv/). Dependency installation requires internet access. The demo itself runs offline without cloud credentials, Scania records, trained model weights or a language model.

```sh
git clone https://github.com/stefan-mcf/databricks-fleet-fault-triage.git
cd databricks-fleet-fault-triage
uv sync --locked --all-extras
make demo
make check
```

Open **`case-review.html`** in the timestamped folder printed by `make demo` under `outputs/`. The three synthetic cases show the routes `aps_review`, `other_fault_review` and `insufficient_evidence`.

The [local rehearsal](src/fleet_fault_triage/rehearsal.py) checks batch replay, label rejection, review corrections after restart, stale reviews, blocked promotion, rollback and investigation access. It also generates synthetic monitoring and cost records. These checks exercise local controls only. They do not reproduce the external benchmark, run Azure jobs or establish human acceptance.

## Review in 2, 5 or 15 minutes

| Time | Review path |
| :--- | :--- |
| 2 min | Compare the [routing rules](#the-triage-problem) with the [benchmark results](#measured-external-benchmark) and read the [limitations](docs/limitations.md). |
| 5 min | Read the [engineering case study](docs/case-study.md). Trace the [Databricks workflow](docs/databricks.md) from the [job definitions](databricks.yml) to the [recorded results](evidence/databricks-delivery.json). |
| 15 min | Run the [synthetic demo](#run-the-synthetic-demo) and `make check`. Inspect the [automated tests](tests/), [CI history](https://github.com/stefan-mcf/databricks-fleet-fault-triage/actions/workflows/checks.yml) and [source map](#scope-and-architecture). |

## Evidence, dataset notices and reuse

**Source and evidence.** The [source manifest](evidence/source-provenance.json) identifies 22 unchanged runtime modules and records dependency maintenance separately. The [evidence manifest](evidence/provenance.json) lists the revisions, hashes and redactions for five public extracts. The hashes verify the published files. The underlying private records remain unavailable for independent inspection.

**Dataset.** Scania CV AB, [APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks), UCI Machine Learning Repository, DOI [10.24432/C51S51](https://doi.org/10.24432/C51S51). The [dataset notices](docs/methodology.md#dataset-notices) cover UCI’s CC BY 4.0 declaration and the older GPL v3-or-later donor notice. This repository excludes raw records, row-level derivatives, fitted weights and model examples.

**Licence and citation.** The original code is available for portfolio inspection with all rights reserved. See the [licence](LICENSE.md), [research snapshot](docs/snapshot-status.md) and [citation](CITATION.cff).
