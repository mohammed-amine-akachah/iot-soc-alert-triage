# iot-soc-alert-triage

Multi-agent IoT attack detection and SOC alert triage on Edge-IIoTset.

## Features
- Three detectors: induced rules (small in-house YAML evaluator), calibrated XGBoost (random forest baseline), dense autoencoder trained on normal traffic.
- Deterministic LangGraph orchestrator: fuses verdicts, computes criticality (severity x calibrated confidence), ranks alerts, and decides escalate / reject / indeterminate. Rejecting needs more evidence than escalating; degraded mode with 2 of 3 detectors.
- Report agent with fixed templates, plus an optional Gemini layer (structured facts only, schema-validated, automatic fallback to templates).
- Cleaning pipeline: leak audit, exact duplicates removed, frozen stratified split, preprocessing fitted on train only; results under two protocols (original recipe and corrected).

## Requirements
Python 3.14 (tested), dataset file `ML-EdgeIIoT-dataset.csv` (Edge-IIoTset, "Selected dataset for ML and DL") placed in `data/raw/`.

## Installation
```
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

## Run the demo
```
py run_demo.py
```
Prepares data and trains models if missing (`--rebuild` forces it), then runs triage, ranking comparison and the report. Outputs go to `results/`.

## Configuration
Everything is in `config/config.yaml` (seed, split, severity table, thresholds, detector settings). Optional LLM: put `GEMINI_API_KEY=...` in a `.env` file (never committed); set `llm.provider: none` to disable.

## Results (single seed, test split of 30,440 alerts)
| Item | Result |
| --- | --- |
| XGBoost macro-F1, 2 / 6 / 15 classes (corrected) | 0.987 / 0.967 / 0.938 |
| XGBoost macro-F1, 2 / 6 / 15 classes (original recipe) | 1.000 / 0.972 / 0.938 |
| Autoencoder (corrected) | AUC-ROC 0.947, AUC-PR 0.991 |
| Orchestrator | 99.5% of attacks escalated, 0% rejected, 94.3% of normal rejected |
| Ranking vs reference severity (Spearman) | orchestrator 0.858, rules only 0.773, greedy 0.411, round-robin 0.001 |

## Evaluation notes
- Four columns (`dns.qry.name.len`, `mqtt.conack.flags`, `mqtt.protoname`, `mqtt.topic`) each predict the binary label alone; they are removed in the corrected protocol.
- Triage is tested with perfect input (true labels) and real input (detector outputs).

## Limitations
- One random seed; no confidence intervals.
- The severity table is a design hypothesis; the perfect-input score is 1.0 by construction.
- Rules are induced from data, not hand-written Sigma rules.
- Detectors are plain functions called by the orchestrator (no decentralized coordination yet).
- Published scores are not reproduced here.

## Roadmap
Detector microservices (FastAPI, Docker), experiment tracking and CI, memory-augmented autoencoder, local LLM fallback, Streamlit dashboard with an LLM chat, Contract Net coordination under failures and malicious agents, 20 seeds with confidence intervals.

## License
MIT. The dataset has its own terms: cite the Edge-IIoTset paper (IEEE Access, 2022).