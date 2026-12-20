# iot-soc-alert-triage

Multi-agent IoT attack detection and SOC alert triage on Edge-IIoTset.

> Work in progress: full documentation (installation, demo, results, limits, license) is completed at the end of the build.

## Roadmap

### Productive extensions
- Detector microservices (FastAPI REST + Docker), one per detector.
- Experiment and data tracking (MLflow, DVC) and continuous integration.
- Rule detector built on pySigma instead of the in-house YAML evaluator.
- Tabular memory-augmented autoencoder (MemAE) as production anomaly detector, replacing the dense baseline; calibrated anomaly score (Platt scaling on log reconstruction error), quantile-based alert threshold, read-only memory at inference.
- Local LLM for the report agent (no tools, schema-validated output, no raw traffic fields in the prompt).
- Streamlit dashboard, then a React/TypeScript interface over a FastAPI backend.
- Append-only audit log and a SQLite checkpointer for the orchestrator.
- Full evaluation with 20 random seeds and 95% confidence intervals.

### Research directions
- Centralized orchestration vs decentralized Contract Net coordination (FIPA-ACL messages), under injected failures and a malicious agent, with a reputation score.
- Asymmetry rule (rejecting needs more evidence than escalating), solver-computed optimality gap, multi-objective metaheuristic to tune utility weights, fuzzy-logic confidence.
- Autoencoder study: MemAE vs MCM vs DRL vs dense baseline, with non-deep baselines (ECOD, CBLOF) and leave-one-family-out evaluation for zero-day detection.
- Tabular transformer (FT-Transformer) vs XGBoost on the same protocol.
- Second dataset (CIC-IoT2023) and cross-dataset generalization.
- Prompt-injection resilience compared with a published benchmark; reproduction of published results; Wilcoxon tests and ablations.