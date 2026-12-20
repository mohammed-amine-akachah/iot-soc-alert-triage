import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score

from iot_soc.data import ROOT, load_config, load_processed, setup_logging
from iot_soc.detectors import NORMAL
from iot_soc.orchestrator import build_graph, orchestrate

log = logging.getLogger("triage")


def reference(y, cfg):
    types = y[cfg["columns"]["label_multi"]].astype(str)
    return types.map(cfg["severity"]).to_numpy(float)


def method_scores(det, cfg, scored):
    sev = cfg["severity"]
    rule_sev = pd.Series(det["rule_type"]).map(sev).fillna(
        cfg["orchestrator"]["default_severity"]).to_numpy(float)
    is_att = det["rule_type"].to_numpy(object) != NORMAL
    return {
        "round_robin": -np.arange(len(det), dtype=float),
        "greedy_confidence": det["xgb_p_attack"].to_numpy(float),
        "rules_only": np.where(is_att, det["rule_conf"].to_numpy(float) * rule_sev, 0.0),
        "orchestrator": scored["criticality"].to_numpy(float),
    }


def evaluate(score, ref, ks):
    out = {"spearman": float(spearmanr(score, ref).statistic)}
    order = np.argsort(-score, kind="stable")
    for k in ks:
        top = order[:k]
        out["attack_share@%d" % k] = float((ref[top] > 0).mean())
        out["mean_severity@%d" % k] = float(ref[top].mean())
        out["ndcg@%d" % k] = float(ndcg_score(ref.reshape(1, -1), score.reshape(1, -1), k=k))
    return out


def main():
    cfg = load_config()
    setup_logging(cfg)
    log.info("Triage comparison started")
    _, xte, _, yte = load_processed("corrected", cfg)
    ref = reference(yte, cfg)
    graph = build_graph(cfg)
    rows = []
    for mode in ("perfect", "real"):
        res = orchestrate(graph, xte, yte, mode, [])
        scores = method_scores(res["det"], cfg, res["scored"])
        for name, s in scores.items():
            rows.append({"input": mode, "method": name, **evaluate(s, ref, cfg["triage"]["k_list"])})
        log.info("Done input=%s", mode)
    df = pd.DataFrame(rows)
    out = ROOT / cfg["paths"]["results_dir"]
    out.mkdir(exist_ok=True)
    df.to_csv(out / "triage_comparison.csv", index=False)
    log.info("Triage comparison:\n%s", df.set_index(["input", "method"]).round(4).to_string())
    orch = df[df["method"] == "orchestrator"].set_index("input")
    gap = (orch.loc["perfect"].drop("method") - orch.loc["real"].drop("method")).round(4)
    log.info("Gap perfect - real (orchestrator):\n%s", gap.to_string())
    log.info("Triage comparison finished")


if __name__ == "__main__":
    main()