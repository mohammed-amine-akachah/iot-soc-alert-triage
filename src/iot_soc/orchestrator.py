import json
import logging
from typing import Any, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

from iot_soc.data import ROOT, load_config, load_processed, setup_logging
from iot_soc.detectors import NORMAL, perfect_detections, run_detectors

log = logging.getLogger("orchestrator")
ESCALATE, REJECT, UNDECIDED = "escalate", "reject", "indeterminate"
ALL = {"rules", "xgb", "ae"}


class State(TypedDict, total=False):
    x: Any
    y: Any
    mode: str
    down: list
    det: Any
    decided: Any
    scored: Any
    ranked: Any


def decide(det, cfg, down):
    oc = cfg["orchestrator"]
    n = len(det)
    avail = ALL - set(down)
    out = pd.DataFrame(index=det.index)
    if len(avail) < 2:
        out["decision"] = UNDECIDED
        out["attack_type"] = "unknown"
        out["confidence"] = 0.0
        return out
    r_type = det["rule_type"].to_numpy(object)
    r_conf = det["rule_conf"].to_numpy(float)
    r_att = (r_type != NORMAL) if "rules" in avail else np.zeros(n, bool)
    a_flag = det["ae_flag"].to_numpy(bool) if "ae" in avail else np.zeros(n, bool)
    direct = r_att & (r_conf >= oc["high_confidence"])
    if "xgb" in avail:
        p_att = det["xgb_p_attack"].to_numpy(float)
        a_type = det["xgb_attack_type"].to_numpy(object)
        conf = det["xgb_attack_p"].to_numpy(float)
        escalate = p_att >= oc["t_escalate"]
        reject = ((1 - p_att) >= oc["t_reject"]) & ~r_att & ~a_flag
    else:
        a_type = np.where(r_att, r_type, "unknown").astype(object)
        conf = np.where(r_att, r_conf, 0.0)
        escalate = r_att
        reject = ~r_att & ~a_flag & (r_conf >= oc["t_reject"])
    decision = np.full(n, UNDECIDED, dtype=object)
    decision[reject] = REJECT
    decision[escalate] = ESCALATE
    decision[direct] = ESCALATE
    a_type = np.where(direct, r_type, a_type).astype(object)
    conf = np.where(direct, r_conf, conf)
    a_type = np.where(decision == REJECT, NORMAL, a_type).astype(object)
    out["decision"] = decision
    out["attack_type"] = a_type
    out["confidence"] = conf
    return out


def score(decided, cfg):
    sev = pd.Series(decided["attack_type"]).map(cfg["severity"]).fillna(
        cfg["orchestrator"]["default_severity"]).to_numpy(float)
    out = decided.copy()
    out["criticality"] = sev * decided["confidence"].to_numpy(float)
    out.loc[out["decision"] == REJECT, "criticality"] = 0.0
    return out


def to_ocsf(alert_id, row):
    c = float(row["criticality"])
    sev_id = 5 if c >= 0.8 else 4 if c >= 0.6 else 3 if c >= 0.4 else 2 if c >= 0.2 else 1
    return {
        "class_uid": 2004, "class_name": "Detection Finding", "activity_name": "Create",
        "severity_id": sev_id, "risk_score": round(c * 100, 1),
        "confidence": round(float(row["confidence"]), 4),
        "finding_info": {"uid": str(alert_id), "title": str(row["attack_type"])},
        "disposition": str(row["decision"]),
    }


def build_graph(cfg):
    def detect(state):
        if state["mode"] == "perfect":
            return {"det": perfect_detections(state["y"], cfg)}
        return {"det": run_detectors(state["x"], cfg)}

    def decide_node(state):
        return {"decided": decide(state["det"], cfg, state["down"])}

    def score_node(state):
        return {"scored": score(state["decided"], cfg)}

    def rank_node(state):
        d = state["scored"]
        alerts = d[d["decision"] != REJECT].sort_values(
            "criticality", ascending=False, kind="stable").copy()
        alerts["rank"] = np.arange(1, len(alerts) + 1)
        return {"ranked": alerts}

    g = StateGraph(State)
    for name, fn in (("detect", detect), ("decide", decide_node),
                     ("score", score_node), ("rank", rank_node)):
        g.add_node(name, fn)
    g.add_edge(START, "detect")
    g.add_edge("detect", "decide")
    g.add_edge("decide", "score")
    g.add_edge("score", "rank")
    g.add_edge("rank", END)
    return g.compile()


def orchestrate(graph, x, y, mode="real", down=()):
    return graph.invoke({"x": x, "y": y, "mode": mode, "down": list(down)})


def summarize(name, scored, yb):
    d = scored["decision"].to_numpy(object)
    att = yb == 1
    row = {"scenario": name}
    for k in (ESCALATE, REJECT, UNDECIDED):
        row["n_" + k] = int((d == k).sum())
    row["attacks_escalated"] = float((d[att] == ESCALATE).mean())
    row["attacks_rejected"] = float((d[att] == REJECT).mean())
    row["normal_escalated"] = float((d[~att] == ESCALATE).mean())
    row["normal_rejected"] = float((d[~att] == REJECT).mean())
    return row


def main():
    cfg = load_config()
    setup_logging(cfg)
    log.info("Orchestrator started")
    lb, lm = cfg["columns"]["label_binary"], cfg["columns"]["label_multi"]
    _, xte, _, yte = load_processed("corrected", cfg)
    yb = yte[lb].astype(int).to_numpy()
    graph = build_graph(cfg)
    scenarios = [("real", []), ("real", ["rules"]), ("real", ["ae"]),
                 ("real", ["xgb"]), ("real", ["rules", "ae"]), ("perfect", [])]
    rows, main_ranked = [], None
    for mode, down in scenarios:
        res = orchestrate(graph, xte, yte, mode, down)
        name = "%s|down=%s" % (mode, ",".join(down) or "-")
        rows.append(summarize(name, res["scored"], yb))
        log.info("%s", rows[-1])
        if main_ranked is None:
            main_ranked = res["ranked"]
    out = ROOT / cfg["paths"]["results_dir"]
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "orchestrator_summary.csv", index=False)
    main_ranked.assign(true_type=yte[lm]).to_csv(out / "alerts_real_ranked.csv")
    top = [to_ocsf(i, r) for i, r in main_ranked.head(10).iterrows()]
    (out / "alerts_top10_ocsf.json").write_text(json.dumps(top, indent=2), encoding="utf-8")
    log.info("Top 5 alerts:\n%s", main_ranked.head(5).to_string())
    log.info("Orchestrator finished")


if __name__ == "__main__":
    main()