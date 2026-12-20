import json
import logging

import numpy as np
import yaml
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from iot_soc.data import ROOT, load_config, load_processed, setup_logging

log = logging.getLogger("rules")
OPS = {"<=": np.less_equal, ">": np.greater}


def induce_rules(xtr, ytr, cfg):
    rc = cfg["rules"]
    tree = DecisionTreeClassifier(
        max_leaf_nodes=rc["max_leaf_nodes"], min_samples_leaf=rc["min_samples_leaf"],
        random_state=cfg["seed"])
    tree.fit(xtr.to_numpy("float32"), ytr)
    t, names, classes = tree.tree_, list(xtr.columns), tree.classes_
    rules = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            counts = t.value[node][0]
            k = int(counts.argmax())
            rules.append({
                "id": "R%02d" % (len(rules) + 1),
                "attack_type": str(classes[k]),
                "confidence": round(float(counts[k] / counts.sum()), 4),
                "support": int(t.n_node_samples[node]),
                "conditions": [dict(c) for c in conds],
            })
            return
        field, thr = names[t.feature[node]], round(float(t.threshold[node]), 6)
        walk(t.children_left[node], conds + [{"field": field, "op": "<=", "value": thr}])
        walk(t.children_right[node], conds + [{"field": field, "op": ">", "value": thr}])

    walk(0, [])
    return rules


def apply_rules(rules, x):
    n = len(x)
    verdict = np.full(n, "Normal", dtype=object)
    confidence = np.zeros(n)
    rule_id = np.full(n, "", dtype=object)
    for r in rules:
        mask = np.ones(n, dtype=bool)
        for c in r["conditions"]:
            mask &= OPS[c["op"]](x[c["field"]].to_numpy(), c["value"])
        verdict[mask] = r["attack_type"]
        confidence[mask] = r["confidence"]
        rule_id[mask] = r["id"]
    return verdict, confidence, rule_id


def load_rules(cfg):
    path = ROOT / cfg["rules"]["rules_file"]
    return yaml.safe_load(path.read_text(encoding="utf-8"))["rules"]


def main():
    cfg = load_config()
    setup_logging(cfg)
    log.info("Rule detector started")
    lb, lm = cfg["columns"]["label_binary"], cfg["columns"]["label_multi"]
    xtr, xte, ytr, yte = load_processed("corrected", cfg)

    rules = induce_rules(xtr, ytr[lm].astype(str), cfg)
    path = ROOT / cfg["rules"]["rules_file"]
    path.write_text(yaml.safe_dump({"rules": rules}, sort_keys=False), encoding="utf-8")
    log.info("Wrote %d rules to %s", len(rules), cfg["rules"]["rules_file"])
    for r in rules:
        log.info("%s %s confidence=%.4f support=%d conditions=%d",
                 r["id"], r["attack_type"], r["confidence"], r["support"], len(r["conditions"]))

    verdict, conf, _ = apply_rules(load_rules(cfg), xte)
    y15 = yte[lm].astype(str).to_numpy()
    yb = yte[lb].astype(int).to_numpy()
    pb = (verdict != "Normal").astype(int)
    res = {
        "n_rules": len(rules),
        "accuracy_15": float(accuracy_score(y15, verdict)),
        "macro_f1_15": float(f1_score(y15, verdict, average="macro")),
        "macro_f1_binary": float(f1_score(yb, pb, average="macro")),
        "recall_attack": float(pb[yb == 1].mean()),
        "false_alarm_rate": float(pb[yb == 0].mean()),
        "share_high_confidence": float((conf >= cfg["rules"]["high_confidence"]).mean()),
    }
    out = ROOT / cfg["paths"]["results_dir"]
    out.mkdir(exist_ok=True)
    (out / "rules_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log.info("Results: %s", {k: round(v, 4) for k, v in res.items()})
    log.info("Rule detector finished")


if __name__ == "__main__":
    main()