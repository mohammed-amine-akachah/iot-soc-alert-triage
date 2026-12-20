import logging
import re

import pandas as pd
import yaml

from iot_soc.data import ROOT, load_config, load_processed, setup_logging
from iot_soc.llm import enhance
from iot_soc.orchestrator import build_graph, orchestrate

log = logging.getLogger("report")
DECISIONS = {"escalate", "reject", "indeterminate"}
RULE_ID = re.compile(r"^R\d{2}$")
FORBIDDEN = set("<>{}`")
SPEC = {"rank": int, "decision": str, "attack_type": str,
        "criticality": float, "confidence": float, "explanation": str}


def load_templates(cfg):
    return yaml.safe_load((ROOT / cfg["report"]["templates_file"]).read_text(encoding="utf-8"))


def validate(item, cfg):
    if set(item) != set(SPEC):
        raise ValueError("unexpected keys")
    for key, typ in SPEC.items():
        if not isinstance(item[key], typ):
            raise ValueError("bad type: %s" % key)
    if item["decision"] not in DECISIONS:
        raise ValueError("bad decision")
    if item["attack_type"] not in set(cfg["severity"]) | {"unknown"}:
        raise ValueError("bad attack type")
    text = item["explanation"]
    if len(text) > cfg["report"]["max_length"]:
        raise ValueError("explanation too long")
    if any(ord(c) < 32 or c in FORBIDDEN for c in text):
        raise ValueError("forbidden character")


def build_report(rank, row, det_row, cfg, tpl):
    lang = cfg["report"]["language"]
    frames = tpl["frames"][lang]
    atype = str(row["attack_type"])
    atype = atype if atype in cfg["severity"] else "unknown"
    text = tpl["types"].get(atype, {}).get(lang) or tpl["generic"][lang]
    sev = float(cfg["severity"].get(atype, cfg["orchestrator"]["default_severity"]))
    parts = []
    rid = str(det_row["rule_id"])
    if RULE_ID.match(rid):
        parts.append(frames["rule"].format(rid=rid, conf=float(det_row["rule_conf"])))
    parts.append(frames["classifier"].format(p=float(det_row["xgb_p_attack"])))
    if bool(det_row["ae_flag"]):
        parts.append(frames["anomaly"])
    explanation = frames["alert"].format(
        rank=int(rank), decision=str(row["decision"]), attack_type=atype,
        crit=float(row["criticality"]), sev=sev, conf=float(row["confidence"]),
        evidence="; ".join(parts), what=text["what"], action=text["action"])
    item = {"rank": int(rank), "decision": str(row["decision"]), "attack_type": atype,
            "criticality": float(row["criticality"]), "confidence": float(row["confidence"]),
            "explanation": explanation}
    validate(item, cfg)
    return item


def main():
    cfg = load_config()
    setup_logging(cfg)
    log.info("Report agent started")
    _, xte, _, yte = load_processed("corrected", cfg)
    res = orchestrate(build_graph(cfg), xte, yte, "real", [])
    ranked, det, scored = res["ranked"], res["det"], res["scored"]
    tpl = load_templates(cfg)
    items = [build_report(r["rank"], r, det.loc[i], cfg, tpl)
             for i, r in ranked.head(cfg["report"]["top_n"]).iterrows()]
    items, source = enhance(items, cfg, validate)
    counts = scored["decision"].value_counts().to_dict()
    lines = ["# Alert triage demo", "", "Explanation source: %s" % source, "",
             "Decisions on %d test alerts: %s" % (
                 len(scored), ", ".join("%s=%d" % kv for kv in sorted(counts.items()))),
             "", "## Top alerts", ""]
    for it in items:
        lines += ["- " + it["explanation"], ""]
    comp = ROOT / cfg["paths"]["results_dir"] / "triage_comparison.csv"
    if comp.exists():
        df = pd.read_csv(comp)
        df = df[df["input"] == "real"]
        lines += ["## Ranking quality (real detector outputs)", "",
                  "| Method | Spearman | NDCG@5000 |", "| --- | --- | --- |"]
        for _, r in df.iterrows():
            lines.append("| %s | %.3f | %.3f |" % (r["method"], r["spearman"], r["ndcg@5000"]))
    text = "\n".join(lines) + "\n"
    out = ROOT / cfg["paths"]["results_dir"]
    out.mkdir(exist_ok=True)
    (out / "demo_report.md").write_text(text, encoding="utf-8")
    print(text)
    log.info("Report agent finished")


if __name__ == "__main__":
    main()