import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iot_soc.data import load_config  # noqa: E402
from iot_soc.metrics import brier_score, ece_score  # noqa: E402
from iot_soc.orchestrator import ESCALATE, REJECT, UNDECIDED, decide, score  # noqa: E402
from iot_soc.report import validate  # noqa: E402
from iot_soc.rules import apply_rules  # noqa: E402

CFG = load_config()


def det(**kw):
    base = {"rule_type": ["Normal"], "rule_conf": [0.0], "rule_id": [""],
            "xgb_p_attack": [0.0], "xgb_attack_type": ["Normal"], "xgb_attack_p": [1.0],
            "ae_score": [0.0], "ae_flag": [False]}
    base.update({k: [v] for k, v in kw.items()})
    return pd.DataFrame(base)


def test_perfect_probabilities_have_zero_error():
    proba = np.eye(3)
    y = np.array([0, 1, 2])
    assert ece_score(proba, y) == pytest.approx(0.0)
    assert brier_score(proba, y) == pytest.approx(0.0)


def test_confident_attack_is_escalated():
    d = det(xgb_p_attack=0.95, xgb_attack_type="DDoS_UDP", xgb_attack_p=0.95)
    assert decide(d, CFG, [])["decision"].iloc[0] == ESCALATE


def test_rejection_needs_all_detectors_quiet():
    assert decide(det(xgb_p_attack=0.02), CFG, [])["decision"].iloc[0] == REJECT
    noisy = det(xgb_p_attack=0.02, ae_flag=True)
    assert decide(noisy, CFG, [])["decision"].iloc[0] == UNDECIDED


def test_two_detectors_down_gives_indeterminate():
    d = det(xgb_p_attack=0.99, xgb_attack_type="XSS", xgb_attack_p=0.99)
    assert decide(d, CFG, ["rules", "ae"])["decision"].iloc[0] == UNDECIDED


def test_rejected_alert_has_zero_criticality():
    decided = decide(det(xgb_p_attack=0.02), CFG, [])
    assert score(decided, CFG)["criticality"].iloc[0] == 0.0


def test_report_validation_rejects_unsafe_text():
    item = {"rank": 1, "decision": "escalate", "attack_type": "XSS", "criticality": 0.5,
            "confidence": 0.9, "explanation": "ok"}
    validate(item, CFG)
    with pytest.raises(ValueError):
        validate({**item, "explanation": "<script>x</script>"}, CFG)


def test_rule_evaluator():
    rules = [{"id": "R01", "attack_type": "XSS", "confidence": 0.9,
              "conditions": [{"field": "a", "op": ">", "value": 1}]}]
    verdict, conf, rid = apply_rules(rules, pd.DataFrame({"a": [0, 2]}))
    assert list(verdict) == ["Normal", "XSS"]
    assert list(rid) == ["", "R01"]