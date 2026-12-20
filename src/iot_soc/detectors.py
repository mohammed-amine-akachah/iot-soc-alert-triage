import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax

from iot_soc.autoencoder import prepare
from iot_soc.data import ROOT
from iot_soc.rules import apply_rules, load_rules

NORMAL = "Normal"


def run_detectors(x, cfg):
    verdict, rconf, rid = apply_rules(load_rules(cfg), x)
    xg = joblib.load(ROOT / "models" / "xgb_corrected_multi15.joblib")
    classes = np.array(xg["classes"], dtype=object)
    margins = xg["model"].predict(x.to_numpy("float32"), output_margin=True)
    proba = softmax(margins / xg["temperature"], axis=1)
    i_norm = int(np.where(classes == NORMAL)[0][0])
    masked = proba.copy()
    masked[:, i_norm] = -1.0
    best = masked.argmax(axis=1)
    ae = joblib.load(ROOT / "models" / "ae_corrected.joblib")
    z = prepare(ae["scaler"], x.to_numpy("float64"), ae["clip"])
    err = ((z - ae["model"].predict(z)) ** 2).mean(axis=1)
    return pd.DataFrame({
        "rule_type": verdict, "rule_conf": rconf, "rule_id": rid,
        "xgb_p_attack": 1.0 - proba[:, i_norm],
        "xgb_attack_type": classes[best],
        "xgb_attack_p": proba[np.arange(len(x)), best],
        "ae_score": err, "ae_flag": err > ae["tau"],
    })


def perfect_detections(y, cfg):
    """Perfect input: detector outputs built from the true labels."""
    t = y[cfg["columns"]["label_multi"]].astype(str).to_numpy()
    attack = t != NORMAL
    return pd.DataFrame({
        "rule_type": t, "rule_conf": 1.0, "rule_id": "",
        "xgb_p_attack": attack.astype(float), "xgb_attack_type": t,
        "xgb_attack_p": 1.0, "ae_score": attack.astype(float), "ae_flag": attack,
    })