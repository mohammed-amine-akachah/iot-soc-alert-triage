import logging
import time

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from iot_soc.data import ROOT, load_config, load_processed, setup_logging
from iot_soc.metrics import all_metrics

log = logging.getLogger("ml")
TASKS = ["binary", "multi6", "multi15"]
PROTOCOLS = ["original", "corrected"]


def make_target(y, task, cfg):
    lb, lm = cfg["columns"]["label_binary"], cfg["columns"]["label_multi"]
    if task == "binary":
        return y[lb].astype(int).astype(str)
    if task == "multi6":
        t = y[lm].map(cfg["groups6"])
        if t.isna().any():
            raise ValueError("Unmapped classes: %s" % sorted(y[lm][t.isna()].unique()))
        return t
    return y[lm].astype(str)


def fit_temperature(logits, y):
    idx = np.arange(len(y))

    def nll(t):
        return -log_softmax(logits / t, axis=1)[idx, y].mean()

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def run_task(protocol, task, seed, cfg, data):
    xtr, xte, ytr, yte = data
    ttr, tte = make_target(ytr, task, cfg), make_target(yte, task, cfg)
    enc = LabelEncoder().fit(ttr)
    ytr_i, yte_i = enc.transform(ttr), enc.transform(tte)
    Xtr, Xte = xtr.to_numpy("float32"), xte.to_numpy("float32")
    Xa, Xv, ya, yv = train_test_split(
        Xtr, ytr_i, test_size=cfg["ml"]["val_size"], random_state=seed, stratify=ytr_i)
    bins = cfg["ml"]["ece_bins"]
    meta = {"protocol": protocol, "task": task, "seed": seed}
    rows = []

    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=cfg["ml"]["rf"]["n_estimators"], n_jobs=-1, random_state=seed)
    rf.fit(Xa, ya)
    m = all_metrics(rf.predict_proba(Xte), yte_i, bins)
    rows.append({**meta, "model": "rf", **m, "temperature": np.nan,
                 "seconds": round(time.time() - t0, 1)})

    t0 = time.time()
    xp = cfg["ml"]["xgb"]
    xgb = XGBClassifier(
        objective="multi:softprob", num_class=len(enc.classes_),
        n_estimators=xp["n_estimators"],
        max_depth=xp["max_depth"], learning_rate=xp["learning_rate"],
        tree_method="hist", n_jobs=-1, random_state=seed)
    xgb.fit(Xa, ya)
    mv = xgb.predict(Xv, output_margin=True)
    mt = xgb.predict(Xte, output_margin=True)
    temp = fit_temperature(mv, yv)
    secs = round(time.time() - t0, 1)
    rows.append({**meta, "model": "xgb_raw", **all_metrics(softmax(mt, axis=1), yte_i, bins),
                 "temperature": 1.0, "seconds": secs})
    rows.append({**meta, "model": "xgb_cal", **all_metrics(softmax(mt / temp, axis=1), yte_i, bins),
                 "temperature": temp, "seconds": secs})

    for r in rows:
        log.info("%s %s seed=%d %s macro_f1=%.4f ece=%.4f",
                 protocol, task, seed, r["model"], r["macro_f1"], r["ece"])
    saved = {"model": xgb, "temperature": temp, "classes": enc.classes_.tolist()}
    return rows, saved


def main():
    cfg = load_config()
    setup_logging(cfg)
    log.info("ML evaluation started")
    out = ROOT / cfg["paths"]["results_dir"]
    out.mkdir(exist_ok=True)
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    rows = []
    for protocol in PROTOCOLS:
        data = load_processed(protocol, cfg)
        for task in TASKS:
            for i, seed in enumerate(cfg["ml"]["seeds"]):
                r, saved = run_task(protocol, task, seed, cfg, data)
                rows += r
                if protocol == "corrected" and task == "multi15" and i == 0:
                    joblib.dump(saved, models_dir / "xgb_corrected_multi15.joblib")
    res = pd.DataFrame(rows)
    res.to_csv(out / "ml_results.csv", index=False)
    cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "ece", "brier"]
    summ = res.groupby(["protocol", "task", "model"])[cols].agg(["mean", "std"])
    summ.to_csv(out / "ml_summary.csv")
    log.info("Macro-F1:\n%s", res.groupby(["protocol", "task", "model"])["macro_f1"]
             .mean().round(4).unstack("model").to_string())
    log.info("ML evaluation finished")


if __name__ == "__main__":
    main()