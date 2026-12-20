import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from iot_soc.data import ROOT, load_config, load_processed, setup_logging

log = logging.getLogger("autoencoder")


def prepare(scaler, x, clip):
    return np.clip(scaler.transform(x), -clip, clip)


def recon_error(model, scaler, x, clip):
    z = prepare(scaler, x, clip)
    return ((z - model.predict(z)) ** 2).mean(axis=1)


def run(protocol, cfg):
    ac = cfg["autoencoder"]
    seed = cfg["seed"]
    lb, lm = cfg["columns"]["label_binary"], cfg["columns"]["label_multi"]
    xtr, xte, ytr, yte = load_processed(protocol, cfg)

    normal = xtr[ytr[lb].astype(int) == 0].to_numpy("float64")
    fit_x, val_x = train_test_split(normal, test_size=ac["val_size"], random_state=seed)
    scaler = StandardScaler().fit(fit_x)
    z_fit = prepare(scaler, fit_x, ac["clip"])

    model = MLPRegressor(
        hidden_layer_sizes=tuple(ac["hidden"]), activation="relu",
        batch_size=ac["batch_size"], max_iter=ac["epochs"], random_state=seed)
    t0 = time.time()
    model.fit(z_fit, z_fit)
    secs = round(time.time() - t0, 1)

    tau = float(np.quantile(recon_error(model, scaler, val_x, ac["clip"]), 1 - ac["beta"]))
    err = recon_error(model, scaler, xte.to_numpy("float64"), ac["clip"])
    y = yte[lb].astype(int).to_numpy()
    flag = err > tau
    fpr, tpr, _ = roc_curve(y, err)

    res = {
        "protocol": protocol, "train_normal_rows": int(len(fit_x)), "tau": tau,
        "auc_roc": float(roc_auc_score(y, err)),
        "auc_pr": float(average_precision_score(y, err)),
        "recall_at_tau": float(flag[y == 1].mean()),
        "fpr_at_tau": float(flag[y == 0].mean()),
        "recall_at_fpr_1pct": float(np.interp(0.01, fpr, tpr)),
        "recall_at_fpr_5pct": float(np.interp(0.05, fpr, tpr)),
        "train_seconds": secs,
    }
    per_type = pd.Series(flag.astype(float)).groupby(yte[lm].to_numpy()).mean().round(4)
    log.info("%s: %s", protocol, {k: round(v, 4) if isinstance(v, float) else v
                                  for k, v in res.items()})
    log.info("Flag rate per type (Normal = false alarms):\n%s", per_type.to_string())
    return res, per_type, {"model": model, "scaler": scaler, "tau": tau, "clip": ac["clip"]}


def main():
    cfg = load_config()
    setup_logging(cfg)
    log.info("Autoencoder evaluation started")
    out = ROOT / cfg["paths"]["results_dir"]
    out.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    results = []
    per_types = {}
    for protocol in ("original", "corrected"):
        res, per_type, saved = run(protocol, cfg)
        results.append(res)
        per_types[protocol] = per_type
        joblib.dump(saved, ROOT / "models" / f"ae_{protocol}.joblib")
    (out / "ae_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(per_types).to_csv(out / "ae_flag_rate_per_type.csv")
    log.info("Autoencoder evaluation finished")


if __name__ == "__main__":
    main()