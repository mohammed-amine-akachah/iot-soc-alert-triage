import json
import logging
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("data")


def load_config():
    return yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))


def setup_logging(cfg):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(ROOT / cfg["paths"]["log_file"], encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def base_clean(df, cfg):
    n0 = len(df)
    cols = [c for c in cfg["original"]["drop_columns"] if c in df.columns]
    df = df.drop(columns=cols)
    df = df.dropna()
    n1 = len(df)
    df = df.drop_duplicates()
    log.info("Dropped %d columns; rows %d -> %d (NaN) -> %d (duplicates)",
             len(cols), n0, n1, len(df))
    return df.reset_index(drop=True)


def split_xy(df, cfg):
    lb, lm = cfg["columns"]["label_binary"], cfg["columns"]["label_multi"]
    return df.drop(columns=[lb, lm]), df[[lb, lm]]


def protocol_original(df, cfg):
    """Published-style recipe (reconstructed): shuffle, encode on all data, random split."""
    seed = cfg["seed"]
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    x, y = split_xy(df, cfg)
    cat = x.select_dtypes(exclude="number").columns.tolist()
    x = pd.get_dummies(x, columns=cat, dtype="float32").astype("float32")
    xtr, xte, ytr, yte = train_test_split(
        x, y, test_size=cfg["split"]["test_size"], random_state=seed)
    return xtr, xte, ytr, yte


def leak_audit(xtr, y_multi, cfg):
    """Score each single column by how well a small tree predicts the attack type."""
    seed = cfg["seed"]
    a, b, ya, yb = train_test_split(
        xtr, y_multi, test_size=cfg["corrected"]["leak_holdout"],
        random_state=seed, stratify=y_multi)
    rows = []
    for col in xtr.columns:
        if pd.api.types.is_numeric_dtype(xtr[col]):
            fa, fb = a[col].to_numpy(), b[col].to_numpy()
        else:
            cats = pd.Categorical(a[col].astype(str)).categories
            fa = pd.Categorical(a[col].astype(str), categories=cats).codes
            fb = pd.Categorical(b[col].astype(str), categories=cats).codes
        tree = DecisionTreeClassifier(
            max_depth=cfg["corrected"]["leak_tree_depth"], random_state=seed)
        tree.fit(fa.reshape(-1, 1), ya)
        score = balanced_accuracy_score(yb, tree.predict(fb.reshape(-1, 1)))
        rows.append({"column": col, "balanced_accuracy": round(float(score), 4)})
    rows.sort(key=lambda r: r["balanced_accuracy"], reverse=True)
    return rows


def protocol_corrected(df, cfg):
    """Stratified frozen split, leak audit on train only, encoding fitted on train only."""
    seed = cfg["seed"]
    lm = cfg["columns"]["label_multi"]
    x, y = split_xy(df, cfg)
    xtr, xte, ytr, yte = train_test_split(
        x, y, test_size=cfg["split"]["test_size"], random_state=seed, stratify=y[lm])
    lb = cfg["columns"]["label_binary"]
    r_multi = leak_audit(xtr, ytr[lm], cfg)
    r_bin = leak_audit(xtr, ytr[lb].astype(str), cfg)
    best = {}
    for r in r_multi + r_bin:
        best[r["column"]] = max(best.get(r["column"], 0.0), r["balanced_accuracy"])
    ranking = sorted(
        ({"column": c, "balanced_accuracy": s} for c, s in best.items()),
        key=lambda r: r["balanced_accuracy"], reverse=True)
    for r in ranking[:5]:
        log.info("Top single-column score: %s = %.4f", r["column"], r["balanced_accuracy"])
    thr = cfg["corrected"]["leak_threshold"]
    flagged = [r["column"] for r in ranking if r["balanced_accuracy"] >= thr]
    if flagged:
        log.warning("Columns removed as leak suspects: %s", flagged)
    xtr, xte = xtr.drop(columns=flagged), xte.drop(columns=flagged)
    cat = xtr.select_dtypes(exclude="number").columns.tolist()
    xtr = pd.get_dummies(xtr, columns=cat, dtype="float32")
    xte = pd.get_dummies(xte, columns=cat, dtype="float32")
    xte = xte.reindex(columns=xtr.columns, fill_value=0.0)
    return xtr.astype("float32"), xte.astype("float32"), ytr, yte, ranking, flagged


def save(name, xtr, xte, ytr, yte, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for part, x, y in (("train", xtr, ytr), ("test", xte, yte)):
        full = pd.concat([x.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
        full.to_parquet(out_dir / f"{name}_{part}.parquet")
    log.info("Saved %s: train=%s test=%s", name, xtr.shape, xte.shape)


def load_processed(name, cfg):
    d = ROOT / cfg["paths"]["processed_dir"]
    lb, lm = cfg["columns"]["label_binary"], cfg["columns"]["label_multi"]
    out = []
    for part in ("train", "test"):
        df = pd.read_parquet(d / f"{name}_{part}.parquet")
        out.append((df.drop(columns=[lb, lm]), df[[lb, lm]]))
    (xtr, ytr), (xte, yte) = out
    return xtr, xte, ytr, yte


def main():
    cfg = load_config()
    setup_logging(cfg)
    log.info("Data preparation started")
    df = pd.read_csv(ROOT / cfg["paths"]["raw_csv"], low_memory=False)
    df = base_clean(df, cfg)
    out_dir = ROOT / cfg["paths"]["processed_dir"]
    lm = cfg["columns"]["label_multi"]

    xtr, xte, ytr, yte = protocol_original(df, cfg)
    save("original", xtr, xte, ytr, yte, out_dir)

    xtr_c, xte_c, ytr_c, yte_c, ranking, flagged = protocol_corrected(df, cfg)
    save("corrected", xtr_c, xte_c, ytr_c, yte_c, out_dir)

    report = {
        "rows_after_cleaning": len(df),
        "original": {"train": list(xtr.shape), "test": list(xte.shape)},
        "corrected": {"train": list(xtr_c.shape), "test": list(xte_c.shape)},
        "flagged_columns": flagged,
        "leak_ranking_top10": ranking[:10],
        "test_class_counts": yte_c[lm].value_counts().to_dict(),
    }
    res = ROOT / cfg["paths"]["results_dir"]
    res.mkdir(exist_ok=True)
    (res / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Data preparation finished")


if __name__ == "__main__":
    main()