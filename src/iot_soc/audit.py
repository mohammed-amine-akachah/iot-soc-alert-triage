import json
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(ROOT / cfg["paths"]["log_file"], encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger("audit")
    log.info("Audit started")

    csv_path = ROOT / cfg["paths"]["raw_csv"]
    if not csv_path.exists():
        log.error("File not found: %s", csv_path)
        sys.exit(1)

    df = pd.read_csv(csv_path, low_memory=False)
    log.info("Loaded shape=%s", df.shape)

    lb, lm = cfg["columns"]["label_binary"], cfg["columns"]["label_multi"]
    for col in (lb, lm):
        if col not in df.columns:
            log.error("Missing label column %s. Columns: %s", col, list(df.columns))
            sys.exit(1)
    log.info("Binary labels:\n%s", df[lb].value_counts().to_string())
    log.info("Multi labels:\n%s", df[lm].value_counts().to_string())

    dups = int(df.duplicated().sum())
    log.info("Exact duplicates: %d", dups)

    non_num = df.select_dtypes(exclude="number").columns.tolist()
    log.info("Non-numeric columns: %s", non_num)

    n = len(df)
    baseline = float(df[lm].value_counts(normalize=True).iloc[0])
    thr = cfg["audit"]["purity_threshold"]
    max_u = cfg["audit"]["max_unique_for_check"]
    suspects = []
    for col in df.columns:
        if col in (lb, lm):
            continue
        nun = int(df[col].nunique(dropna=False))
        if nun < 2 or nun > max_u:
            continue
        purity = float(
            df.groupby([col, lm], dropna=False).size().groupby(level=0).max().sum() / n
        )
        if purity >= thr:
            suspects.append({"column": col, "nunique": nun, "purity": round(purity, 4)})
            log.warning("Leak suspect: %s nunique=%d purity=%.4f", col, nun, purity)

    out = {
        "shape": list(df.shape),
        "duplicates": dups,
        "majority_share": baseline,
        "non_numeric": non_num,
        "suspects": suspects,
    }
    res_dir = ROOT / cfg["paths"]["results_dir"]
    res_dir.mkdir(exist_ok=True)
    (res_dir / "audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log.info("Audit finished")


if __name__ == "__main__":
    main()