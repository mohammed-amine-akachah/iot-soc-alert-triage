import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from iot_soc import autoencoder, dashboard, data, ml, orchestrator, rules, shift, triage  # noqa: E402
from iot_soc.data import load_config, setup_logging  # noqa: E402


def missing(*paths):
    return any(not (ROOT / p).exists() for p in paths)


def main():
    parser = argparse.ArgumentParser(description="End-to-end alert triage demo")
    parser.add_argument("--rebuild", action="store_true",
                        help="redo data preparation and model training")
    args = parser.parse_args()
    cfg = load_config()
    setup_logging(cfg)
    if args.rebuild or missing("data/processed/corrected_train.parquet"):
        data.main()
    if args.rebuild or missing("models/xgb_corrected_multi15.joblib"):
        ml.main()
    if args.rebuild or missing("models/ae_corrected.joblib"):
        autoencoder.main()
    if args.rebuild or missing("config/rules.yaml"):
        rules.main()
    orchestrator.main()
    triage.main()
    shift.main()
    dashboard.main()


if __name__ == "__main__":
    main()