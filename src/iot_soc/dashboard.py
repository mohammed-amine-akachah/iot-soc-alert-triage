import json
import logging
from pathlib import Path

from iot_soc import shift
from iot_soc.data import ROOT, load_config, setup_logging

log = logging.getLogger("dashboard")
TEMPLATE = Path(__file__).with_name("dashboard_template.html")


def main():
    cfg = load_config()
    setup_logging(cfg)
    res_dir = ROOT / cfg["paths"]["results_dir"]
    src = res_dir / "shift_data.json"
    if not src.exists():
        shift.main()
    data = json.loads(src.read_text(encoding="utf-8"))
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload)
    (res_dir / "dashboard.html").write_text(html, encoding="utf-8")
    log.info("Dashboard written to results/dashboard.html")


if __name__ == "__main__":
    main()