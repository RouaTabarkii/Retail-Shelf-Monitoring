"""Détection de drift (Evidently) à partir des logs de prédiction.

python -m src.monitoring.drift --set-reference   # fige les logs actuels comme référence
python -m src.monitoring.drift                   # compare les logs récents à la référence
Code retour 2 = drift ou dégradation -> réentraînement à déclencher.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ["brightness", "contrast", "sharpness", "num_boxes", "num_gaps"]
MIN_ROWS = 30


def read_logs(path: Path) -> pd.DataFrame:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return pd.DataFrame(rows)


def features_of(logs: pd.DataFrame) -> pd.DataFrame:
    if logs.empty:
        return pd.DataFrame(columns=FEATURES)
    ok = logs[logs["status"] == 200]
    return ok.reindex(columns=FEATURES).dropna().astype(float)


def analyse(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    html: Path | None = None,
    threshold: float = 0.5,
) -> dict:
    snapshot = Report([DataDriftPreset(drift_share=threshold)]).run(
        current_data=current, reference_data=reference
    )
    if html:
        html.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html))
    share = next(
        float(m["value"]["share"])
        for m in snapshot.dict()["metrics"]
        if m["metric_name"].startswith("DriftedColumnsCount")
    )
    return {"drift_share": share, "drift_detected": share >= threshold}


def error_rate(logs: pd.DataFrame) -> float:
    return 0.0 if logs.empty else float((logs["status"] >= 500).mean())


def main() -> int:
    parser = argparse.ArgumentParser()
    log_dir = Path(os.getenv("LOG_DIR", str(ROOT / "logs")))
    parser.add_argument("--log", type=Path, default=log_dir / "predictions.jsonl")
    parser.add_argument(
        "--reference", type=Path, default=ROOT / "monitoring" / "reference.csv"
    )
    parser.add_argument("--window", type=int, default=500)
    parser.add_argument("--set-reference", action="store_true")
    args = parser.parse_args()

    logs = read_logs(args.log)
    data = features_of(logs)
    if len(data) < MIN_ROWS:
        print(f"Pas assez de données : {len(data)}/{MIN_ROWS}")
        return 0
    if args.set_reference:
        args.reference.parent.mkdir(exist_ok=True)
        data.to_csv(args.reference, index=False)
        print(f"Référence : {len(data)} lignes")
        return 0
    if not args.reference.exists():
        print("Aucune référence : lancer d'abord --set-reference")
        return 1

    status = analyse(
        pd.read_csv(args.reference),
        data.tail(args.window),
        args.log.parent / "drift_report.html",
    )
    status["error_rate"] = error_rate(logs.tail(args.window))
    (args.log.parent / "drift_status.json").write_text(json.dumps(status))
    print(status)
    return 2 if status["drift_detected"] or status["error_rate"] > 0.05 else 0


if __name__ == "__main__":
    sys.exit(main())
