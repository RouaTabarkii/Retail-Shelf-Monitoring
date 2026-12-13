from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
CANDIDATE = ROOT / "models" / "candidate"
EVAL_FILE = ROOT / "metrics" / "eval.json"


def load_params(path: Path | None = None) -> dict:
    with open(path or ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
