"""Orchestration Prefect : ingestion -> drift -> pipeline DVC -> registry.

python flows/pipeline_flow.py            # exécution unique
python flows/pipeline_flow.py --force    # réentraîne même sans nouveauté
python flows/pipeline_flow.py --serve    # planification (chaque lundi 02:00)
"""

import shutil
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.common import load_params  # noqa: E402


def run(*cmd: str) -> int:
    return subprocess.run(cmd, cwd=ROOT).returncode


@task(retries=2, retry_delay_seconds=30)
def ingest(min_new: int = 50) -> bool:
    """Ajoute les images annotées de data/incoming au dataset (si source != synthetic)."""
    cfg = load_params()["data"]
    incoming = ROOT / "data" / "incoming"
    pairs = [
        (img, img.with_suffix(".txt"))
        for img in sorted(incoming.glob("*.jpg"))
        if img.with_suffix(".txt").exists()
    ]
    if cfg["source"] == "synthetic" or len(pairs) < min_new:
        get_run_logger().info("%d nouvelles images annotées", len(pairs))
        return False
    dataset = ROOT / cfg["source"]
    for img, label in pairs:
        shutil.move(img, dataset / "images" / "train" / img.name)
        shutil.move(label, dataset / "labels" / "train" / label.name)
    return True


@task
def check_drift() -> bool:
    code = run(sys.executable, "-m", "src.monitoring.drift")
    if code not in (0, 2):
        get_run_logger().warning("Drift non évalué (code %d)", code)
    return code == 2


@task(retries=1, retry_delay_seconds=60)
def reproduce(force: bool) -> None:
    cmd = [sys.executable, "-m", "dvc", "repro"] + (["--force"] if force else [])
    if run(*cmd) != 0:
        raise RuntimeError("dvc repro a échoué")


@task(retries=3, retry_delay_seconds=20)
def register_model() -> dict:
    from src.pipeline.register import register

    return register()


@flow(name="retail-shelf-training")
def training_flow(force: bool = False):
    new_data = ingest()
    drift = check_drift()
    if not (force or new_data or drift):
        get_run_logger().info("Rien à faire : ni nouvelles données ni drift")
        return None
    reproduce(force=True)  # les données sources ne sont pas des deps DVC
    return register_model()


if __name__ == "__main__":
    if "--serve" in sys.argv:
        training_flow.serve(name="weekly-retraining", cron="0 2 * * 1")
    else:
        training_flow(force="--force" in sys.argv)
