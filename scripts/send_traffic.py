"""Envoie des images à l'API (démo, référence de drift).

python scripts/send_traffic.py data/samples --n 40 [--dark]
"""

import argparse
import itertools
from pathlib import Path

import cv2
import httpx

parser = argparse.ArgumentParser()
parser.add_argument("folder", type=Path)
parser.add_argument("--n", type=int, default=40)
parser.add_argument("--url", default="http://localhost:8000/predict")
parser.add_argument(
    "--dark", action="store_true", help="assombrit les images pour provoquer du drift"
)
args = parser.parse_args()

images = [
    p for p in sorted(args.folder.rglob("*")) if p.suffix.lower() in {".jpg", ".png"}
]
if not images:
    raise SystemExit(f"Aucune image dans {args.folder}")
for path in itertools.islice(itertools.cycle(images), args.n):
    img = cv2.imread(str(path))
    if args.dark:
        img = (img * 0.25).astype("uint8")
    data = cv2.imencode(".jpg", img)[1].tobytes()
    r = httpx.post(
        args.url, files={"file": (path.name, data, "image/jpeg")}, timeout=60
    )
    print(path.name, r.status_code)
