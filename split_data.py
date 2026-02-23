import os
import random
import shutil
from pathlib import Path

random.seed(42)

BASE = Path(__file__).parent
TRAIN_DIR = BASE / "data" / "train"
VAL_DIR = BASE / "data" / "val"

SPLIT = 0.2  # 20% para validação

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

for cls in ["cats", "dogs"]:
    src = TRAIN_DIR / cls
    dst = VAL_DIR / cls

    ensure_dir(dst)

    images = [p for p in src.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
    random.shuffle(images)

    n_val = int(len(images) * SPLIT)
    val_images = images[:n_val]

    print(f"{cls}: total={len(images)} | val={n_val}")

    for p in val_images:
        shutil.move(str(p), str(dst / p.name))

print("✅ Split concluído.")
