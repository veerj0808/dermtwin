import subprocess
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, ".")
ok = True

def check(name, cond, detail=""):
    global ok
    if not cond:
        ok = False
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

# 1. Files exist
print("\n== Files ==")
for f in ["src/make_splits.py", "src/preprocess.py", "src/segment.py",
          "src/abcd.py", "splits/splits.csv", "check_pipeline.py",
          "checks/1_hair_removal.png", "checks/2_segmentation.png",
          "checks/abcd_sample.csv", ".gitignore"]:
    check(f"exists: {f}", Path(f).exists())

# 2. Dataset
print("\n== Dataset ==")
check("metadata CSV present", Path("data/HAM10000_metadata.csv").exists())
imgs = list(Path("data").rglob("*.jpg"))
check("10015 images found", len(imgs) == 10015, f"(found {len(imgs)})")

# 3. Split file
print("\n== splits.csv ==")
s = pd.read_csv("splits/splits.csv")
check("10015 rows", len(s) == 10015, f"(found {len(s)})")
check("columns correct", list(s.columns) == ["image_id", "lesion_id", "label", "split"])
check("splits are train/val/test", set(s["split"]) == {"train", "val", "test"})
check("7 classes present", s["label"].nunique() == 7, f"(found {s['label'].nunique()})")
check("no missing values", s.isna().sum().sum() == 0)
leaks = (s.groupby("lesion_id")["split"].nunique() > 1).sum()
check("no lesion in two splits", leaks == 0, f"(leaking lesions: {leaks})")
on_disk = {p.stem for p in imgs}
missing = set(s["image_id"]) - on_disk
check("every splits.csv image exists on disk", len(missing) == 0, f"(missing: {len(missing)})")

# 4. Functions
print("\n== Functions ==")
try:
    from src.preprocess import remove_hair
    from src.segment import segment_lesion
    from src.abcd import extract_abcd
    check("modules import", True)
except Exception as e:
    check("modules import", False, f"({e})")
    sys.exit(1)

img = cv2.imread(str(imgs[0]))
clean = remove_hair(img)
check("remove_hair keeps image shape", clean.shape == img.shape)

keys = {"asymmetry", "compactness", "solidity", "color_std", "area_px", "diameter_px"}
results = []
for p in imgs[:50]:
    im = cv2.imread(str(p))
    mask = segment_lesion(im)
    check_mask = mask is None or str(mask.dtype) == "uint8"
    if not check_mask:
        ok = False
        print(f"[FAIL] mask dtype wrong for {p.name}")
    results.append(extract_abcd(im, mask))

good = [r for r in results if r is not None]
check("ABCD keys correct", all(set(r) == keys for r in good))
check("ABCD works on at least 40 of 50 images", len(good) >= 40, f"({len(good)}/50)")

# 5. Git
print("\n== Git ==")
tracked = sh("git ls-files").splitlines()
check("data/ not tracked", not any(t.startswith("data/") for t in tracked))
check(".venv/ not tracked", not any(t.startswith(".venv/") for t in tracked))
check("splits.csv tracked", "splits/splits.csv" in tracked)
check("src/ files tracked", all(f"src/{n}.py" in tracked for n in ["preprocess", "segment", "abcd", "make_splits"]))
check("no uncommitted changes", sh("git status --porcelain") == "")
check("local matches GitHub", sh("git rev-parse HEAD") == sh("git rev-parse @{u}"))

print("\n" + ("ALL AUTOMATIC CHECKS PASSED" if ok else "SOME CHECKS FAILED: fix the FAIL lines above"))
