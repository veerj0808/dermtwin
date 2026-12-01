import cv2
import pandas as pd
from pathlib import Path
from src.segment import segment_lesion
from src.abcd import extract_abcd

def main():
    split = pd.read_csv("splits/splits.csv")
    paths = {p.stem: p for p in Path("data").rglob("*.jpg")}
    rows = []
    for i, row in enumerate(split.itertuples(index=False)):
        img = cv2.imread(str(paths[row.image_id]))
        feats = extract_abcd(img, segment_lesion(img))
        rec = {"image_id": row.image_id, "segment_ok": feats is not None}
        if feats is not None:
            rec.update(feats)
        rows.append(rec)
        if i % 1000 == 0:
            print(i, "images done")
    out = split.merge(pd.DataFrame(rows), on="image_id", how="left")
    out.to_csv("features/abcd_all.csv", index=False)
    print("Saved features/abcd_all.csv, shape:", out.shape)
    print("Segmentation success rate:", round(out["segment_ok"].mean(), 3))

if __name__ == "__main__":
    main()
