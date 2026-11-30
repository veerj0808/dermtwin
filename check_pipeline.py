import cv2
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from src.preprocess import remove_hair
from src.segment import segment_lesion
from src.abcd import extract_abcd

splits = pd.read_csv("splits/splits.csv")
paths = {p.stem: p for p in Path("data").rglob("*.jpg")}
print("Images found:", len(paths))
Path("checks").mkdir(exist_ok=True)

# 1. Hair removal: 5 images, original vs cleaned
sample = splits.sample(5, random_state=0)
fig, axes = plt.subplots(5, 2, figsize=(6, 14))
for i, (_, row) in enumerate(sample.iterrows()):
    img = cv2.imread(str(paths[row.image_id]))
    clean = remove_hair(img)
    axes[i, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[i, 0].set_title("original"); axes[i, 0].axis("off")
    axes[i, 1].imshow(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB))
    axes[i, 1].set_title("hair removed"); axes[i, 1].axis("off")
plt.tight_layout()
plt.savefig("checks/1_hair_removal.png", dpi=80)
plt.close()

# 2. Segmentation: 20 images with green outlines
sample = splits.sample(20, random_state=1)
fig, axes = plt.subplots(4, 5, figsize=(15, 12))
for ax, (_, row) in zip(axes.ravel(), sample.iterrows()):
    img = cv2.imread(str(paths[row.image_id]))
    mask = segment_lesion(img)
    overlay = img.copy()
    if mask is not None:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, (0, 255, 0), 3)
    ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{row.image_id} ({row.label})", fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig("checks/2_segmentation.png", dpi=80)
plt.close()

# 3. ABCD features: table for 20 images
rows = []
for _, row in splits.sample(20, random_state=1).iterrows():
    img = cv2.imread(str(paths[row.image_id]))
    feats = extract_abcd(img, segment_lesion(img))
    if feats is not None:
        rows.append({"image_id": row.image_id, "label": row.label, **feats})
df_abcd = pd.DataFrame(rows)
df_abcd.to_csv("checks/abcd_sample.csv", index=False)
print(df_abcd.round(3).to_string())
print("Saved checks/1_hair_removal.png, checks/2_segmentation.png, checks/abcd_sample.csv")
