import os
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

os.makedirs("splits", exist_ok=True)

df = pd.read_csv("data/HAM10000_metadata.csv")
df["sex"] = df["sex"].fillna("unknown")
df["age"] = df["age"].fillna(-1)

# Test split: 1 of 5 folds, grouped by lesion so no lesion leaks across splits
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
trv, te = next(sgkf.split(df, df["dx"], groups=df["lesion_id"]))
df["split"] = ""
df.iloc[te, df.columns.get_loc("split")] = "test"

# Validation split: carved from train+val, also grouped by lesion
tv = df.iloc[trv]
sgkf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
tr_pos, va_pos = next(sgkf2.split(tv, tv["dx"], groups=tv["lesion_id"]))
df.loc[tv.index[tr_pos], "split"] = "train"
df.loc[tv.index[va_pos], "split"] = "val"

out = df[["image_id", "lesion_id", "dx", "split"]].rename(columns={"dx": "label"})
out.to_csv("splits/splits.csv", index=False)

assert set(out["split"]) == {"train", "val", "test"}
assert (out.groupby("lesion_id")["split"].nunique() == 1).all(), "Lesion leakage!"
print(pd.crosstab(out["label"], out["split"], normalize="columns").round(3))
