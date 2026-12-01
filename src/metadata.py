import pandas as pd

def build_metadata(meta_csv="data/HAM10000_metadata.csv",
                   split_csv="splits/splits.csv",
                   out_csv="splits/metadata_encoded.csv"):
    meta = pd.read_csv(meta_csv)
    split = pd.read_csv(split_csv)
    df = split.merge(meta[["image_id", "age", "sex", "localization"]],
                     on="image_id", how="left")
    assert len(df) == len(split), "merge changed the row count"

    # Age: flag missing values, fill with the TRAIN median,
    # normalise with TRAIN mean and std (never use val or test for stats)
    train = df["split"] == "train"
    age_median = df.loc[train, "age"].median()
    age_mean = df.loc[train, "age"].mean()
    age_std = df.loc[train, "age"].std()
    df["age_missing"] = df["age"].isna().astype(int)
    df["age_norm"] = (df["age"].fillna(age_median) - age_mean) / age_std

    # Sex: one-hot (missing becomes unknown)
    df["sex"] = df["sex"].fillna("unknown").str.lower()
    for s in ["male", "female", "unknown"]:
        df[f"sex_{s}"] = (df["sex"] == s).astype(int)

    # Anatomical site: one-hot
    df["localization"] = df["localization"].fillna("unknown")
    for site in sorted(df["localization"].unique()):
        df["site_" + site.replace(" ", "_")] = (df["localization"] == site).astype(int)

    site_cols = [c for c in df.columns if c.startswith("site_")]
    sex_cols = [c for c in df.columns if c.startswith("sex_")]
    keep = ["image_id", "lesion_id", "label", "split",
            "age_norm", "age_missing"] + sex_cols + site_cols
    out = df[keep]
    out.to_csv(out_csv, index=False)
    print("Saved", out_csv, "shape:", out.shape)
    return out

if __name__ == "__main__":
    build_metadata()
