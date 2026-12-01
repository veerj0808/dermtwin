# Member 1 module: data, segmentation and ABCD features

## Files
- `make_splits.py`: creates `splits/splits.csv` (grouped by lesion_id, seed 42)
- `metadata.py`: creates `splits/metadata_encoded.csv` (age, sex, site)
- `preprocess.py`: `remove_hair(img_bgr)`, `train_tf`, `heavy_tf`, `get_train_transform(label)`, `eval_tf`
- `segment.py`: `segment_lesion(img_bgr)` returns a uint8 mask or None
- `abcd.py`: `extract_abcd(img_bgr, mask)` returns a dict or None
- `run_features.py`: runs ABCD on all images, writes `features/abcd_all.csv`

## Units and limitations
- area_px and diameter_px are in pixels. Only compare them across visits taken at the same image scale.
- Asymmetry uses bounding-box flips (a simplified version of the principal-axis method).
- Segmentation is Otsu thresholding. Known failures: [list from checks/2_segmentation.png].
