import cv2
import numpy as np

def extract_abcd(img_bgr, mask):
    if mask is None:
        return None
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)

    # A: Asymmetry (flip horizontally and vertically, keep the smaller mismatch)
    x, y, w, h = cv2.boundingRect(cnt)
    m = mask[y:y+h, x:x+w] > 0
    area_px = float(m.sum())
    asym_h = np.logical_xor(m, np.fliplr(m)).sum() / area_px
    asym_v = np.logical_xor(m, np.flipud(m)).sum() / area_px
    asymmetry = float(min(asym_h, asym_v))

    # B: Border (compactness and solidity)
    perim = cv2.arcLength(cnt, True)
    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    compactness = perim**2 / (4 * np.pi * area_px)
    solidity = area_px / hull_area if hull_area > 0 else 0.0

    # C: Colour (spread of LAB colour values inside the lesion)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    color_std = float(lab[mask > 0].std(axis=0).mean())

    # D: Diameter (smallest circle around the lesion, in pixels)
    (_, _), r = cv2.minEnclosingCircle(cnt)

    return {
        "asymmetry": asymmetry,
        "compactness": float(compactness),
        "solidity": float(solidity),
        "color_std": color_std,
        "area_px": area_px,
        "diameter_px": float(2 * r),
    }
