"""Removal-only proposal context and conservative residual contour check."""
import cv2
import numpy as np


def proposal_area(area, attempt):
    # Allow the model to reconstruct through the edge rather than follow its outline.
    # Only the original mask is allowed into composition, review and export.
    radius = min(48, max(2, round(max(area.shape) * (0.006 if not attempt else 0.012))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    expanded = cv2.dilate(area.astype(np.uint8), kernel).astype(bool)
    return area.copy() if expanded.all() else expanded


def retained_contours(before, after, area):
    """Flag coherent edges surviving a recoloring. This is a veto, not proof of removal."""
    h, w = area.shape
    if max(h,w) > 1536:
        scale = 1536/max(h,w)
        size = (max(1,round(w*scale)), max(1,round(h*scale)))
        before = cv2.resize(before,size,interpolation=cv2.INTER_AREA)
        after = cv2.resize(after,size,interpolation=cv2.INTER_AREA)
        area = cv2.resize(area.astype(np.float32),size,interpolation=cv2.INTER_AREA)>0
    changed = (cv2.absdiff(before,after).max(axis=2) >= 12) & area
    kernel = np.ones((3,3),np.uint8)
    nearby = cv2.dilate(changed.astype(np.uint8),kernel)>0
    old = (cv2.Canny(before,60,125,L2gradient=True)>0) & nearby
    count = int(old.sum())
    if count < 32:
        return False
    new = cv2.Canny(after,32,75,L2gradient=True)
    aligned = old & (cv2.dilate(new,kernel)>0)
    if aligned.sum() < 0.45*count:
        return False
    # Ignore scattered coincidences on high-frequency textures.
    connected = cv2.morphologyEx(aligned.astype(np.uint8),cv2.MORPH_CLOSE,kernel)
    _, _, stats, _ = cv2.connectedComponentsWithStats(connected, connectivity=8)
    return any(max(row[2],row[3]) >= 24 for row in stats[1:])
