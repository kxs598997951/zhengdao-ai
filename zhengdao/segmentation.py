"""Class-independent pixel segmentation from semantic region proposals."""
import cv2
import numpy as np


def refine(rgb, proposal, predictor):
    if callable(getattr(predictor, 'refine_mask', None)):
        return predictor.refine_mask(rgb, proposal)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('需要 RGB 原图')
    if proposal.dtype != np.bool_ or proposal.shape != rgb.shape[:2] or not proposal.any():
        raise ValueError('无效语义选区')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(proposal.astype(np.uint8), connectivity=8)
    result = np.zeros_like(proposal)
    predictor.set_image(rgb)
    try:
        for i in range(1, count):
            x, y, w, h, _ = stats[i]
            region = labels == i
            dist = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5)
            py, px = np.unravel_index(dist.argmax(), dist.shape)
            masks, scores, _ = predictor.predict(point_coords=np.array([[px, py]], np.float32),
                point_labels=np.array([1], np.int32), box=np.array([x, y, x+w-1, y+h-1], np.float32),
                multimask_output=True)
            masks, scores = np.asarray(masks), np.asarray(scores)
            if masks.ndim != 3 or masks.shape[1:] != proposal.shape or scores.shape != (len(masks),) or not np.isfinite(scores).all():
                raise ValueError('分割模型输出无效')
            valid = [(float(score), j) for j, score in enumerate(scores)
                     if masks[j].dtype == np.bool_ and masks[j, py, px] and not masks[j].all()]
            if not valid:
                raise ValueError('分割未找到可靠区域')
            result |= masks[max(valid)[1]]
    finally:
        predictor.reset_predictor()
    if result.sum() < 4 or result.all():
        raise ValueError('分割区域无效')
    return result
