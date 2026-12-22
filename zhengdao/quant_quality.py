"""Conservative paired-output screening, not a perceptual quality certification."""
import numpy as np


def compare(reference, candidate, original, mask):
    if any(a.dtype != np.uint8 or a.shape != original.shape for a in (reference, candidate, original)):
        raise ValueError('Expected matching uint8 images')
    if original.ndim != 3 or original.shape[2] != 3 or mask.dtype != np.bool_ or mask.shape != original.shape[:2] or not mask.any():
        raise ValueError('Invalid comparison mask')
    protected = bool(np.array_equal(candidate[~mask], original[~mask]))
    reference_protected = bool(np.array_equal(reference[~mask], original[~mask]))
    delta = np.abs(candidate[mask].astype(np.int16) - reference[mask].astype(np.int16))
    mae = float(delta.mean())
    p95 = float(np.percentile(delta, 95))
    return {'mae': mae, 'p95': p95, 'protected': protected,
            'reference_protected': reference_protected,
            'screen_pass': protected and reference_protected and mae <= 5 and p95 <= 15,
            'approved_for_activation': False}
