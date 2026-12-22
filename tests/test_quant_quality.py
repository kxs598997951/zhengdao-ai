import unittest
import numpy as np
from zhengdao.quant_quality import compare


class QualityTest(unittest.TestCase):
    def setUp(self):
        self.original = np.zeros((8, 8, 3), dtype=np.uint8)
        self.mask = np.zeros((8, 8), dtype=bool)
        self.mask[2:6, 2:6] = True
        self.ref = self.original.copy()
        self.ref[self.mask] = 100

    def test_small_difference(self):
        candidate = self.ref.copy()
        candidate[self.mask] = 103
        report = compare(self.ref, candidate, self.original, self.mask)
        self.assertEqual(report['mae'], 3)
        self.assertTrue(report['screen_pass'])
        self.assertFalse(report['approved_for_activation'])

    def test_reject_drift_and_protected_change(self):
        candidate = self.ref.copy()
        candidate[self.mask] = 120
        self.assertFalse(compare(self.ref, candidate, self.original, self.mask)['screen_pass'])
        candidate = self.ref.copy()
        candidate[0, 0] = 1
        self.assertFalse(compare(self.ref, candidate, self.original, self.mask)['screen_pass'])

    def test_invalid_mask(self):
        with self.assertRaises(ValueError):
            compare(self.ref, self.ref, self.original, np.zeros_like(self.mask))
