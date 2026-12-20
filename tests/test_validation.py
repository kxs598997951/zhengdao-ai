import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from zhengdao.validation import compare, scores


class Validation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.adapter = self.root / 'adapter'
        self.adapter.mkdir()
        (self.adapter / 'pytorch_lora_weights.safetensors').write_bytes(b'test fixture')
        for key in ('a', 'b', 'c'):
            folder = self.root / 'holdout' / key
            folder.mkdir(parents=True)
            for name in ('source.png', 'target.png', 'mask.png', 'edit.json'):
                (folder / name).write_bytes((key + name).encode())

    def report(self, values):
        return {'total': 3, 'evaluated': 3, 'rows': [
            {'id': key, 'status': 'ok', 'protected_equal': True, 'masked_mae': value}
            for key, value in zip(('a', 'b', 'c'), values)]}

    def compare(self, a, b, minimum=3):
        with patch('zhengdao.evaluate_corpus.evaluate', side_effect=[a, b]):
            return compare(self.root, self.root/'base', self.root/'candidate', self.adapter, minimum)

    def test_improvement_is_not_approval(self):
        report = self.compare(self.report([10, 10, 10]), self.report([5, 6, 10]))
        self.assertTrue(report['reconstruction_screen_passed'])
        self.assertFalse(report['approved_for_activation'])
        self.assertTrue(report['semantic_review_required'])
        self.assertEqual(len(report['adapter_sha256']), 64)
        self.assertEqual(len(report['holdout']), 3)

    def test_regression_and_insufficient_samples(self):
        a, b = self.report([10, 10, 10]), self.report([1, 11, 11])
        self.assertFalse(self.compare(a, b)['reconstruction_screen_passed'])
        self.assertFalse(self.compare(a, self.report([1, 1, 1]), 4)['reconstruction_screen_passed'])

    def test_fail_closed(self):
        for change in ({'protected_equal': False}, {'id': 'b'}, {'masked_mae': float('nan')}):
            a = self.report([1, 2, 3])
            a['rows'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                scores(a, {'a', 'b', 'c'})
        a = self.report([1, 2, 3])
        a['rows'].pop()
        with self.assertRaises(ValueError):
            scores(a, {'a', 'b', 'c'})

    def test_real_png_comparison(self):
        import numpy as np
        from PIL import Image
        base, candidate = self.root/'base', self.root/'candidate'
        base.mkdir()
        candidate.mkdir()
        for key in ('a', 'b', 'c'):
            folder = self.root/'holdout'/key
            target = np.full((8, 8, 3), 100, dtype=np.uint8)
            mask = np.zeros((8, 8), dtype=np.uint8)
            mask[2:6, 2:6] = 255
            source = target.copy()
            source[mask > 0] = 0
            for name, data in (('source', source), ('target', target), ('mask', mask)):
                Image.fromarray(data).save(folder/(name+'.png'))
            Image.fromarray(source).save(base/(key+'.png'))
            improved = source.copy()
            improved[mask > 0] = 90
            Image.fromarray(improved).save(candidate/(key+'.png'))
        report = compare(self.root, base, candidate, self.adapter, 3)
        self.assertEqual((report['baseline_mae'], report['candidate_mae']), (100, 10))
        self.assertTrue(report['reconstruction_screen_passed'])
        improved[0, 0] = 0
        Image.fromarray(improved).save(candidate/'c.png')
        with self.assertRaisesRegex(ValueError, 'Protected pixels changed'):
            compare(self.root, base, candidate, self.adapter, 3)
        (candidate/'c.png').unlink()
        with self.assertRaisesRegex(ValueError, 'Incomplete evaluation'):
            compare(self.root, base, candidate, self.adapter, 3)
