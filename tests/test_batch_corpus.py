import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from zhengdao.batch_corpus import prepare


class BatchCorpus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root/'photos'
        for i in range(5):
            self.photo(f'session{i}/a.png', i)

    def photo(self, rel, seed):
        path = self.source/rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.random.default_rng(seed).integers(0,256,(160,180,3),dtype=np.uint8)).save(path)
        return path

    def snapshot(self, name, previous=None):
        out = self.root/name
        report = prepare(self.source,out,512,3,42,previous)
        manifest = json.loads((out/'manifest.json').read_text())
        return out, report, manifest

    def test_split_and_pixel_protection(self):
        out, report, m = self.snapshot('v1')
        self.assertEqual((report['train'],report['holdout']),(12,3))
        self.assertEqual(len(set(p['group'] for p in m['photos'] if p['split']=='holdout')),1)
        for folder in out.glob('*/*'):
            if not folder.is_dir(): continue
            target = np.array(Image.open(folder/'target.png'))
            source = np.array(Image.open(folder/'source.png'))
            mask = np.array(Image.open(folder/'mask.png')) > 0
            self.assertTrue(mask.any() and not mask.all())
            self.assertTrue(np.array_equal(source[~mask],target[~mask]))
            self.assertTrue(np.all(source[mask]==0))

    def test_increment_preserves_holdout_and_filters_duplicates(self):
        a, _, m = self.snapshot('v1')
        held = next(p for p in m['photos'] if p['split']=='holdout')
        self.photo('new-session/new.png',77)
        self.photo(held['group']+'/new.png',78)
        (self.source/'new-session'/'copy.png').write_bytes((self.source/held['path']).read_bytes())
        b, report, m2 = self.snapshot('v2',a)
        self.assertEqual((report['train'],report['holdout']),(15,3))
        self.assertEqual({p['digest'] for p in m['photos'] if p['split']=='holdout'},
                         {p['digest'] for p in m2['photos'] if p['split']=='holdout'})
        for f in (a/'holdout').rglob('*'):
            if f.is_file(): self.assertEqual(f.read_bytes(),(b/f.relative_to(a)).read_bytes())
        self.assertEqual({p['reason'] for p in report['skipped']}, {'exact_duplicate','new_or_moved_holdout_photo'})
        (self.source/held['path']).unlink()
        with self.assertRaisesRegex(ValueError,'冻结留出集'):
            self.snapshot('v3',b)
        self.assertFalse((self.root/'v3').exists())

    def test_near_duplicate_and_atomic_failure(self):
        a, _, m = self.snapshot('v1')
        held = next(p for p in m['photos'] if p['split']=='holdout')
        im = Image.open(self.source/held['path']).convert('RGB')
        im.putpixel((0,0),(0,0,0))
        path = self.source/'new-session'/'near.png'
        path.parent.mkdir(); im.save(path)
        _, report, _ = self.snapshot('v2',a)
        self.assertIn('near_duplicate_of_holdout',[p['reason'] for p in report['skipped']])
        with patch('zhengdao.batch_corpus.write_samples',side_effect=OSError('disk full')):
            with self.assertRaises(OSError): self.snapshot('failed')
        self.assertFalse((self.root/'failed').exists())
        with self.assertRaises(ValueError): self.snapshot('v1')


if __name__ == '__main__':
    unittest.main()
