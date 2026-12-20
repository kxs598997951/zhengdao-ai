import tempfile
import unittest
from pathlib import Path

from zhengdao.training_schedule import epoch_indices, training_budget, LatentCache


class TrainingSchedule(unittest.TestCase):
    def test_full_coverage_large_corpus(self):
        count, steps = training_budget(3500,epochs=2)
        self.assertEqual((count,steps),(3500,7000))
        order = list(epoch_indices(count,steps,17))
        for i in range(2):
            self.assertEqual(set(order[i*count:(i+1)*count]),set(range(count)))
        self.assertEqual(order,list(epoch_indices(count,steps,17)))
        self.assertNotEqual(order,list(epoch_indices(count,steps,18)))

    def test_step_compatibility_and_validation(self):
        self.assertEqual(training_budget(3500),(60,60))
        self.assertEqual(training_budget(3,steps=8),(3,8))
        self.assertEqual(len(list(epoch_indices(3,8))),8)
        for kw in (dict(steps=501),dict(epochs=0),dict(epochs=101),dict(steps=10,epochs=1)):
            with self.assertRaises(ValueError): training_budget(3,**kw)
        with self.assertRaises(ValueError): training_budget(0,epochs=2)

    def test_safetensors_roundtrip(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            cache = LatentCache(Path(tmp)/'cache')
            for i in range(3):
                sample = tuple(torch.arange(12,dtype=torch.float32).reshape(3,4).T+i+j for j in range(6))
                cache.append(sample)
                for a,b in zip(cache[i],sample): torch.testing.assert_close(a,b)
            self.assertEqual(len(cache),3)
            self.assertEqual(len(list(cache.root.glob('*.safetensors'))),3)
            with self.assertRaises(IndexError): cache[3]
            with self.assertRaises(ValueError): cache.append((torch.zeros(1),))
