import json
import tempfile
import unittest
from pathlib import Path
import torch
from safetensors.torch import save_file
from zhengdao.xl_stream import stream_weights


class StreamTest(unittest.TestCase):
    def test_stream_and_index(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root/'weights.safetensors'
            save_file({'a': torch.ones(2, dtype=torch.float16), 'b': torch.zeros(3)}, str(source))
            seen = []
            def writer(tensor, key, directory, index):
                seen.append((key, tensor.tolist()))
                index[key] = {'shape': list(tensor.shape)}
            stream_weights(source, root/'offload', {'a': (2,), 'b': (3,)}, writer)
            self.assertEqual(dict(seen), {'a': [1., 1.], 'b': [0., 0., 0.]})
            self.assertEqual(json.loads((root/'offload'/'index.json').read_text()), {'a': {'shape': [2]}, 'b': {'shape': [3]}})
            self.assertTrue(source.exists())

    def test_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root/'weights.safetensors'
            save_file({'a': torch.ones(2)}, str(source))
            for n, expected in enumerate(({'b': (2,)}, {'a': (3,)})):
                with self.assertRaises(ValueError):
                    stream_weights(source, root/str(n), expected, lambda *a, **k: self.fail('unexpected write'))
                self.assertFalse((root/str(n)/'index.json').exists())
