import tempfile
import unittest
from pathlib import Path
import torch
from zhengdao.checkpoint import Checkpoint, checkpoint_path
from zhengdao.resume_policy import saved_quantization, require_compatible, select_quantized


class ResumePolicyTest(unittest.TestCase):
    def test_real_checkpoint_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'vision'
            self.assertEqual(saved_quantization(output),(False,None))
            model=torch.nn.Linear(2,1)
            opt=torch.optim.AdamW(model.parameters())
            model(torch.ones(1,2)).sum().backward(); opt.step()
            cp=Checkpoint(checkpoint_path(output),{'test':1},2)
            for mode in (None,'nf4'):
                cp.save(model,opt,[1.0],{'quantization':mode})
                before=cp.path.read_bytes()
                self.assertEqual(saved_quantization(output),(True,mode))
                require_compatible(output,mode)
                with self.assertRaises(ValueError): require_compatible(output,'nf4' if mode is None else None)
                self.assertEqual(cp.path.read_bytes(),before)
                if mode is None:
                    with self.assertRaises(ValueError): select_quantized(output,lambda:self.fail('must not load NF4'))
                else:
                    self.assertEqual(select_quantized(output,lambda:'ok'),'ok')
