import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
import torch
from zhengdao.vision_inputs import assistant_batch


class Processor:
    def __init__(self, fault=None):
        self.fault = fault
        self.tokenizer = self

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids if i != 1)

    def apply_chat_template(self, conversation, **kwargs):
        images = [i['image'] for m in conversation if isinstance(m['content'], list)
                  for i in m['content'] if i['type'] == 'image']
        full = conversation[-1]['role'] == 'assistant'
        prefix = [2, 3, 4]
        answer = conversation[-1]['content'] if full else ''
        if full and self.fault == 'answer': answer = json.dumps({'primary':'错误'})
        if full and self.fault == 'prefix': prefix[0] = 9
        ids = torch.tensor([prefix + ([ord(c) for c in answer]+[1] if full else [])])
        grid = torch.tensor([[1,2,2] for _ in images])
        pixels = torch.tensor([[float(im.getpixel((0,0))[0])]*3 for im in images for _ in range(4)])
        if full and self.fault == 'pixels': pixels += 1
        if self.fault == 'grid': grid = grid[:-1]
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids), image_grid_thw=grid, pixel_values=pixels)


class VisionInputsTest(unittest.TestCase):
    def test_multimodal_and_assistant_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/f'{i}.png' for i in range(2)]
            for i,p in enumerate(paths): Image.new('RGB',(1000,800),(i+1,0,0)).save(p)
            row = dict(task='verify_region', question='核查', images=[dict(path=p,label=str(i)) for i,p in enumerate(paths)], answer=dict(correct=True,complete=True,protected=True,reason='边界完整'))
            batch = assistant_batch(Processor(),row,4096)
            self.assertTrue(torch.all(batch['labels'][0,:3] == -100))
            self.assertTrue(torch.equal(batch['labels'][0,3:],batch['input_ids'][0,3:]))
            self.assertEqual(batch['labels'][0,-1].item(),1)
            self.assertEqual(batch['pixel_values'][:,0].tolist(),[1]*4+[2]*4)
            for fault in ('answer','prefix','pixels','grid'):
                with self.subTest(fault=fault), self.assertRaises(ValueError): assistant_batch(Processor(fault),row,4096)
            with self.assertRaisesRegex(ValueError,'预算'): assistant_batch(Processor(),row,4)
