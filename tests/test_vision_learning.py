import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from zhengdao.vision_learning import load_dataset, assistant_batch, fit


class VisionLearning(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = self.root / "labels.jsonl"
        self.rows = []
        for i, split in enumerate(("train", "holdout")):
            name = f"{i}.png"
            Image.new("RGB", (16, 16), (i*100, 3, 7)).save(self.root / name)
            self.rows.append(dict(split=split, group=str(i), task="plan", question="去除物体", reviewed=True,
                images=[dict(path=name, label=x) for x in ("原图", "编辑前局部", "红色授权区域")],
                answer=dict(operation="remove", scene="路面", protect="人物", shadow="无", prompt="road", negative="seam")))

    def load(self):
        self.manifest.write_text("\n".join(json.dumps(r) for r in self.rows), encoding="utf-8")
        return load_dataset(self.manifest)

    def test_valid_and_group_leak(self):
        self.assertEqual(len(self.load()["train"]), 1)
        self.rows[1]["group"] = self.rows[0]["group"]
        with self.assertRaisesRegex(ValueError, "泄漏"):
            self.load()

    def test_image_leak(self):
        self.rows[1]["images"][0]["path"] = "0.png"
        with self.assertRaisesRegex(ValueError, "泄漏"):
            self.load()

    def test_review_required(self):
        self.rows[0]["reviewed"] = False
        with self.assertRaises(ValueError):
            self.load()

    def test_assistant_only_and_gradient(self):
        import torch
        from torch import nn
        row = self.load()["train"][0]

        class Processor:
            def __init__(self):
                self.tokenizer = self

            def decode(self, ids, **kwargs):
                if ids != [4, 5]:
                    raise ValueError("unexpected assistant tokens")
                return json.dumps(row["answer"], ensure_ascii=False)

            def apply_chat_template(self, conversation, add_generation_prompt, **kwargs):
                ids = [1, 2, 3] if add_generation_prompt else [1, 2, 3, 4, 5]
                return dict(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids)),
                            pixel_values=torch.ones(3, 3), image_grid_thw=torch.ones(3, 3, dtype=torch.long))

        batch = assistant_batch(Processor(), row, 256)
        self.assertEqual(batch["labels"].tolist(), [[-100, -100, -100, 4, 5]])

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(6, 8)
                self.head = nn.Linear(8, 6)
                self.emb.requires_grad_(False)

            def forward(self, input_ids, labels, **kwargs):
                logits = self.head(self.emb(input_ids))
                loss = nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 6), labels[:, 1:].reshape(-1))
                return SimpleNamespace(loss=loss)

        model = Model()
        before = model.head.weight.detach().clone()
        frozen = model.emb.weight.detach().clone()
        self.assertEqual(len(fit(model, [lambda: batch], 3, "cpu")), 3)
        self.assertFalse(torch.equal(before, model.head.weight))
        self.assertTrue(torch.equal(frozen, model.emb.weight))


if __name__ == "__main__":
    unittest.main()
