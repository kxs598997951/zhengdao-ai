"""Real image, routing and persistence logic with deterministic model doubles."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from zhengdao.core import Frame, load_image
from zhengdao.hardware import Resources, recover_oom, schedule
from zhengdao.personal import Personal
from zhengdao.quality import Editor, protected_equal
from zhengdao.xl import model_inputs


class VisionDouble:
    def __init__(self, operation="remove", scores=(40, 95)):
        self.operation = operation
        self.scores = iter(scores)
        self.payloads = []

    def chat(self, payload, context):
        self.payloads.append(payload)
        fields = payload["response_format"]["json_schema"]["schema"]["properties"]
        if "visible_content" in fields:
            return json.dumps({key: "可见证据" for key in fields})
        if "operation" in fields:
            return json.dumps(dict(operation=self.operation, scene="石路上有纸屑", protect="人物", shadow="右侧",
                                   prompt="sunlit pavement", negative="paper"))
        score = next(self.scores)
        return json.dumps(dict(intent=True, shadow_ok=score >= 80, seam_ok=True, score=score,
                               reason="检查阴影", revised_prompt="clean stone", negative="paper, shadow"))


class GeneratorDouble:
    def __init__(self):
        self.policies = ["model"]
        self.calls = []

    def generate(self, rgb, mask, prompt, negative, seed):
        self.calls.append((prompt, negative, seed))
        rgb[:] = 35*len(self.calls)
        mask[:] = True  # The engine does not own the authorized mask.
        return rgb


class Quality(unittest.TestCase):
    def setUp(self):
        self.frame = Frame(np.full((308, 517, 3), 120, np.uint8))
        self.mask = np.zeros((308, 517), bool)
        self.mask[93:201, 141:157] = True
        self.gen = GeneratorDouble()
        self.worker = VisionDouble()
        self.editor = Editor(self.worker, self.gen)

    def test_retry_and_pixels(self):
        item = self.editor.run(self.frame, "去掉纸屑及其阴影", self.mask, match=False)
        self.assertTrue(item.report["passed"])
        self.assertEqual(item.report["selected"], 1)
        self.assertEqual(self.gen.calls[1][0], "clean stone")
        self.assertIn("shadow", self.gen.calls[1][1])
        self.assertTrue((item.result.rgb[self.mask] == 70).all())
        self.assertTrue((item.result.rgb[~self.mask] == 120).all())
        self.assertEqual([sum(c["type"] == "image_url" for c in p["messages"][1]["content"])
                          for p in self.worker.payloads], [1, 3, 5, 5])
        self.assertIn("scene_evidence", item.report)
        self.assertIn("不扩大授权区域", self.worker.payloads[1]["messages"][1]["content"][0]["text"])
        item.result.rgb[0, 0] = 0
        self.assertFalse(protected_equal(self.frame.rgb, item.result.rgb, item.mask))

    def test_both_fail_keep_better_labeled(self):
        self.worker.scores = iter([69, 39])
        item = self.editor.run(self.frame, "移除纸屑", self.mask, match=False)
        self.assertFalse(item.report["passed"])
        self.assertEqual(item.report["selected"], 0)
        self.assertEqual(len(item.report["attempts"]), 2)
        self.assertTrue((item.result.rgb[self.mask] == 35).all())

    def test_expand_and_no_changes(self):
        self.worker.operation = "outpaint"
        self.worker.scores = iter([91])
        item = self.editor.run(self.frame, "向右扩图", padding=[0, 0, 45, 0])
        np.testing.assert_array_equal(item.result.rgb[:, :517], self.frame.rgb)
        self.assertEqual(item.result.rgb.shape, (308, 562, 3))
        self.assertEqual(len(item.report["attempts"]), 1)
        self.gen.generate = lambda rgb, *args: rgb
        self.worker.scores = iter([99, 99])
        item = self.editor.run(self.frame, "扩图", padding=[10, 0, 0, 0])
        self.assertFalse(item.report["passed"])

    def test_invalid_review_and_incompatible_plan(self):
        self.worker.operation = "outpaint"
        with self.assertRaises(ValueError):
            self.editor.run(self.frame, "扩图", self.mask)
        self.assertFalse(self.gen.calls)
        self.worker.operation = "fill"
        self.worker.scores = iter([101])
        with self.assertRaises(ValueError):
            self.editor.run(self.frame, "填充", self.mask)

    def test_reference_and_opt_in_sample(self):
        with tempfile.TemporaryDirectory() as temp:
            db = Personal(temp)
            db.add(self.frame)
            self.assertEqual(db.add(self.frame), 1)
            db.add(Frame(np.zeros_like(self.frame.rgb)))
            ref = Personal(temp).nearest(self.frame)
            self.assertGreater(ref.mean(), 110)
            item = self.editor.run(self.frame, "移除纸屑", self.mask, reference=ref)
            ticket = db.remember(item)
            self.addCleanup(db.forget)
            self.assertFalse((Path(temp)/"accepted").exists())
            with self.assertRaises(ValueError):
                db.accept("stale")
            db.accept(ticket)
            with self.assertRaises(ValueError):
                db.accept(ticket)
            pair, = (Path(temp)/"accepted").iterdir()
            np.testing.assert_array_equal(load_image((pair/"target.png").read_bytes()).rgb, item.result.rgb)
            self.assertTrue(json.loads((pair/"edit.json").read_text(encoding="utf-8"))["reference"])
            self.assertEqual(len(list(pair.iterdir())), 4)

    def test_sizing_and_thin_mask(self):
        rgb = np.zeros((600, 3401, 3), np.uint8)
        matte = np.zeros(rgb.shape[:2], bool)
        matte[0, -1] = True
        image, mask, box = model_inputs(rgb, matte)
        self.assertEqual(image.size, mask.size)
        self.assertEqual(mask.crop(box).getextrema(), (0, 255))
        self.assertEqual(image.width % 64, 0)

    def test_hardware_and_recovery(self):
        gpu = Resources("cuda", "fixture", 16, 10, 12, 10)
        events = []

        def run(policy):
            events.append(policy)
            if policy == "model":
                raise RuntimeError("CUDA out of memory")
            return 9

        self.assertEqual(recover_oom(run, lambda: events.append("clear"), lambda: gpu), 9)
        self.assertEqual(events, ["model", "clear", "sequential", "clear"])
        self.assertEqual(schedule(Resources("cuda", "test", 16, 10, 12, 5)), "sequential")
        self.assertEqual(schedule(Resources("mps", "test", 16, 12)), "mps")
        with self.assertRaises(ValueError):
            schedule(Resources("cuda", "test", 16, 3, 12, 10))
        with self.assertRaises(ValueError):
            schedule(Resources("cpu", "test", 32, 23))


class LocalQualityReuse(unittest.TestCase):
    def test_edit_rechecks_resources(self):
        from unittest.mock import patch
        from zhengdao.service import Studio
        from zhengdao.xl import XL_FILES, edit_policy
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/".deployment.json").write_text(json.dumps(dict(vision="qwen",sdxl=False,local_sdxl=True)))
            for name in XL_FILES:
                p = root/"sdxl"/name
                p.parent.mkdir(exist_ok=True,parents=True)
                p.touch()
            studio = Studio(root,root/"data",vision_worker=object())
            low = Resources("cuda","test",15.78,7.22,6,5.01)
            high = Resources("cuda","test",15.78,8,6,5)
            small = Resources("cuda","test",15.78,4,6,5)
            self.assertEqual(edit_policy(low),"disk")
            self.assertEqual(edit_policy(high),"sequential")
            with patch("zhengdao.service.probe_isolated",side_effect=[small,low,high]):
                with self.assertRaisesRegex(ValueError,"内存"):
                    studio.require_editor()
                self.assertIs(studio.require_editor(),studio.editor)
                self.assertIs(studio.require_editor(),studio.editor)
            p.unlink()
            with self.assertRaisesRegex(ValueError,"缺少模型文件"):
                Studio(root,root/"data",vision_worker=object()).require_editor()

    def test_disk_limits(self):
        from zhengdao.xl import edit_policy
        for ram,vram,adapter in [(5.99,5,None),(7,2,None),(7,5,"adapter")]:
            with self.assertRaises(ValueError):
                edit_policy(Resources("cuda","test",16,ram,6,vram),adapter)
