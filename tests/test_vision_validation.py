import json
import tempfile
import unittest
from pathlib import Path

from zhengdao.vision_validation import base_snapshot, adapter_snapshot, verify_candidate, score_reply, paired_metrics


def rows():
    plan = dict(operation="remove", scene="路面", protect="人", shadow="无", prompt="road", negative="seam")
    review = dict(intent=True, shadow_ok=True, seam_ok=True, score=90, reason="自然", revised_prompt="road", negative="seam")
    return [dict(task=task, group=str(i), answer=answer) for i in range(2)
            for task, answer in (("plan", plan), ("review", review))]


class VisionValidation(unittest.TestCase):
    def test_paired_control_screen_never_approves(self):
        data = rows()
        good = [json.dumps(r["answer"]) for r in data]
        bad = list(good)
        bad[0] = json.dumps(dict(data[0]["answer"], operation="fill"))
        result = paired_metrics(data, bad, good, minimum=2)
        self.assertTrue(result["control_screen_passed"])
        self.assertFalse(result["approved_for_activation"])
        self.assertTrue(result["semantic_review_required"])
        self.assertFalse(paired_metrics(data, good, bad, 2)["control_screen_passed"])
        self.assertFalse(paired_metrics(data, bad, good, 20)["control_screen_passed"])

    def test_schema_is_strict(self):
        row = rows()[1]
        invalid = dict(row["answer"], intent=1)
        self.assertFalse(score_reply(row, json.dumps(invalid))["schema_ok"])
        self.assertFalse(score_reply(row, "not json")["all_controls_correct"])
        self.assertFalse(score_reply(row, json.dumps(dict(row["answer"], score=101)))["schema_ok"])

    def test_fingerprint_detects_base_and_adapter_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, adapter = Path(tmp)/"base", Path(tmp)/"adapter"
            base.mkdir(); adapter.mkdir()
            (base/"config.json").write_text("{}")
            (base/"model.safetensors").write_bytes(b"base")
            (adapter/"adapter_config.json").write_text("{}")
            weights = adapter/"adapter_model.safetensors"
            weights.write_bytes(b"candidate")
            snapshot = base_snapshot(base)
            meta = dict(kind="qwen3-vl-lora", base_snapshot=snapshot,
                        adapter_snapshot=adapter_snapshot(adapter), data_snapshot={"manifest_sha256":"test"})
            (adapter/"training.json").write_text(json.dumps(meta))
            verify_candidate(adapter, snapshot, meta["data_snapshot"])
            with self.assertRaises(ValueError):
                verify_candidate(adapter, snapshot, {})
            (base/"model.safetensors").write_bytes(b"modified")
            with self.assertRaises(ValueError):
                verify_candidate(adapter, base_snapshot(base))
            weights.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                verify_candidate(adapter, snapshot)


if __name__ == "__main__":
    unittest.main()
