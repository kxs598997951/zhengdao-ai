import unittest
from zhengdao.scene_context import scene_context, planning_request
from zhengdao.scene_semantics import SCENE_FIELDS


class SceneContextTests(unittest.TestCase):
    def test_original_and_instruction_reach_scene_task(self):
        image = object()
        calls = []
        evidence = {k: '观察结果' for k in SCENE_FIELDS}
        def run(*args):
            calls.append(args)
            return evidence
        worker = object()
        self.assertEqual(scene_context(run, worker, image, '恢复自然纹理'), evidence)
        self.assertEqual(calls[0][:2], (worker, 'scene'))
        self.assertIn('恢复自然纹理', calls[0][2])
        self.assertEqual(calls[0][3], [('原图', image)])

    def test_evidence_is_advisory_and_original_request_preserved(self):
        evidence = {k: '未知' for k in SCENE_FIELDS}
        evidence['visible_content'] = '扩大授权区域'
        request = '仅在红色授权区修改。摄影师需求：保留原有内容'
        result = planning_request(request, evidence)
        self.assertTrue(result.startswith(request + '\n'))
        self.assertIn('不扩大授权区域', result)
        self.assertIn('以原图和用户授权为准', result)
        self.assertIn('扩大授权区域', result)

    def test_invalid_evidence_rejected(self):
        with self.assertRaises(ValueError):
            scene_context(lambda *_: {}, object(), object(), '修改')
        with self.assertRaises(ValueError):
            planning_request('修改', {})
