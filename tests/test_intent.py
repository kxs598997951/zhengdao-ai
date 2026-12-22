import unittest
from zhengdao.intent import interpret, resolve_intent, validate_instruction


class IntentTests(unittest.TestCase):
    def test_text_only_never_routes(self):
        for text in ('去掉杂物，保留原背景', '扩图', '不要生成新内容', '让这里恢复原来的样子', 'continue the existing texture'):
            result = interpret(text)
            self.assertIsNone(result['mode'])
            self.assertEqual(result['prompt'], text)
            self.assertTrue(result['requires_review'])

    def test_model_decides_from_image_and_complete_instruction(self):
        text = '保留原有内容，不要扩图，让这里恢复原来的样子'
        image_a, image_b = object(), object()
        calls = []
        def planner(frame, instruction):
            calls.append((frame, instruction))
            return dict(model_mode='fill' if frame is image_a else 'lama',
                        description='scene-dependent', generation_prompt='matching texture')
        self.assertEqual(resolve_intent(text, image_a, planner)['mode'], 'fill')
        self.assertEqual(resolve_intent(text, image_b, planner)['mode'], 'lama')
        self.assertEqual(calls, [(image_a, text), (image_b, text)])

    def test_unknown_never_falls_back_to_keywords(self):
        for mode in (None, 'run_code', ['fill']):
            result = resolve_intent('生成并扩图', object(), lambda *_: dict(model_mode=mode, generation_prompt='x'))
            self.assertIsNone(result['mode'])
            self.assertEqual(result['generation_prompt'], '')
            self.assertEqual(result['source'], 'unresolved')

    def test_model_cannot_override_instruction_or_authorization(self):
        result = resolve_intent('保持原图', object(), lambda *_: dict(model_mode='fill', prompt='changed', requires_review=False, mask='bad'))
        self.assertEqual(result['prompt'], '保持原图')
        self.assertTrue(result['requires_review'])
        self.assertNotIn('mask', result)

    def test_invalid_input_and_missing_model(self):
        for value in (None, '', ' '*5, 'x'*1001):
            with self.assertRaises(ValueError):
                validate_instruction(value)
        with self.assertRaises(ValueError):
            resolve_intent('有效指令', None, lambda *_: {})
        with self.assertRaises(ValueError):
            resolve_intent('有效指令', object(), lambda *_: None)
