import unittest
from zhengdao.scene_semantics import SCENE_FIELDS, validate_scene, control_result


class SceneSemanticsTests(unittest.TestCase):
    def test_open_text(self):
        answer = {key: "可见证据不足，不能确定" for key in SCENE_FIELDS}
        answer['visible_content'] = '不规则的半透明纹理与远处交叠轮廓'
        self.assertIs(validate_scene(answer), answer)

    def test_invalid_fields(self):
        answer = {key: '未知' for key in SCENE_FIELDS}
        for bad in (dict(answer, lighting=' '), dict(answer, materials=1),
                    dict(answer, occlusion='x'*513), dict(answer, category='fixed')):
            with self.assertRaises(ValueError):
                validate_scene(bad)
        del answer['uncertainty']
        with self.assertRaises(ValueError):
            validate_scene(answer)

    def test_no_vacuous_control_pass(self):
        self.assertIsNone(control_result({}))
        self.assertTrue(control_result({'a': True}))
        self.assertFalse(control_result({'a': True, 'b': False}))
