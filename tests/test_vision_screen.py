import unittest
from zhengdao.vision_screen import eligible


class VisionScreenTest(unittest.TestCase):
    def test_semantic_only_and_regression(self):
        row = dict(samples=20, groups=2, semantic_only=True,
                   baseline=dict(schema_ok=20, all_controls_correct=None),
                   candidate=dict(schema_ok=20, all_controls_correct=None))
        self.assertTrue(eligible({'scene':row}, {'passed':True}, 20))
        self.assertFalse(eligible({'scene':row}, {'passed':False}, 20))
        self.assertFalse(eligible({'scene':dict(row,groups=1)}, {'passed':True}, 20))
        self.assertFalse(eligible({'scene':dict(row,candidate=dict(schema_ok=19))}, {'passed':True}, 20))
        control = dict(row,semantic_only=False,baseline=dict(all_controls_correct=20),candidate=dict(schema_ok=20,all_controls_correct=19))
        self.assertFalse(eligible({'plan':control}, {'passed':True}, 20))
        self.assertFalse(eligible({}, {'passed':True}, 20))
