import json
import unittest
from zhengdao.vision_comparison import semantic_agreement


class VisionComparisonTest(unittest.TestCase):
    def test_paired_provenance_and_regression(self):
        rows=[dict(task='photo_field_primary',group=str(i),answer={'primary':'风光'}) for i in range(4)]
        rows[2]['automatic_review']={}; rows[3]['automatic_review']={}
        correct=json.dumps({'primary':'风光'}); wrong=json.dumps({'primary':'人像'})
        report=semantic_agreement(rows,[wrong,correct,wrong,correct],[correct,wrong,correct,'bad'])
        self.assertFalse(report['approved_for_activation'])
        self.assertTrue(report['semantic_review_required'])
        self.assertEqual(len(report['groups']),2)
        for g in report['groups']:
            self.assertEqual((g['samples'],g['gained'],g['lost']),(2,1,1))
        with self.assertRaises(ValueError): semantic_agreement(rows,[],[])
