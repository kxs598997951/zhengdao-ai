import unittest
from zhengdao.regression import regressions


def row(group, old, new, a=None, b=None):
    return dict(task='review', group=group,
                baseline=dict(schema_ok=True, control_exact={'intent': old}, score_error=a),
                candidate=dict(schema_ok=True, control_exact={'intent': new}, score_error=b))


class RegressionTests(unittest.TestCase):
    def test_gain_cannot_hide_loss(self):
        result = regressions([row('a', True, False), row('b', False, True)])
        self.assertFalse(result['passed'])
        self.assertEqual(result['groups'][0]['lost'], 1)

    def test_no_regression(self):
        self.assertTrue(regressions([row('a', True, True, 5, 4)])['passed'])
        self.assertFalse(regressions([])['passed'])

    def test_score_regression(self):
        self.assertFalse(regressions([row('a', True, True, 5, 6)])['passed'])
