import unittest
from zhengdao.report_view import summary


class ReportViewTest(unittest.TestCase):
    def test_unknown_and_failure(self):
        self.assertEqual(dict(summary({}))['综合评估筛选'],'未提供')
        report = dict(screen_passed=False, comparable_policy=True, semantic={'semantic_screen_passed':False}, external_snapshot={'rows':[{},{}]})
        view = dict(summary(report))
        self.assertEqual(view['综合评估筛选'],'未通过')
        self.assertEqual(view['独立测试案例数'],2)
        self.assertEqual(view['推理策略一致性'],'通过')
        self.assertIn('审批',view['正式激活'])
