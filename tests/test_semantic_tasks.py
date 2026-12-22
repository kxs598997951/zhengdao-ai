import unittest
from zhengdao.semantic_tasks import TASKS, task_spec, validate_image_count, response_schema, validate_answer


class SemanticTasks(unittest.TestCase):
    def test_contracts_share_fields_and_controls(self):
        for name, task in TASKS.items():
            self.assertIs(task_spec(name), task)
            schema = response_schema(task.fields)
            self.assertEqual(set(schema['required']), set(task.fields))
            self.assertFalse(schema['additionalProperties'])
            self.assertTrue(set(task.controls) <= set(task.fields))
            for count in task.image_counts:
                validate_image_count(name, count)
            with self.assertRaises(ValueError):
                validate_image_count(name, 0)

    def test_open_vocabulary_target(self):
        fields = task_spec('locate').fields
        for target in ('任意陌生纹理', '两处不连续的反光区域', '空间关系中的局部', 'unknown visual pattern'):
            answer = dict(target=target, polygons='[[[1,1],[2,1],[2,2]]]', confidence=90, safe=True)
            self.assertIs(validate_answer(fields, answer), answer)

    def test_strict_types_and_extra_fields(self):
        fields = task_spec('locate').fields
        answer = dict(target='局部', polygons='[]', confidence=80, safe=False)
        for bad in (dict(answer, safe=1), dict(answer, confidence=True), dict(answer, confidence=101),
                    dict(answer, target='x'*513), dict(answer, polygons='x'*4097), dict(answer, command='run')):
            with self.assertRaises(ValueError):
                validate_answer(fields, bad)
        with self.assertRaises(ValueError):
            validate_answer(fields, {})

    def test_polygon_budget_consistent(self):
        fields = task_spec('locate').fields
        answer = dict(target='区域', polygons='x'*4096, confidence=0, safe=False)
        self.assertEqual(validate_answer(fields, answer), answer)

    def test_unknown_task_and_invalid_operation(self):
        with self.assertRaises(ValueError):
            task_spec('unknown')
        fields = task_spec('plan').fields
        answer = dict(operation='unclear', scene='', protect='', shadow='', prompt='', negative='')
        validate_answer(fields, answer)
        with self.assertRaises(ValueError):
            validate_answer(fields, dict(answer, operation='run_code'))
