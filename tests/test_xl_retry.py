import unittest
from zhengdao.xl_retry import StageError, resource_failure, retry_stage


class RetryTest(unittest.TestCase):
    def test_quality_order(self):
        seen = []
        def run(mode):
            seen.append(mode)
            if mode != 'compact':
                raise StageError('OOM', resource=True)
            return 42
        self.assertEqual(retry_stage(run), 42)
        self.assertEqual(seen, ['full', 'offload', 'disk', 'compact'])

    def test_nonresource_error(self):
        seen = []
        def run(mode):
            seen.append(mode)
            raise StageError('invalid adapter')
        with self.assertRaisesRegex(StageError, 'invalid adapter'):
            retry_stage(run)
        self.assertEqual(seen, ['full'])

    def test_classification(self):
        self.assertTrue(resource_failure(MemoryError()))
        self.assertTrue(resource_failure(RuntimeError('CUDA out of memory')))
        self.assertFalse(resource_failure(ValueError('out of memory')))
        self.assertFalse(resource_failure(RuntimeError('invalid tensor shape')))
