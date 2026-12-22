import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock
from zhengdao.native_actions import NativeActions


class NativeActionsTest(unittest.TestCase):
    def test_direct_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            center, jobs, evaluations, versions = [Mock() for _ in range(4)]
            center.database = Path(tmp)/'photos.db'
            center.database.touch()
            jobs.busy.return_value = evaluations.busy.return_value = False
            events = []
            @contextmanager
            def lease(path):
                events.append('lock')
                yield
                events.append('unlock')
            release = Mock()
            api = NativeActions(center, jobs, evaluations, versions, lease=lease, release=release)
            req = {'name':'one'}
            api.dispatch('import', req)
            center.dispatch.assert_called_once_with('import', req)
            self.assertEqual(events, ['lock','unlock'])
            api.dispatch('train', req)
            release.assert_called_once()
            jobs.start.assert_called_once_with(center.database, req)
            api.dispatch('approve', req)
            versions.dispatch.assert_called_once_with('approve', req)
            jobs.busy.return_value = True
            with self.assertRaises(ValueError):
                api.dispatch('evaluate', req)
            api.dispatch('job', req)
            jobs.status.assert_called_once_with('one')
            api.dispatch('evaluation_status', {})
            evaluations.status.assert_called_once_with(None)
