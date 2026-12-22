import tempfile
import unittest
from pathlib import Path
from zhengdao.learning_audit_config import configure, verify, build


class AuditConfigTest(unittest.TestCase):
    def test_pin_and_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            req = {'auto_audit': True}
            for role in ('teacher','reviewer'):
                for key in ('binary','model','mmproj'):
                    path = root/(role+'_'+key)
                    path.write_bytes(path.name.encode())
                    req[path.name] = str(path)
            config = configure(req)
            verify(config)
            self.assertIsNone(build(None))
            self.assertIsNone(configure({}))
            with self.assertRaises(ValueError):
                configure(dict(req,reviewer_model=req['teacher_model']))
            Path(req['reviewer_model']).write_bytes(b'changed')
            with self.assertRaises(ValueError): verify(config)
