import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from zhengdao.isolated import run_stage

class IsolationTest(unittest.TestCase):
    def test_roundtrip_and_failure(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'fake_stage.py').write_text('''import sys,json,numpy as np
from pathlib import Path
p=Path(sys.argv[1]); r=json.loads((p/'request.json').read_text())
if r.get('fail'): sys.exit(3)
a=np.load(p/'rgb.npy',allow_pickle=False)
np.save(p/'result.npy',a+1,allow_pickle=False)
(p/'report.json').write_text(json.dumps({'ok':True,'pid':__import__('os').getpid()}))
''')
            with patch.dict(os.environ, {'PYTHONPATH': d+os.pathsep+os.getcwd()}):
                report, result = run_stage('fake_stage', {}, {'rgb':np.zeros((3,4,3),np.uint8)})
                self.assertNotEqual(report['pid'], os.getpid())
                self.assertTrue((result==1).all())
                with self.assertRaisesRegex(ValueError, '3'):
                    run_stage('fake_stage', {'fail':True})

if __name__ == '__main__': unittest.main()
