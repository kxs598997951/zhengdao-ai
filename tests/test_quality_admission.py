import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from zhengdao.core import Frame,load_image
from zhengdao.quality import Outcome
from zhengdao.personal import Personal

class Admission(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        self.db=Personal(self.root);self.addCleanup(self.db.forget)
        self.src=Frame(np.full((100,100,3),90,np.uint8));self.mask=np.zeros((100,100),bool);self.mask[20:60,20:60]=True
        self.dst=Frame(self.src.rgb.copy());self.dst.rgb[self.mask]=100
    def ticket(self,passed):
        return self.db.remember(Outcome(self.src,self.mask,self.dst,{'quality_protocol':'multi_view_v1','passed':passed,'attempts':[{}],'selected':0}))
    def test_rejected_preview_not_admitted(self):
        ticket=self.ticket(False)
        with self.assertRaisesRegex(ValueError,'不能作为'):self.db.accept(ticket)
        self.assertFalse((self.root/'accepted').exists());self.assertIs(self.db.get(ticket).result,self.dst)
    def test_pass_still_requires_user_accept(self):
        ticket=self.ticket(True);self.assertFalse((self.root/'accepted').exists())
        self.db.accept(ticket);folder,=(self.root/'accepted').iterdir()
        self.assertTrue(json.loads((folder/'edit.json').read_text())['passed'])
        np.testing.assert_array_equal(load_image((folder/'target.png').read_bytes()).rgb,self.dst.rgb)
        with self.assertRaises(ValueError):self.db.get(ticket)
    def test_missing_pass_fails_closed(self):
        ticket=self.ticket(None)
        with self.assertRaises(ValueError):self.db.accept(ticket)
