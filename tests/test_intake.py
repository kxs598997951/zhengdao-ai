import io
from contextlib import closing
import sqlite3
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from zhengdao.intake import ingest


class IntakeTest(unittest.TestCase):
    def test_mixed_and_repeated_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'mixed'; root.mkdir()
            db = Path(tmp)/'learning.db'
            Image.new('RGB',(800,400),'red').save(root/'a.png')
            Image.new('RGB',(800,400),'red').save(root/'copy.png')
            Image.new('RGB',(400,800),'blue').save(root/'b.png')
            Image.new('RGB',(32,32)).save(root/'tiny.png')
            (root/'broken.jpg').write_bytes(b'broken')
            self.assertEqual(ingest(root,db),dict(batch=1,added=2,duplicate=1,rejected=2))
            self.assertEqual(ingest(root,db),dict(batch=2,added=0,duplicate=3,rejected=2))
            with closing(sqlite3.connect(db)) as con:
                rows=con.execute('SELECT width,height,thumbnail FROM photos').fetchall()
                self.assertEqual(len(rows),2)
                for w,h,thumb in rows:
                    with Image.open(io.BytesIO(thumb)) as im:
                        self.assertEqual(max(im.size),384)
                self.assertEqual(con.execute('SELECT count(*) FROM entries').fetchone()[0],10)
            with Image.open(root/'a.png') as im:
                self.assertEqual(im.size,(800,400))

    def test_flat_folder_and_new_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'one'; root.mkdir()
            other=Path(tmp)/'two'; other.mkdir()
            db=Path(tmp)/'learning.db'
            Image.new('RGB',(200,200),'green').save(root/'a.png')
            Image.new('RGB',(200,200),'green').save(other/'renamed.png')
            self.assertEqual(ingest(root,db)['added'],1)
            self.assertEqual(ingest(other,db)['duplicate'],1)
            with self.assertRaises(ValueError):
                ingest(root,root/'bad.db')
