"""Local mixed-photo intake, independent of training admission or topic labels."""
import hashlib
import io
import sqlite3
from pathlib import Path
from PIL import Image
from .corpus import decode, EXTENSIONS


def ingest(root, database):
    root, database = Path(root).resolve(), Path(database).resolve()
    if not root.is_dir() or root in database.parents:
        raise ValueError('素材目录必须存在，学习数据库必须位于素材目录之外。')
    database.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(database)
    try:
        db.executescript('''CREATE TABLE IF NOT EXISTS photos (
            digest TEXT PRIMARY KEY, source TEXT NOT NULL, width INTEGER NOT NULL,
            height INTEGER NOT NULL, thumbnail BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS batches (id INTEGER PRIMARY KEY, root TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS entries (batch INTEGER NOT NULL, path TEXT NOT NULL,
            digest TEXT, status TEXT NOT NULL, reason TEXT NOT NULL, PRIMARY KEY(batch,path));''')
        with db:
            batch = db.execute('INSERT INTO batches(root) VALUES (?)', (str(root),)).lastrowid
            counts = dict(added=0, duplicate=0, rejected=0)
            for p in sorted(root.rglob('*')):
                if p.is_symlink() or not p.is_file() or p.suffix.lower() not in EXTENSIONS or root not in p.resolve().parents:
                    continue
                digest, reason = None, ''
                try:
                    with decode(p) as im:
                        w, h = im.size
                        if min(w,h) < 128:
                            raise ValueError('图像尺寸小于128像素')
                        digest = hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                        if db.execute('SELECT 1 FROM photos WHERE digest=?', (digest,)).fetchone():
                            status = 'duplicate'
                        else:
                            im.thumbnail((384,384), Image.Resampling.LANCZOS)
                            buf = io.BytesIO()
                            im.save(buf, format='JPEG', quality=85)
                            status = 'added'
                except (OSError, ValueError, ImportError, Image.DecompressionBombError) as exc:
                    status, reason = 'rejected', str(exc)
                if status == 'added':
                    db.execute('INSERT INTO photos VALUES (?,?,?,?,?)', (digest,str(p.resolve()),w,h,buf.getvalue()))
                db.execute('INSERT INTO entries VALUES (?,?,?,?,?)', (batch,p.relative_to(root).as_posix(),digest,status,reason))
                counts[status] += 1
        return dict(batch=batch, **counts)
    finally:
        db.close()
