"""Opt-in, local-only style references and individually accepted edit pairs."""
import hashlib
import io
import json
import secrets
import shutil
import sqlite3
import tempfile
import threading
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .core import encode, png
from .quality import thumbnail


def descriptor(rgb):
    """Normalized colour histogram and spatial luminance / texture summaries."""
    small = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    hist = cv2.calcHist([lab], [0, 1, 2], None, [8, 8, 8], [0, 256]*3).ravel()
    light = lab[:, :, 0].astype(np.float32)/255
    detail = np.abs(cv2.Laplacian(light, cv2.CV_32F))
    pools = [cv2.resize(x, (4, 4), interpolation=cv2.INTER_AREA).ravel() for x in (light, detail)]
    return np.concatenate([np.sqrt(hist/hist.sum()), pools[0]/4, pools[1]/4]).astype("<f4")


class Personal:
    def __init__(self, root):
        self.root = Path(root).expanduser()
        self.pending = None
        self.lock = threading.RLock()

    def _connect(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        db = sqlite3.connect(self.root/"style.sqlite")
        db.execute("CREATE TABLE IF NOT EXISTS photos(id TEXT PRIMARY KEY, descriptor BLOB, preview BLOB)")
        return db

    def add(self, frame):
        rgb = thumbnail(frame.rgb)
        out = io.BytesIO()
        Image.fromarray(rgb).save(out, format="JPEG", quality=92)
        data = out.getvalue()
        with closing(self._connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO photos VALUES(?,?,?)",
                       (hashlib.sha256(data).hexdigest(), descriptor(rgb).tobytes(), data))
            return db.execute("SELECT COUNT(*) FROM photos").fetchone()[0]

    def nearest(self, frame):
        target = descriptor(thumbnail(frame.rgb))
        with closing(self._connect()) as db:
            nearest = min(((np.linalg.norm(target-np.frombuffer(blob, dtype="<f4")), key)
                           for key, blob in db.execute("SELECT id,descriptor FROM photos")), default=None)
            if not nearest:
                raise ValueError("个人参考库为空，请先添加照片或取消勾选参考库。")
            data = db.execute("SELECT preview FROM photos WHERE id=?", (nearest[1],)).fetchone()[0]
        with Image.open(io.BytesIO(data)) as image:
            return np.array(image.convert("RGB"))

    def forget(self, key=None):
        with self.lock:
            if self.pending and (key is None or key == self.pending[0]):
                self.pending[2].cancel()
                self.pending = None

    def remember(self, outcome):
        with self.lock:
            self.forget()
            key = secrets.token_hex(24)
            timer = threading.Timer(1800, self.forget, args=(key,))
            timer.daemon = True
            self.pending = (key, outcome, timer)
            timer.start()
            return key

    def get(self, key):
        with self.lock:
            if not self.pending or not isinstance(key, str) or not secrets.compare_digest(key, self.pending[0]):
                raise ValueError("结果已过期或被新任务替换，请重新生成。")
            return self.pending[1]

    def accept(self, key):
        with self.lock:
            item = self.get(key)
            if item.report.get('quality_protocol') == 'multi_view_v1' and item.report.get('passed') is not True:
                raise ValueError('本次生成未通过完整质量复核，仅供查看或诊断导出，不能作为认可学习样本。')
            root = self.root/"accepted"
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
            try:
                (stage/"source.png").write_bytes(encode(item.base, "png"))
                (stage/"target.png").write_bytes(encode(item.result, "png"))
                (stage/"mask.png").write_bytes(png(item.mask.astype(np.uint8)*255))
                (stage/"edit.json").write_text(json.dumps(item.report, ensure_ascii=False, indent=2), encoding="utf-8")
                stage.rename(root/secrets.token_hex(16))
            finally:
                if stage.exists():
                    shutil.rmtree(stage)
            self.forget(key)
