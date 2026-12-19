"""Run from repo root. Actual local HTTP server + Chromium, deterministic model doubles."""
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_quality import GeneratorDouble, VisionDouble
from test_pipeline import scene
from zhengdao.app import Handler, Server
from zhengdao.core import load_image, png
from zhengdao.quality import Editor
from zhengdao.service import Studio


def main():
    with tempfile.TemporaryDirectory() as folder, Server(("127.0.0.1", 0), Handler) as server:
        root = Path(folder)
        rgb, _, _ = scene()
        (root/"input.png").write_bytes(png(rgb))
        server.lama = server.comfy = server.diffusion = server.vision = None
        server.studio = Studio(root, root)
        server.studio.editor = Editor(VisionDouble(), GeneratorDouble())
        server.studio.status = lambda: {"ready": True, "hardware": {"name": "test"}, "policy": "test"}
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            env = dict(os.environ, ZD_DIR=folder, ZD_URL=f"http://127.0.0.1:{server.server_port}/")
            subprocess.run(["node", "tests/quality-browser.cjs"], env=env, check=True, timeout=60)
        finally:
            server.shutdown()
            server.studio.personal.forget()
        pair, = (root/"accepted").iterdir()
        record = json.loads((pair/"edit.json").read_text(encoding="utf-8"))
        assert record["reference"] and record["passed"] and record["selected"] == 1
        assert (root/"result.png").read_bytes() == (pair/"target.png").read_bytes()
        out = load_image((root/"result.png").read_bytes()).rgb
        mask = load_image((pair/"mask.png").read_bytes()).rgb[:, :, 0] > 0
        assert np.array_equal(rgb[~mask], out[~mask])
        assert (rgb[mask] != out[mask]).any()
        print("PASS: local Chromium upload, reference, retry, PNG, opt-in save, protected pixels")


if __name__ == "__main__":
    main()
