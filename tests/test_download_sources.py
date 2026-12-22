"""Local HTTP regressions: mirror fallback, interrupted transfer, data and cache reuse."""
from contextlib import redirect_stdout
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import bootstrap
from download_progress import Progress, sources, package_env, PYPI, PYPI_MIRROR
spec=importlib.util.spec_from_file_location("source_assets",ROOT/"scripts"/"prepare-full.py")
assets=importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)
PAYLOAD=b"download demonstration fixture"*10000

class Handler(BaseHTTPRequestHandler):
    seen=[]
    def do_GET(self):
        received=self.headers.get("Range")
        self.seen.append((self.path,received))
        if self.path=="/unavailable":
            self.send_error(503); return
        offset=int(received.split("=")[1].split("-")[0]) if received else 0
        self.send_response(206 if offset else 200)
        if offset:
            self.send_header("Content-Range",f"bytes {offset}-{len(PAYLOAD)-1}/{len(PAYLOAD)}")
        self.send_header("Content-Length",str(len(PAYLOAD)-offset))
        self.end_headers()
        if self.path=="/disconnect":
            self.wfile.write(PAYLOAD[offset:offset+12000])
            self.wfile.flush()
            self.close_connection=True
        else:
            self.wfile.write(PAYLOAD[offset:])
    def log_message(self,*_): pass

class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.dst=self.root/"model"
        self.server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        Handler.seen.clear()
        self.url=f"http://127.0.0.1:{self.server.server_port}"
        self.sha=hashlib.sha256(PAYLOAD).hexdigest()
    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()
    def test_mirror_switch_with_existing_partial(self):
        part=self.dst.with_name("model.part")
        part.write_bytes(PAYLOAD[:1000])
        log=io.StringIO()
        with patch.object(assets,"sources",return_value=(self.url+"/unavailable",self.url+"/ok")),patch.object(assets.time,"sleep"),redirect_stdout(log):
            assets.download(self.dst,self.url+"/ok",len(PAYLOAD),self.sha)
        self.assertEqual(Handler.seen,[("/unavailable","bytes=1000-"),("/ok","bytes=1000-")])
        self.assertEqual(self.dst.read_bytes(),PAYLOAD)
        self.assertIn("ETA",log.getvalue())
        self.assertIn("100.0%",log.getvalue())
        self.assertIn("自动换源",log.getvalue())
    def test_disconnect_preserves_received_bytes(self):
        with patch.object(assets,"sources",return_value=(self.url+"/disconnect",self.url+"/ok")),patch.object(assets.time,"sleep"):
            assets.download(self.dst,self.url+"/ok",len(PAYLOAD),self.sha)
        self.assertEqual(Handler.seen,[("/disconnect",None),("/ok","bytes=12000-")])
        self.assertEqual(self.dst.read_bytes(),PAYLOAD)
    def test_all_fail_keep_partial_and_other_file(self):
        part=self.dst.with_name("model.part")
        part.write_bytes(PAYLOAD[:1000])
        other=self.root/"other"
        other.write_bytes(b"already installed")
        with patch.object(assets,"sources",return_value=(self.url+"/unavailable",)),patch.object(assets.time,"sleep"):
            with self.assertRaises(OSError):
                assets.download(self.dst,self.url+"/unavailable",len(PAYLOAD),self.sha)
        self.assertEqual(len(Handler.seen),6)
        self.assertEqual(part.read_bytes(),PAYLOAD[:1000])
        self.assertEqual(other.read_bytes(),b"already installed")
    def test_source_and_opt_out(self):
        url="https://huggingface.co/Test/Model/resolve/commit/weights"
        with patch.dict(os.environ,{"ZHENGDAO_OFFICIAL_ONLY":"0"}):
            self.assertEqual(sources(url),("https://hf-mirror.com/Test/Model/resolve/commit/weights",url))
        with patch.dict(os.environ,{"ZHENGDAO_OFFICIAL_ONLY":"1"}):
            self.assertEqual(sources(url),(url,))
    def test_pip_fallback_and_progress_flag(self):
        with patch.object(bootstrap,"pip_progress_mode",return_value="raw"),patch.object(bootstrap,"run",side_effect=[subprocess.CalledProcessError(1,[]),None]) as runner,patch("time.sleep"):
            bootstrap.install_packages(["pip","install"],["wheel"],[PYPI_MIRROR,PYPI])
        self.assertTrue(all("raw" in call.args[0] for call in runner.call_args_list))
        self.assertIn(PYPI_MIRROR,runner.call_args_list[0].args[0])
        self.assertIn(PYPI,runner.call_args_list[1].args[0])
    def test_local_cache_routes(self):
        old=tempfile.tempdir
        try:
            with patch.dict(os.environ),patch.object(bootstrap,"TOOLS",self.root/".bootstrap"),patch.object(bootstrap,"ROOT",self.root):
                bootstrap.configure_storage()
                for key in ("PIP_CACHE_DIR","HF_HOME","TORCH_HOME","TEMP","TMP","TMPDIR"):
                    p=Path(os.environ[key])
                    self.assertTrue(p.is_dir())
                    self.assertTrue(p.is_relative_to(self.root))
        finally: tempfile.tempdir=old
    def test_proxy_setting_not_modified_globally(self):
        with patch.dict(os.environ,{"HTTPS_PROXY":"http://example.invalid:1"}):
            self.assertNotIn("HTTPS_PROXY",package_env(direct=True))
            self.assertIn("HTTPS_PROXY",os.environ)
    def test_inference_not_blocked_by_training_metadata(self):
        order=[]
        with patch.object(assets,"weights_for",return_value=[]),patch.object(assets,"prepare_group",side_effect=lambda m,r,l,o,**kw:order.append(l)),patch.object(assets,"install_runtime",side_effect=lambda *a,**kw:order.append("runtime")),patch.object(assets,"training_weights",side_effect=OSError("metadata unreachable")):
            with self.assertRaises(assets.PreparationIncomplete):
                assets.prepare(self.root,training=True)
        self.assertEqual(order,["推理模型","runtime"])
        self.assertFalse((self.root/".training-ready").exists())
if __name__=="__main__": unittest.main()
