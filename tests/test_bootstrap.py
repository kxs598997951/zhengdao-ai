"""Test provisioning without downloading models, using small local HTTP fixtures."""
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from pathlib import Path
import os
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
def module(name,filename):
    spec=importlib.util.spec_from_file_location(name,ROOT/"scripts"/filename)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

assets=module("assets","prepare-full.py")
bootstrap=module("bootstrap","bootstrap.py")
PAYLOAD=b"verified model data"*1200

class Handler(BaseHTTPRequestHandler):
    ignore_range=False
    ranges=[]
    def do_GET(self):
        requested=self.headers.get("Range")
        self.ranges.append(requested)
        if requested and not self.ignore_range:
            start=int(requested.split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range",f"bytes {start}-{len(PAYLOAD)-1}/{len(PAYLOAD)}")
            body=PAYLOAD[start:]
        else:
            self.send_response(200)
            body=PAYLOAD
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self,*_):
        pass

class ProvisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.dst=self.root/"weights"
        Handler.ranges=[]
        Handler.ignore_range=False
        self.server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.url=f"http://127.0.0.1:{self.server.server_port}/weights"
        self.sha=hashlib.sha256(PAYLOAD).hexdigest()
    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()
    def test_resume_reuses_verified_file_offline(self):
        self.dst.with_name("weights.part").write_bytes(PAYLOAD[:777])
        assets.download(self.dst,self.url,len(PAYLOAD),self.sha)
        self.assertEqual(Handler.ranges,["bytes=777-"])
        self.assertEqual(self.dst.read_bytes(),PAYLOAD)
        assets.download(self.dst,"invalid",len(PAYLOAD),self.sha,True)
    def test_server_ignores_range(self):
        Handler.ignore_range=True
        self.dst.with_name("weights.part").write_bytes(PAYLOAD[:123])
        with patch.object(assets.time,"sleep"):
            assets.download(self.dst,self.url,len(PAYLOAD),self.sha)
        self.assertEqual(self.dst.read_bytes(),PAYLOAD)
    def test_corrupt_weight_never_accepted(self):
        with patch.object(assets.time,"sleep"):
            with self.assertRaises(ValueError):
                assets.download(self.dst,self.url,len(PAYLOAD),"0"*64)
        self.assertFalse(self.dst.exists())
    def test_git_blob_digest(self):
        self.dst.write_bytes(PAYLOAD)
        blob=hashlib.sha1(f"blob {len(PAYLOAD)}\0".encode()+PAYLOAD).hexdigest()
        self.assertTrue(assets.check(self.dst,len(PAYLOAD),blob))
    def test_training_lock_requires_all_pinned_files(self):
        rows=[["qwen4-original",assets.TRAIN_REPO,assets.TRAIN_REV,name,123,"1"*64]
              for name in assets.TRAIN_FILES]
        self.assertEqual(assets.validate_training_lock(rows),rows)
        with self.assertRaises(ValueError):
            assets.validate_training_lock(rows[:-1])
        rows[0][2]="main"
        with self.assertRaises(ValueError):
            assets.validate_training_lock(rows)
    def test_backend_auto_selects(self):
        with patch.object(bootstrap,"nvidia_present",return_value=True):
            self.assertEqual(bootstrap.backend(),"cuda")
        with patch.object(bootstrap,"nvidia_present",return_value=False),patch.object(bootstrap.platform,"system",return_value="Darwin"),patch.object(bootstrap.platform,"machine",return_value="arm64"):
            self.assertEqual(bootstrap.backend(),"mps")
    def test_default_prepares_inference_only(self):
        with patch.dict(os.environ),patch.object(bootstrap,"configure_storage"),patch.object(bootstrap,"TOOLS",self.root/".bootstrap"),patch.object(bootstrap,"ROOT",self.root),patch.object(bootstrap,"backend",return_value="cpu"),patch.object(bootstrap,"install_dependencies") as deps,patch.object(bootstrap,"assets_module") as asset,patch.object(bootstrap.subprocess,"check_output",return_value=json.dumps({"device":"cpu","total_ram":16,"free_ram":10})):
            bootstrap.main(["--prepare-only","--offline"])
            deps.assert_called_once_with("cpu",True)
            asset.return_value.prepare.assert_called_once_with(self.root/"models",quality=False,training=False,offline=True,profile={"vision":"qwen4","sdxl":False,"hardware":{"device":"cpu","total_ram":16,"free_ram":10},"verified":False})
            with bootstrap.startup_lock(self.root/".bootstrap/startup.lock"):
                pass

    def test_explicit_training_assets_requests_new_training_manifest(self):
        with patch.dict(os.environ),patch.object(bootstrap,"configure_storage"),patch.object(bootstrap,"TOOLS",self.root/".bootstrap"),patch.object(bootstrap,"ROOT",self.root),patch.object(bootstrap,"backend",return_value="cpu"),patch.object(bootstrap,"install_dependencies"),patch.object(bootstrap,"assets_module") as asset,patch.object(bootstrap.subprocess,"check_output",return_value=json.dumps({"device":"cpu","total_ram":16,"free_ram":10})):
            bootstrap.main(["--prepare-only","--offline","--training-assets"])
            asset.return_value.prepare.assert_called_once_with(self.root/"models",quality=False,training=True,offline=True,profile={"vision":"qwen4","sdxl":False,"hardware":{"device":"cpu","total_ram":16,"free_ram":10},"verified":False})


class LocalQualityCheck(unittest.TestCase):
    def test_verify_without_fetching(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(assets,"ROOT",Path(tmp)), patch.object(assets,"download") as download:
            root = Path(tmp)
            (root/"quality.lock.json").write_text(json.dumps([["sdxl","repo","rev","file",3,hashlib.sha256(b"abc").hexdigest()]]))
            (root/"sdxl").mkdir()
            path = root/"sdxl"/"file"
            self.assertIn("sdxl/file",assets.local_xl_problem(root))
            path.write_bytes(b"abd")
            self.assertTrue(assets.local_xl_problem(root))
            path.write_bytes(b"abc")
            self.assertFalse(assets.local_xl_problem(root))
            download.assert_not_called()


class RawSetup(unittest.TestCase):
    def test_missing_in_venv(self):
        with patch.object(bootstrap.sys, "prefix", "test-venv"), patch.object(bootstrap.importlib.util,"find_spec",return_value=None), patch.object(bootstrap,"install_packages") as install, patch.object(bootstrap,"run") as verify:
            bootstrap.prepare_raw(False)
            self.assertEqual(install.call_args.args[1], ["rawpy==0.25.1"])
            verify.assert_called_once()

    def test_reuse(self):
        with patch.object(bootstrap.importlib.util,"find_spec",return_value=True), patch.object(bootstrap,"install_packages") as install, patch.object(bootstrap,"run") as verify:
            bootstrap.prepare_raw(False)
            install.assert_not_called()
            verify.assert_called_once()

    def test_offline(self):
        with patch.object(bootstrap.importlib.util,"find_spec",return_value=None), patch.object(bootstrap,"install_packages") as install:
            bootstrap.prepare_raw(True)
            with self.assertRaises(RuntimeError):
                bootstrap.prepare_raw(True, required=True)
            install.assert_not_called()

if __name__=="__main__":
    unittest.main()
