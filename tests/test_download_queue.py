"""Release regressions for the actual v0.1.4 incident and resilient task queue."""
import hashlib
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from download_progress import sources, RouteHealth, ModelScopeCatalog, PreparationIncomplete
spec=importlib.util.spec_from_file_location("queue_assets",ROOT/"scripts"/"prepare-full.py")
assets=importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)

class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
    def tearDown(self):
        self.temp.cleanup()

    def test_incident_config_recovered_without_network(self):
        row=next(r for r in json.loads((ROOT/"models.lock.json").read_text()) if r[3]=="vae/config.json")
        group,repo,rev,name,size,sha=row
        dst=self.root/group/name
        with patch.object(assets,"open_url",side_effect=AssertionError("network must not be used")):
            assets.download(dst,f"https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true",size,sha,offline=True)
        self.assertEqual(size,552)
        self.assertEqual(hashlib.sha256(dst.read_bytes()).hexdigest(),sha)
        self.assertTrue(assets.check(dst,size,sha))

    def test_all_bundled_configs_match_existing_locks(self):
        rows=json.loads((ROOT/"models.lock.json").read_text())+json.loads((ROOT/"quality.lock.json").read_text())
        seeds=json.loads((ROOT/"scripts"/"seed-configs.json").read_text())
        self.assertGreaterEqual(len(seeds),1)
        for sha,raw in seeds.items():
            entry=next(r for r in rows if r[5]==sha)
            b=raw.encode("utf-8")
            self.assertEqual(len(b),entry[4])
            self.assertEqual(hashlib.sha256(b).hexdigest(),sha)

    def test_skip_failed_file_then_concentrated_retry(self):
        order=[]
        q=assets.DownloadQueue(self.root)
        def fail_then_succeed():
            order.append("first")
            if order.count("first")==1:
                raise OSError("403")
        q.task("a/config.json",fail_then_succeed,552)
        q.task("b/weights",lambda:order.append("second"),12345)
        self.assertEqual(order,["first","second"])
        self.assertIn("a/config.json",json.loads(q.path.read_text())["pending"])
        q.retry()
        q.finish()
        self.assertEqual(order,["first","second","first"])
        self.assertEqual(json.loads(q.path.read_text())["pending"],{})
        self.assertEqual(q.completed,{"a/config.json","b/weights"})

    def test_persists_failure_and_prioritizes_next_run(self):
        q=assets.DownloadQueue(self.root)
        q.task("a/blocked",lambda:(_ for _ in ()).throw(OSError("403")),123)
        q.task("b/ok",lambda:None,456)
        q.retry()
        with self.assertRaises(PreparationIncomplete):
            q.finish()
        self.assertEqual(set(q.pending),{"a/blocked"})
        rows=[["b","repo","rev","ok",1,"1"*64],["a","repo","rev","blocked",1,"2"*64]]
        q2=assets.DownloadQueue(self.root)
        order=[]
        with patch.object(assets,"download",side_effect=lambda dst,*a,**kw:order.append(dst.parent.name+"/"+dst.name)):
            assets.prepare_group(self.root,rows,"test",False,queue=q2)
        self.assertEqual(order,["a/blocked","b/ok"])
        q2.finish()
        self.assertEqual(q2.pending,{})

    def test_interrupt_persists_pending(self):
        q=assets.DownloadQueue(self.root)
        with self.assertRaises(KeyboardInterrupt):
            q.task("model/in-progress",lambda:(_ for _ in ()).throw(KeyboardInterrupt()))
        self.assertIn("model/in-progress",assets.DownloadQueue(self.root).previous)

    def test_no_false_ready_and_other_stages_continue(self):
        calls=[]
        rows=[["a","repo","rev","blocked",1,"1"*64],["b","repo","rev","ok",1,"2"*64]]
        def attempt(dst,*a,**kw):
            calls.append(dst.name)
            if dst.name=="blocked":
                raise OSError("403")
        with patch("zhengdao.sam_assets.prepare_configs"),patch.object(assets,"weights_for",return_value=rows),patch.object(assets,"download",side_effect=attempt),patch.object(assets,"install_runtime",side_effect=lambda *a,**kw:calls.append("runtime")),patch.object(assets,"training_weights",side_effect=lambda *a:[]):
            with self.assertRaises(PreparationIncomplete):
                assets.prepare(self.root,quality=True,training=True)
        self.assertEqual(calls,["blocked","ok","model.safetensors","runtime","blocked"])
        for marker in (".full-ready",".quality-ready",".training-ready"):
            self.assertFalse((self.root/marker).exists())

    def test_source_variants_preserve_pin(self):
        url="https://huggingface.co/a/b/resolve/fixed/vae/config.json?download=true"
        with patch.dict(os.environ,{"ZHENGDAO_OFFICIAL_ONLY":"0"}):
            routes=sources(url)
        self.assertIn("https://hf-mirror.com/a/b/resolve/fixed/vae/config.json",routes)
        self.assertIn("https://hf-mirror.com/a/b/raw/fixed/vae/config.json",routes)
        self.assertTrue(all("/fixed/" in r for r in routes))
        with patch.dict(os.environ,{"ZHENGDAO_OFFICIAL_ONLY":"1"}):
            self.assertTrue(all(r.startswith("https://huggingface.co/") for r in sources(url)))

    def test_cooldown_only_connection_error_not_file_403(self):
        health=RouteHealth()
        u="https://hf-mirror.com/a"
        health.failed(u,HTTPError(u,403,"Forbidden",{},None))
        self.assertTrue(health.available("https://hf-mirror.com/b"))
        health.failed(u,URLError(TimeoutError("down")))
        self.assertFalse(health.available("https://hf-mirror.com/b"))
        self.assertTrue(health.available("https://huggingface.co/b"))
        health.reset()
        self.assertTrue(health.available(u))

    def test_modelscope_requires_both_size_and_original_hash(self):
        catalog=ModelScopeCatalog()
        repo="Qwen/Qwen3-VL-4B-Instruct-GGUF"
        name="weights.gguf"
        sha="1"*64
        catalog.cache[repo]={name:(123,sha)}
        url=f"https://huggingface.co/{repo}/resolve/fixed/{name}?download=true"
        with patch.dict(os.environ,{"ZHENGDAO_OFFICIAL_ONLY":"0"}):
            self.assertIn("modelscope.cn",catalog.candidate(url,123,sha))
            self.assertIsNone(catalog.candidate(url,124,sha))
            self.assertIsNone(catalog.candidate(url,123,"2"*64))
        with patch.dict(os.environ,{"ZHENGDAO_OFFICIAL_ONLY":"1"}):
            self.assertIsNone(catalog.candidate(url,123,sha))

    def test_actual_403_then_plain_route_succeeds(self):
        payload=b"config content"
        seen=[]
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.path)
                if "download=true" in self.path:
                    self.send_error(403); return
                self.send_response(200)
                self.send_header("Content-Length",str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            def log_message(self,*a): pass
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            url=f"http://127.0.0.1:{server.server_port}/config.json"
            dst=self.root/"config.json"
            with patch.object(assets,"sources",return_value=(url+"?download=true",url)),patch.object(assets.time,"sleep"):
                assets.download(dst,url,len(payload),hashlib.sha256(payload).hexdigest())
            self.assertEqual(seen,["/config.json?download=true","/config.json"])
            self.assertEqual(dst.read_bytes(),payload)
        finally:
            server.shutdown();server.server_close();thread.join()
if __name__=="__main__":unittest.main()
