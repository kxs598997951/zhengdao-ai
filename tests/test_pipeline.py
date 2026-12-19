import base64
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from zhengdao.app import Handler, ROOT, Server, config, main
from zhengdao.core import Frame, compose, encode, interpret, load_image, perform, png, select_box
from zhengdao.engines import Comfy, Lama, Vision, endpoint, render_graph
from zhengdao.local_engines import decode_plan


def scene(w=400,h=260):
    y,x=np.indices((h,w))
    truth=np.stack([80+x*45/w+y*30/h,100+y*40/h,125+x*54/w],axis=-1).astype(np.uint8)
    mask=((x-w*.52)**2+(y-h*.52)**2)<(h*.105)**2
    img=truth.copy();img[mask]=(242,34,18)
    return img,mask,truth


class Core(unittest.TestCase):
    def setUp(self): self.img,self.mask,self.truth=scene()

    def unchanged(self,a,b,mask): self.assertFalse(np.any(a[~mask]!=b[~mask]))

    def test_remove_large_and_lossless(self):
        rgb,m,_=scene(6048,4032)
        edited=perform(Frame(rgb),"remove",m,feather=2)
        self.assertEqual(edited.rgb.shape,rgb.shape)
        self.unchanged(rgb,edited.rgb,m)
        self.assertTrue(np.any(edited.rgb[m]!=rgb[m]))
        decoded=load_image(encode(edited,"png"))
        np.testing.assert_array_equal(decoded.rgb,edited.rgb)
        self.assertEqual(load_image(encode(edited,"jpg")).rgb.shape,rgb.shape)

    def test_clone_exact_source(self):
        b=perform(Frame(self.img),"clone",self.mask,offset=(87,3))
        sy,sx=np.nonzero(self.mask)
        np.testing.assert_array_equal(b.rgb[self.mask],self.img[sy+3,sx+87])
        self.unchanged(self.img,b.rgb,self.mask)
        with self.assertRaises(ValueError):
            perform(Frame(self.img),"clone",self.mask,offset=(999,2))

    def test_segmentation_and_style(self):
        b=select_box(Frame(self.img),[165,90,250,180])
        self.assertGreater((self.mask&b).sum()/(self.mask|b).sum(),.9)
        changed=(self.img.astype(np.int16)+9).clip(0,255).astype(np.uint8)
        b=compose(self.img,changed,self.mask,match=True)
        np.testing.assert_array_equal(b,self.img)

    def test_expand_canvas_and_original_pixel_guard(self):
        class Engine:
            def generate(self,img,_,__):return np.full_like(img,17)
        b=perform(Frame(self.img),"outpaint",padding=[21,13,23,7],backend=Engine())
        self.assertEqual(b.rgb.shape,(280,444,3))
        np.testing.assert_array_equal(b.rgb[13:273,21:421],self.img)
        self.assertTrue((b.rgb[0]==17).all())
        with self.assertRaises(ValueError):
            perform(Frame(self.img),"outpaint",padding=[4,0,0,0])

    def test_orientation_and_transparency(self):
        stream=io.BytesIO(); exif=Image.Exif();exif[274]=6
        Image.fromarray(self.img).save(stream,format="JPEG",exif=exif)
        self.assertEqual(load_image(stream.getvalue()).rgb.shape[:2],(400,260))
        with self.assertRaises(ValueError):
            load_image(png(np.zeros((15,15,4),np.uint8)))

    def test_chinese_and_no_overwrite(self):
        self.assertEqual(interpret("去掉草坪上的纸屑，保留人物")["mode"],"lama")
        self.assertIsNone(interpret("保留人物，先去掉杂物再扩图")["mode"])
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"source.png"; src.write_bytes(png(self.img)); mask=Path(d)/"mask.png"; mask.write_bytes(png(self.mask.astype(np.uint8)*255))
            output=Path(d)/"out.png"
            run=["edit","--mode","remove","--input",str(src),"--mask",str(mask),"--output",str(output)]
            self.assertEqual(main(run),0)
            self.assertEqual(main(run),1)
            self.unchanged(self.img,load_image(output.read_bytes()).rgb,self.mask)

    def test_vision_plan_is_data_only(self):
        good=decode_plan('{"description":"古塔与湖面","operation":"fill","generation_prompt":"thin white cloud"}')
        self.assertEqual(good["model_mode"],"fill")
        self.assertEqual(good["generation_prompt"],"thin white cloud")
        bad=decode_plan('{"description":"结果","operation":"run_code","generation_prompt":"ignored"}')
        self.assertIsNone(bad["model_mode"])
        self.assertEqual(bad["generation_prompt"],"")
        self.assertIsNone(decode_plan("只返回中文说明")["model_mode"])

    @unittest.skipUnless(os.environ.get("ZD_TEST_LAMA"),"需提供真实 LaMa 权重")
    def test_real_lama(self):
        b=perform(Frame(self.img),"lama",self.mask,backend=Lama(os.environ["ZD_TEST_LAMA"]))
        self.unchanged(self.img,b.rgb,self.mask)
        orig=np.abs(self.img[self.mask].astype(int)-self.truth[self.mask]).mean()
        residual=np.abs(b.rgb[self.mask].astype(int)-self.truth[self.mask]).mean()
        print(f"真实 LaMa CPU：遮罩内 MAE {orig:.3f} → {residual:.3f}，遮罩外变化 0 像素")
        self.assertLess(residual,orig*.45)


class Stub(BaseHTTPRequestHandler):
    def log_message(self,*_): pass
    def reply(self,body,kind="application/json"):
        if not isinstance(body,bytes):body=json.dumps(body).encode()
        self.send_response(200);self.send_header("Content-Type",kind);self.end_headers();self.wfile.write(body)
    def do_POST(self):
        body=self.rfile.read(int(self.headers["Content-Length"]))
        if self.path=="/upload/image":
            multipart=BytesParser(policy=default).parsebytes(b"Content-Type: "+self.headers["Content-Type"].encode()+b"\r\n\r\n"+body)
            part=[x for x in multipart.iter_parts() if x.get_filename()][0]
            image=Image.open(io.BytesIO(part.get_payload(decode=True)))
            self.server.uploads.append((part.get_filename(),image.size,np.asarray(image).copy()))
            self.reply({"name":part.get_filename(),"subfolder":""})
        elif self.path=="/prompt":
            self.server.prompt=json.loads(body)
            self.reply({"prompt_id":"fixture"})
        elif self.path=="/api/chat":
            self.server.vision_payload=json.loads(body)
            self.reply({"message":{"content":"示例：局部背景，保留主体。"}})
    def do_GET(self):
        if self.path=="/history/fixture":
            self.reply({"fixture":{"status":{"status_str":"success"},"outputs":{"10":{"images":[{"filename":"demo.png","type":"output","subfolder":""}]}}}})
        elif self.path.startswith("/view?"):
            w,h=self.server.uploads[-2][1]; self.reply(png(np.full((h,w,3),113,np.uint8)),"image/png")


class Bridge(unittest.TestCase):
    def setup_server(self,server):
        self.addCleanup(server.server_close)
        t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
        self.addCleanup(server.shutdown)
        return "http://127.0.0.1:"+str(server.server_port)

    def test_mock_comfy_and_vision_api(self):
        http=ThreadingHTTPServer(("127.0.0.1",0),Stub);http.uploads=[]
        url=self.setup_server(http)
        cfg=config(ROOT/"config.example.json")
        cfg["generation"]["loras"]=[{"name":"portrait-test.safetensors","model":.5}]
        a,m,_=scene()
        c=Comfy(url,cfg)
        b=perform(Frame(a),"fill",m,backend=c,prompt="填充黄昏背景")
        np.testing.assert_array_equal(a[~m],b.rgb[~m]); self.assertTrue((b.rgb[m]==113).all())
        graph=http.prompt["prompt"]
        self.assertEqual(graph["4"]["inputs"]["text"],"填充黄昏背景")
        self.assertEqual(graph["8"]["inputs"]["model"],["40",0])
        self.assertEqual(graph["40"]["inputs"]["strength_model"],.5)
        self.assertSetEqual(set(np.unique(http.uploads[1][2])),{0,255})
        self.assertIn("保留主体",Vision(url,"qwen3-vl:2b").describe(Frame(a),"看图"))
        self.assertEqual(http.vision_payload["model"],"qwen3-vl:2b")
        self.assertTrue(http.vision_payload["messages"][1]["images"][0].startswith("/9j/"))
        with self.assertRaises(ValueError): endpoint("https://example.com")

    def test_http_local_and_pixels(self):
        http=Server(("127.0.0.1",0),Handler)
        http.lama=http.comfy=http.diffusion=http.vision=None
        url=self.setup_server(http);a,m,_=scene()
        def b64(b):return base64.b64encode(b).decode()
        data={"image":b64(png(a)),"mask":b64(png(m.astype(np.uint8)*255)),"mode":"remove"}
        def req(origin):
            return urllib.request.Request(url+"/api/edit",data=json.dumps(data).encode(),
                                          headers={"Origin":origin,"Content-Type":"application/json"})
        with self.assertRaises(urllib.error.HTTPError) as e: urllib.request.urlopen(req("https://bad.example"))
        self.assertEqual(e.exception.code,403)
        rgb=load_image(urllib.request.urlopen(req(url)).read()).rgb
        np.testing.assert_array_equal(a[~m],rgb[~m])
        self.assertTrue((a[m]!=rgb[m]).any())

if __name__=="__main__": unittest.main()
