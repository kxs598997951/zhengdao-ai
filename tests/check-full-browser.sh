#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
ZD_PYTHON="${ZD_PYTHON:-.venv/bin/python}"
export ZD_FULL_TEST_DIR="${ZD_FULL_TEST_DIR:-$(mktemp -d)}"
export ZD_FULL_URL=http://127.0.0.1:18966/
: "${ZD_FULL_PHOTO:?请提供公开风景样张 china.jpg 的路径}"
export ZD_FULL_PHOTO
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$ZD_FULL_TEST_DIR"
"$ZD_PYTHON" - <<'PY'
from pathlib import Path
import os,json,numpy as np
from zhengdao.core import png,load_image
d=Path(os.environ['ZD_FULL_TEST_DIR'])
a=np.full((360,480,3),(190,215,235),np.uint8)
a[190:,:]=(54,120,72)
a[145:270,180:310]=(220,31,25)
(d/'source.png').write_bytes(png(a))
original=load_image(Path(os.environ['ZD_FULL_PHOTO']).read_bytes())
(d/'photo.png').write_bytes(png(original.rgb, original.icc))
cfg=json.loads(Path('config.example.json').read_text())
cfg['local_generation'].update({"max_side":int(os.getenv("ZD_TEST_SIDE","384")),"steps":int(os.getenv("ZD_TEST_STEPS","10")),"seed":42})
(d/'config.json').write_text(json.dumps(cfg))
PY
"$ZD_PYTHON" -m zhengdao.app serve --port 18966 --config "$ZD_FULL_TEST_DIR/config.json" >"$ZD_FULL_TEST_DIR/server.log" 2>&1 &
p=$!
trap 'kill "$p" 2>/dev/null || :' EXIT
for _ in $(seq 1 30); do
  if curl -fsS "${ZD_FULL_URL}api/status" 2>/dev/null | grep -q '"generation": "sd15"'; then break; fi
  sleep 1
done
kill -0 "$p"
node tests/full-browser.cjs
"$ZD_PYTHON" - <<'PY'
from pathlib import Path
import os, numpy as np
from zhengdao.core import load_image, load_mask
d=Path(os.environ['ZD_FULL_TEST_DIR'])
read=lambda n:load_image((d/n).read_bytes()).rgb
a,b,c=map(read,['photo.png','generated-fill.png','generated-outpaint.png'])
m=np.any(a!=b,axis=2)
assert b.shape==a.shape and m.any()
authorized=load_mask((d/'submitted-mask.png').read_bytes(),(a.shape[1],a.shape[0]),resize=True)
assert not m[~authorized].any()
h,w=a.shape[:2]
assert c.shape==(h,w+128,3)
assert np.array_equal(c[:,:w],a)
assert (c[:,w:]!=a[:,w-1:w]).any()
print(f'真实填充改变 {m.sum()} 个遮罩内像素；遮罩保护区零差异。真实扩图原区域零差异。')
PY
