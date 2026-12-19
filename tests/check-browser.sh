#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${ZD_TEST_LAMA:?请指定真实 LaMa 权重的绝对路径}"
ZD_PYTHON="${ZD_PYTHON:-.venv/bin/python}"
ZD_URL=http://127.0.0.1:18965/
d="$(mktemp -d)"
pid=""
cleanup() {
    if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || :; fi
    rm -rf "$d"
}
trap cleanup EXIT
export ZD_URL ZD_BROWSER_INPUT="$d/input.png" ZD_BROWSER_RESULT="$d/result.png" ZD_BROWSER_EXTENDED="$d/ext.png"
"$ZD_PYTHON" - <<'PY'
import sys,os
from pathlib import Path
sys.path.insert(0,'tests')
from test_pipeline import scene
from zhengdao.core import png
a,_,_=scene()
Path(os.environ['ZD_BROWSER_INPUT']).write_bytes(png(a))
PY
"$ZD_PYTHON" -m zhengdao.app serve --port 18965 --lama "$ZD_TEST_LAMA" >"$d/server.log" 2>&1 &
pid=$!
for i in $(seq 1 20); do
    if curl -fsS "${ZD_URL}api/status" >/dev/null 2>&1; then break; fi
    sleep 1
done
kill -0 "$pid"
node tests/browser.cjs
"$ZD_PYTHON" - <<'PY'
from pathlib import Path
import os,sys,numpy as np
sys.path.insert(0,'tests')
from test_pipeline import scene
from zhengdao.core import load_image
a,_,_=scene()
result=load_image(Path(os.environ['ZD_BROWSER_RESULT']).read_bytes()).rgb
expanded=load_image(Path(os.environ['ZD_BROWSER_EXTENDED']).read_bytes()).rgb
d=np.any(a!=result,axis=2)
assert d.any()
assert not d[:88].any() and not d[178:].any() and not d[:,:162].any() and not d[:,254:].any()
assert expanded.shape==(260,480,3) and np.array_equal(expanded[:,:400],a)
print(f'浏览器下载复核：{d.sum()} 像素改变（均在框内）；扩图原图区域零差异')
PY
