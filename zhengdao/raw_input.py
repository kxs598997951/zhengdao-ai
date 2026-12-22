"""Optional LibRaw decoding. Original files are never rewritten."""
from pathlib import Path

RAW_SUFFIXES = frozenset({".cr3", ".cr2", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2"})


def decode_raw(path, *, decoder=None):
    from .core import Frame, SRGB, check_size
    import numpy as np
    if decoder is None:
        try:
            import rawpy as decoder
        except ImportError as exc:
            raise ValueError("RAW 解码组件未安装；请使用 --raw-support 启动准备环境。") from exc
    try:
        with decoder.imread(str(Path(path))) as raw:
            check_size(raw.sizes.width, raw.sizes.height)
            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True,
                                  output_color=decoder.ColorSpace.sRGB,
                                  output_bps=8, half_size=False)
    except Exception as exc:
        raise ValueError("RAW 解码失败："+str(exc)) from exc
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("RAW 解码结果不是 8 位 RGB。")
    check_size(rgb.shape[1], rgb.shape[0])
    return Frame(rgb, SRGB.tobytes())
