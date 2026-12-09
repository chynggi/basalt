"""checkpoint.mxfp8_matrix on the GPU (mxfp8_cuda.cu), bit-identical to it. `rows_bf16` returns None when the library is
not built or no GPU answers, and the caller rounds on the CPU instead. Build: see the header of mxfp8_cuda.cu."""
from __future__ import annotations

import ctypes
import pathlib

import numpy as np

_LIB = None
_TRIED = False


def _load():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    here = pathlib.Path(__file__).resolve().parent
    for name in ("libmxfp8_cuda.so", "mxfp8_cuda.dll"):
        path = here / name
        if not path.is_file():
            continue
        try:
            import checkpoint_qwen35 as Q
            lib = ctypes.CDLL(str(path))
            lib.mxfp8_init.argtypes = [ctypes.c_void_p]
            lib.mxfp8_rows.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
            e4 = np.ascontiguousarray(Q.E4M3[:127], dtype=np.float32)
            if lib.mxfp8_init(e4.ctypes.data) == 0:
                _LIB = lib
            break
        except OSError:
            pass
    return _LIB


def rows_bf16(u16: np.ndarray, rows: int, cols: int) -> bytes | None:
    """BF16 bits [rows, cols] -> MXFP8 blocks (type 46), or None without the GPU path."""
    lib = _load()
    if lib is None:
        return None
    u16 = np.ascontiguousarray(u16, dtype="<u2")
    out = np.empty(rows * cols * 132 // 128, np.uint8)
    if lib.mxfp8_rows(u16.ctypes.data, rows, cols, out.ctypes.data) != 0:
        return None
    return out.tobytes()
