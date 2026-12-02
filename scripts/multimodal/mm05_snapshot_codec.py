"""Standard lossless Zstandard frames for incremental native checkpoints on the D54 volume."""
import ctypes as ct
from ctypes.util import find_library
from functools import lru_cache


@lru_cache(maxsize=1)
def library():
    name=find_library("zstd")
    if not name:return None
    lib=ct.CDLL(name)
    lib.ZSTD_compressBound.argtypes=[ct.c_size_t];lib.ZSTD_compressBound.restype=ct.c_size_t
    lib.ZSTD_compress.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int];lib.ZSTD_compress.restype=ct.c_size_t
    lib.ZSTD_decompress.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t];lib.ZSTD_decompress.restype=ct.c_size_t
    lib.ZSTD_getFrameContentSize.argtypes=[ct.c_void_p,ct.c_size_t];lib.ZSTD_getFrameContentSize.restype=ct.c_uint64
    lib.ZSTD_isError.argtypes=[ct.c_size_t];lib.ZSTD_isError.restype=ct.c_uint
    lib.ZSTD_getErrorName.argtypes=[ct.c_size_t];lib.ZSTD_getErrorName.restype=ct.c_char_p
    return lib


def checked(lib,n):
    if lib.ZSTD_isError(n):raise ValueError(lib.ZSTD_getErrorName(n).decode())
    return n


def compress(data):
    lib=library()
    if lib is None:raise RuntimeError("libzstd is required to write compressed checkpoints")
    size=lib.ZSTD_compressBound(len(data));out=ct.create_string_buffer(size)
    n=checked(lib,lib.ZSTD_compress(out,size,data,len(data),1))
    return out[:n]


def decompress(data):
    lib=library()
    if lib is None:raise RuntimeError("Install libzstd to restore .pkl.zst native checkpoints")
    size=lib.ZSTD_getFrameContentSize(data,len(data))
    if size>=2**64-2:raise ValueError("Invalid or unknown Zstandard content size")
    out=ct.create_string_buffer(size)
    n=checked(lib,lib.ZSTD_decompress(out,size,data,len(data)))
    if n!=size:raise ValueError("Incomplete Zstandard checkpoint")
    return out.raw


def delta_path(directory,lane):
    suffix=".pkl.zst" if library() is not None else ".pkl"
    return directory/f"native-{lane}{suffix}"
