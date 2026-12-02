from __future__ import annotations

import gzip
import io
import sys

if sys.version_info >= (3, 14):
    from compression import zstd as _zstd
else:
    from backports import zstd as _zstd


def _zstd_compress(data: bytes) -> bytes:
    return _zstd.compress(data, level=1)


def _zstd_decompress(data: bytes) -> bytes:
    return _zstd.decompress(data)


_GZIP_MAGIC = b"\x1f\x8b"
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def compress_bytes(data: bytes) -> bytes:
    return _zstd_compress(data)


def decompress_bytes(data: bytes) -> bytes:
    if data[:4] == _ZSTD_MAGIC:
        return _zstd_decompress(data)
    if data[:2] == _GZIP_MAGIC:
        return gzip.decompress(data)
    return data


def decompressed_prefix(data: bytes, size: int) -> bytes:
    """First ``size`` bytes of the decompressed ``data`` without decompressing the rest."""
    if data[:4] == _ZSTD_MAGIC:
        return _zstd.ZstdDecompressor().decompress(data, max_length=size)[:size]
    if data[:2] == _GZIP_MAGIC:
        return gzip.GzipFile(fileobj=io.BytesIO(data)).read(size)
    return data[:size]


def decode_text_bytes(data: bytes, *, encoding: str = "utf-8") -> str:
    return decompress_bytes(data).decode(encoding)
