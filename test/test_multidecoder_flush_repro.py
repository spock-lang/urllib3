"""
Regression tests for MultiDecoder.flush() and MultiDecoder.decompress(..., max_length=0).

1. MultiDecoder.flush() only flushed self._decoders[0] and never flushed outer
   decoders (self._decoders[1:]) or fed their flushed output downstream.
   - A valid chained stream whose outer raw-deflate decoder holds trailing bytes
     until flush() fails with DecodeError when read via read1(1).
   - A truncated outer zstd frame in a chained encoding (e.g. "gzip, zstd")
     silently succeeds instead of raising DecodeError("Zstandard data is incomplete").
2. MultiDecoder.decompress(data, max_length=0) treated 0 like -1 (unbounded
   decompression) instead of buffering data and returning b"" like all other
   ContentDecoder implementations.
"""
from __future__ import annotations

import gzip
import io
import zlib

import pytest

from urllib3.exceptions import DecodeError
from urllib3.response import HAS_ZSTD, HTTPResponse, _get_decoder

if HAS_ZSTD:
    try:
        from compression import zstd  # type: ignore[import-not-found]
    except ImportError:
        from backports import zstd  # type: ignore[no-redef]


def _raw_deflate(data: bytes) -> bytes:
    co = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    return co.compress(data) + co.flush()


@pytest.mark.skipif(not HAS_ZSTD, reason="zstd support required")
def test_multidecoder_flush_propagates_outer_deflate_bytes_to_inner_zstd() -> None:
    inner = zstd.compress(b"") + zstd.compress(b"")
    outer = _raw_deflate(_raw_deflate(inner))
    resp = HTTPResponse(
        io.BytesIO(outer),
        headers={"Content-Encoding": "zstd, deflate, deflate"},
        preload_content=False,
    )
    chunks = list(iter(lambda: resp.read1(1), b""))
    assert b"".join(chunks) == b""


@pytest.mark.skipif(not HAS_ZSTD, reason="zstd support required")
def test_multidecoder_flush_detects_truncated_outer_zstd() -> None:
    inner = gzip.compress(b"hello world" * 100)
    full = zstd.compress(inner)
    truncated = full[:-5]
    with pytest.raises(DecodeError, match="Zstandard data is incomplete"):
        HTTPResponse(
            io.BytesIO(truncated),
            headers={"Content-Encoding": "gzip, zstd"},
        )


def test_multidecoder_flush_flushes_outer_decoders_into_inner() -> None:
    # Pure stdlib test: outer decoder emits remaining bytes only on flush();
    # MultiDecoder.flush() must pipe them through inner decoders.
    class BufferingOuterDecoder:
        def __init__(self, deferred: bytes) -> None:
            self._deferred = deferred
            self.flushed = False

        def decompress(self, data: bytes, max_length: int = -1) -> bytes:
            return b""

        @property
        def has_unconsumed_tail(self) -> bool:
            return False

        def flush(self) -> bytes:
            self.flushed = True
            return self._deferred

    decoder = _get_decoder("gzip, deflate")
    outer = BufferingOuterDecoder(gzip.compress(b"flushed payload"))
    decoder._decoders[1] = outer  # type: ignore[attr-defined]
    assert decoder.flush() == b"flushed payload"
    assert outer.flushed


def test_multidecoder_max_length_zero_buffers_without_decompressing() -> None:
    payload = b"A" * 4096
    encoded = gzip.compress(gzip.compress(payload))
    decoder = _get_decoder("gzip, gzip")
    assert decoder.decompress(encoded, max_length=0) == b""
    assert decoder.has_unconsumed_tail
    assert decoder.decompress(b"") + decoder.flush() == payload
