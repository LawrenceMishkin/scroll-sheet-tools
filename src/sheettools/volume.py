"""Read boxes from a scan: a local or remote OME-Zarr (level 0 by default) or a .npy array.

Works with the public Vesuvius Challenge volumes, including the ones compressed
with vc-delta3d (the codec registers itself with zarr when it is installed).
"""
from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.parse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

AGENT = {"User-Agent": "scroll-sheet-tools"}


_open = threading.local()  # one kept-open connection per thread and server


def _get(url: str, head: dict) -> tuple[int, bytes]:
    u = urllib.parse.urlsplit(url)
    links = _open.__dict__.setdefault("links", {})
    link = links.pop((u.scheme, u.netloc), None)
    if link is None:
        link = (http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection)(u.netloc, timeout=60)
    try:
        link.request("GET", u.path + ("?" + u.query if u.query else ""), headers=head)
        r = link.getresponse()
        body = r.read()
    except BaseException:
        link.close()
        raise
    if not r.will_close:
        links[u.scheme, u.netloc] = link
    if r.status in (301, 302, 303, 307, 308) and r.getheader("Location"):
        return _get(urllib.parse.urljoin(url, r.getheader("Location")), head)
    return r.status, body


def fetch(url: str, span: tuple[int, int] | None = None, tries: int = 6) -> bytes | None:
    """GET, optionally a byte range. None if the object does not exist (an empty part of the scan)."""
    head = dict(AGENT)
    if span:
        head["Range"] = f"bytes={span[0]}-{span[1]}" if span[0] >= 0 else f"bytes={span[0]}"
    err: object = None
    for k in range(tries):
        try:
            status, body = _get(url, head)
            if status in (200, 206):
                return body
            if status in (403, 404):
                return None
            err = f"status {status}"
        except (OSError, http.client.HTTPException) as e:  # dropped or half-finished download
            err = e
        time.sleep(1.5 * k)
    raise OSError(f"could not read {url}: {err}")


class _RemoteSharded:
    """Zarr v3 array on a web server, one byte-range request per inner chunk (no whole-shard downloads).

    Chunks are kept in memory as they came (compressed), the last 400 MB of them.
    """

    KEEP = 400e6

    def __init__(self, url: str, threads: int):
        self._kept: OrderedDict = OrderedDict()
        self._size = 0
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(threads)
        self.url = url.rstrip("/")
        raw = fetch(self.url + "/zarr.json")
        if raw is None:
            raise FileNotFoundError(self.url + "/zarr.json")
        meta = json.loads(raw)
        self.shape = tuple(meta["shape"])
        self.dtype = np.dtype(meta["data_type"])
        self.outer = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
        sep = meta["chunk_key_encoding"].get("configuration", {}).get("separator", "/")
        self.key = lambda k: "c" + sep + sep.join(map(str, k)) if meta["chunk_key_encoding"]["name"] == "default" else sep.join(map(str, k))
        codec = meta["codecs"][0]
        if codec["name"] != "sharding_indexed" or codec["configuration"].get("index_location", "end") != "end":
            raise NotImplementedError("not a sharded zarr v3 array")
        self.inner = tuple(codec["configuration"]["chunk_shape"])
        self.inner_codecs = codec["configuration"]["codecs"]
        self.per = tuple(a // b for a, b in zip(self.outer, self.inner))
        self.threads = threads
        self._index: dict = {}
        self._probe = self._make_decoder()

    def _make_decoder(self):
        names = [c["name"] for c in self.inner_codecs]
        delta = [c for c in self.inner_codecs if "delta3d" in c["name"]]
        if delta:
            from vc_delta3d import _codec

            size = int(np.prod(self.inner)) * self.dtype.itemsize
            return lambda b: np.frombuffer(_codec.decompress(b, size), self.dtype).reshape(self.inner)
        raise NotImplementedError(f"codecs {names} have no direct reader here")

    def _shard(self, k):
        if k not in self._index:
            n = int(np.prod(self.per)) * 16 + 4
            raw = fetch(f"{self.url}/{self.key(k)}", (-n, 0))
            self._index[k] = None if raw is None else np.frombuffer(raw[:-4], "<u8").reshape(*self.per, 2)
        return self._index[k]

    def _raw(self, c):
        with self._lock:
            if c in self._kept:
                self._kept.move_to_end(c)
                return self._kept[c]
        k = tuple(a // b for a, b in zip(c, self.per))
        index = self._shard(k)
        if index is None:
            return None
        start, size = (int(v) for v in index[tuple(a % b for a, b in zip(c, self.per))])
        if start == 2**64 - 1:
            return None
        raw = fetch(f"{self.url}/{self.key(k)}", (start, start + size - 1))
        with self._lock:
            if raw is not None and c not in self._kept:
                self._kept[c] = raw
                self._size += len(raw)
                while self._size > self.KEEP:
                    self._size -= len(self._kept.popitem(last=False)[1])
        return raw

    def chunk(self, c):
        raw = self._raw(c)
        return None if raw is None else self._probe(raw)

    def __getitem__(self, box):
        lo = np.array([s.start for s in box])
        hi = np.array([s.stop for s in box])
        out = np.zeros(hi - lo, self.dtype)
        grid = [range(a // n, (b - 1) // n + 1) for a, b, n in zip(lo, hi, self.inner)]
        cells = [(z, y, x) for z in grid[0] for y in grid[1] for x in grid[2]]

        def put(c):
            q = self.chunk(c)
            if q is None:
                return
            a = np.array(c) * self.inner
            p, e = np.maximum(a, lo), np.minimum(a + self.inner, hi)
            out[tuple(slice(*v) for v in zip(p - lo, e - lo))] = q[tuple(slice(*v) for v in zip(p - a, e - a))]

        list(self._pool.map(self._shard, {tuple(a // b for a, b in zip(c, self.per)) for c in cells}))
        list(self._pool.map(put, cells))
        return out


class Volume:
    """box(lo, hi) returns voxels [z, y, x]; anything outside the scan is 0."""

    def __init__(self, source, level: int = 0, threads: int = 16):
        if isinstance(source, np.ndarray):
            self.a = source
        elif str(source).endswith(".npy"):
            self.a = np.load(source, mmap_mode="r")
        else:
            self.a = self._zarr(str(source).rstrip("/"), level, threads)
        self.shape = tuple(self.a.shape)
        self.dtype = np.dtype(self.a.dtype)

    @staticmethod
    def _zarr(source: str, level: int, threads: int):
        import zarr

        if source.startswith("s3://"):
            bucket, _, key = source[5:].partition("/")
            source = f"https://{bucket}.s3.amazonaws.com/{key}"
        if source.startswith(("http://", "https://")):
            errors = []
            for u in (f"{source}/{level}", source):
                try:
                    return _RemoteSharded(u, threads)
                except (FileNotFoundError, NotImplementedError, KeyError) as e:
                    errors.append(f"{u}: {e}")
            raise OSError("cannot read this remote volume directly; use the '...vcd3d.zarr' version or a local copy.\n" + "\n".join(errors))
        try:
            import vc_delta3d.zarr3  # noqa: F401  registers the codec
        except ImportError:
            pass
        node = zarr.open(source, mode="r")
        return node if hasattr(node, "shape") else node[str(level)]

    def box(self, lo, hi) -> np.ndarray:
        lo, hi = np.asarray(lo, int), np.asarray(hi, int)
        out = np.zeros(hi - lo, self.dtype)
        a, b = np.maximum(lo, 0), np.minimum(hi, self.shape)
        if (a < b).all():
            out[tuple(slice(*v) for v in zip(a - lo, b - lo))] = self.a[tuple(slice(int(p), int(q)) for p, q in zip(a, b))]
        return out
