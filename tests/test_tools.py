"""Offline tests on made-up data: no download, about 40 seconds."""
import json

import numpy as np
import pytest
import scipy.ndimage as nd

from sheettools import carry, cli, flatten, marks, patches, render, side, slide, tifxyz
from sheettools.volume import Volume


def bent_sheet(rows=43, cols=43, radius=900.0, step=20.0):
    """Part of a cylinder round the z axis; the front (rows down, columns right) looks towards the axis or away."""
    a = (np.arange(cols) - cols / 2) * step / radius
    z = 100 + np.arange(rows) * step
    s = np.stack([np.broadcast_to(1000 + radius * np.sin(a), (rows, cols)), np.broadcast_to(1000 + radius * np.cos(a), (rows, cols)), np.broadcast_to(z[:, None], (rows, cols))], -1)
    return s.copy()


def test_tifxyz_round_trip(tmp_path):
    s = bent_sheet(8, 9)
    s[2, 3] = -1
    tifxyz.write(tmp_path / "a.tifxyz", s)
    t, step = tifxyz.read(tmp_path / "a.tifxyz")
    assert step == pytest.approx(20)
    assert np.allclose(s, t, atol=1e-3)
    assert not tifxyz.valid(t)[2, 3]
    assert json.loads((tmp_path / "a.tifxyz" / "meta.json").read_text())["scale"] == [0.05, 0.05]


def test_volume_outside_is_zero():
    v = Volume(np.full((10, 10, 10), 7, np.uint8))
    b = v.box((-2, 0, 0), (3, 4, 12))
    assert b.shape == (5, 4, 12) and b[:2].max() == 0 and b[2:, :, :10].min() == 7 and b[..., 10:].max() == 0


def test_local_zarr(tmp_path):
    import zarr

    a = np.random.default_rng(0).integers(0, 255, (20, 21, 22), np.uint8)
    g = zarr.open_group(str(tmp_path / "v.zarr"), mode="w")
    g.create_array("0", data=a, chunks=(8, 8, 8))
    assert np.array_equal(Volume(tmp_path / "v.zarr").box((3, 4, 5), (15, 16, 17)), a[3:15, 4:16, 5:17])


@pytest.fixture
def server(tmp_path):
    """A web server on this computer that answers byte ranges, like the open-data bucket does."""
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        asked: list = []
        drop = 0  # that many answers are broken off half way

        def do_GET(self):
            self.asked.append(self.path)
            f = tmp_path / self.path.lstrip("/")
            body, status = (f.read_bytes(), 200) if f.is_file() else (b"", 404)
            if "Range" in self.headers and status == 200:
                a, b = self.headers["Range"].removeprefix("bytes=").rsplit("-", 1)
                body, status = body[int(a) : int(b) + 1] if a else body[-int(b) :], 206
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if Handler.drop and body:
                Handler.drop -= 1
                self.wfile.write(body[: len(body) // 2])
                self.close_connection = True
                return
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    Handler.asked = []
    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{web.server_port}", Handler
    web.shutdown()
    web.server_close()


def test_download_is_tried_again_after_a_dropped_connection(server, tmp_path, monkeypatch):
    from sheettools import volume

    url, handler = server
    monkeypatch.setattr(volume.time, "sleep", lambda _: None)
    (tmp_path / "a").write_bytes(b"0123456789")
    handler.drop = 2
    assert volume.fetch(url + "/a") == b"0123456789" and len(handler.asked) == 3
    assert volume.fetch(url + "/a", (2, 4)) == b"234" and volume.fetch(url + "/a", (-3, 0)) == b"789"
    assert volume.fetch(url + "/missing") is None


def test_remote_scan_is_read_in_pieces_and_kept(server, tmp_path):
    import zarr
    from vc_delta3d.zarr3 import Delta3DCodec

    url, handler = server
    a = nd.gaussian_filter(np.random.default_rng(0).normal(120, 300, (64, 128, 128)), 3).clip(0, 255).astype(np.uint8)
    a[:, :64, :64] = 0  # an empty part, not stored
    zarr.create_array(str(tmp_path / "v.zarr" / "0"), shape=a.shape, dtype="uint8", shards=(64, 64, 64), chunks=(32, 32, 32),
                      serializer=zarr.codecs.BytesCodec(), compressors=Delta3DCodec(), fill_value=0)[:] = a
    stored = zarr.open_array(str(tmp_path / "v.zarr" / "0"), mode="r")[:]
    v = Volume(url + "/v.zarr")
    lo, hi = (5, 40, 50), (60, 120, 128)
    want = stored[5:60, 40:120, 50:128]
    assert np.array_equal(v.box(lo, hi), want) and np.abs(want.astype(int) - a[5:60, 40:120, 50:128]).max() < 30
    n = len(handler.asked)
    assert np.array_equal(v.box(lo, hi), want) and len(handler.asked) == n  # nothing downloaded twice


def test_front_faces_the_viewer():
    y, x = np.mgrid[:5, :5] * 20.0
    n = render.normals(np.stack([x, y, np.full_like(x, 50)], -1))
    assert np.allclose(n[2, 2], [0, 0, -1])  # x right, y down: z runs away from the viewer


def fibre_volume():
    """A sheet at y = 60 with level ridges on its low-y face and upright ridges on its high-y face."""
    rng = np.random.default_rng(1)
    z, y, x = 900, 120, 900
    v = np.full((z, y, x), 20, np.float32)
    level = nd.gaussian_filter(rng.normal(size=(z, x)), (2, 40))
    upright = nd.gaussian_filter(rng.normal(size=(z, x)), (40, 2))
    for tex, ys in ((level, range(54, 60)), (upright, range(60, 66))):
        for k in ys:
            v[:, k] = 150 + 25 * tex / tex.std()
    return nd.gaussian_filter(v, (0, 0.7, 0)).clip(0, 255).astype(np.uint8)


def test_side_finds_level_fibres_and_flips():
    v = Volume(fibre_volume())
    r, c = np.mgrid[:43, :43] * 20.0
    s = np.stack([20 + c, np.full_like(c, 59.5), 20 + r], -1)
    n = render.normals(s, 0)[5, 5]
    level_is_front = n[1] < 0  # level ridges lie on the low-y face
    a = side.test_sheet(s, 20.0, v, 1)
    b = side.test_sheet(s[:, ::-1], 20.0, v, 1)
    assert a[0].clear and b[0].clear
    assert side.verdict(a) == ("front" if level_is_front else "back")
    assert {side.verdict(a), side.verdict(b)} == {"front", "back"}


def test_carry_follows_a_leaning_sheet():
    z, y, x = np.mgrid[:260, :240, :400].astype(np.float32)
    centre = 100 + 0.25 * (z - 100) + 12 * np.sin(x / 60)
    v = sum(np.exp(-((y - centre - o) ** 2) / 8) * h for o, h in ((0, 200), (26, 120), (-24, 150)))
    xs = np.arange(40, 360, 5.0)
    zs, p, q = carry.carry(Volume(v.clip(0, 255).astype(np.uint8)), np.c_[xs, 100 + 12 * np.sin(xs / 60)], 100, up=80, down=120)
    assert zs[0] == 20 and zs[-1] == 220
    for k in (0, -1):
        off = p[k][:, 1] - (100 + 0.25 * (zs[k] - 100) + 12 * np.sin(p[k][:, 0] / 60))
        assert np.percentile(np.abs(off), 90) < 3
    s = carry.as_sheet(zs, p)
    assert s.shape[2] == 3 and s[0, 0, 2] == 20 and s[1, 0, 2] == 40


def test_flatten_restores_lengths():
    s = bent_sheet(30, 40)
    squeezed = s[:, np.unique((np.linspace(0, 1, 34) ** 1.4 * 39).astype(int))]
    flat, info = flatten.flatten(squeezed)
    assert info["after"][0] > 0.95 and info["after"][2] < 1.05
    assert info["after"][2] - info["after"][0] < info["before"][2] - info["before"][0]


def test_marks_finds_a_stroke_but_not_a_blob():
    ink = np.zeros((400, 700), np.float32)
    ink[150:230, 150:166] = 1  # upright stroke: 3 x 0.6 mm
    ink[150:166, 150:200] = 1
    ink[150:230, 450:530] = 1  # square blob: 3 x 3 mm
    found = marks.find([ink], np.ones(ink.shape, bool), marks.PIXEL)
    assert len(found) == 1 and abs(found[0].column - 175) < 6


def test_patch_is_square_to_the_sheet():
    v = np.zeros((90, 90, 90), np.uint8)
    v[:, 45] = 200
    p = patches.cut(Volume(v), [45, 45, 45], [0, 1, 0], size=32, depth=9)
    assert p.shape == (9, 32, 32) and p[4].min() == 200 and p[:4].max() == 0
    down, right, n = patches.frame([0.3, 0.9, 0.2])
    assert np.allclose(np.cross(down, right), n) and down[2] > 0.9


def test_patches_follow_a_bent_sheet():
    """A bright bent sheet stays in the middle layer all over the patch; a flat cut loses it."""
    s = bent_sheet(21, 21, radius=700.0)
    lo = np.floor(s.reshape(-1, 3).min(0)).astype(int) - 40
    s = s - lo
    x, y, z = (int(v) + 41 for v in s.reshape(-1, 3).max(0))
    yy, xx = np.mgrid[:y, :x]
    r = np.hypot(xx + lo[0] - 1000, yy + lo[1] - 1000)
    vol = Volume(np.broadcast_to((200 * np.exp(-((r - 700) ** 2) / 8)).astype(np.uint8), (z, y, x)))
    n = render.normals(render.upsample(s.astype(np.float32), 20)[0])[200, 200]
    for sign in (1, -1):
        stack, mask = patches.cut_along(vol, s, sign * n, 384, 17)
        assert stack.shape == (17, 384, 384) and mask.all()
        assert (stack.argmax(0) == 8).mean() > 0.97
    flat = patches.cut(vol, s[10, 10], n, 384, 17)
    assert (flat.argmax(0) == 8).mean() < 0.5


def test_patch_shows_the_marked_face():
    """Layer order runs out of the marked face and the picture is not mirrored."""
    z, y, x = np.meshgrid(np.arange(21) * 20.0 + 30, [60.0], np.arange(21) * 20.0 + 30, indexing="ij")
    s = np.stack([x, y, z], -1)[:, 0]
    v = np.broadcast_to(np.arange(120, dtype=np.uint8)[None, :, None], (460, 120, 460)).copy()
    v[:, :, 330:340] = 200
    front = render.normals(render.upsample(s.astype(np.float32), 20)[0])[200, 200]
    a, _ = patches.cut_along(Volume(v), s, front, 385, 17)
    b, _ = patches.cut_along(Volume(v), s, -front, 385, 17)
    assert np.array_equal(a[:, :, ::-1][::-1], b)
    assert (a[0, 0, 0] < a[-1, 0, 0]) == (front[1] > 0)


@pytest.fixture(scope="module")
def layered():
    """A stack of bent papyrus-like layers, 18 voxels apart, and a sheet that starts on one and slides over two of them."""
    rng = np.random.default_rng(3)
    z, y, x = np.mgrid[:300, :420, :1000].astype(np.float32)
    r = np.hypot(x - 500, y + 1200)
    vol = 110 + 60 * np.cos(2 * np.pi * (r - 1400) / 18) + nd.gaussian_filter(rng.normal(0, 60, r.shape).astype(np.float32), 1)
    a = np.linspace(-450, 450, 46) / 1400
    good = np.stack([np.broadcast_to(v, (14, 46)) for v in (500 + 1400 * np.sin(a), -1200 + 1400 * np.cos(a))] + [np.broadcast_to(20 + 20.0 * np.arange(14)[:, None], (14, 46))], -1)
    n = render.normals(good, 0)
    return Volume(vol.clip(0, 255).astype(np.uint8)), good, good + np.linspace(0, 36, 46)[None, :, None] * n, n


def test_slide_is_quiet_on_a_good_sheet_and_finds_a_slide(layered):
    vol, good, slid, _ = layered
    trusted = np.zeros((14, 46), bool)
    trusted[:, :10] = True
    trusted = slide.block_mask(trusted, 20.0)
    assert np.nanmax(np.abs(slide.away(slide.measure(good, 20.0, vol), trusted))) < 3
    h = slide.away(slide.measure(slid, 20.0, vol), trusted)
    assert np.nanmedian(h[:, -1]) < -15


def test_follow_puts_the_sheet_back(layered):
    vol, good, slid, n = layered
    first = np.zeros((14, 46), bool)
    first[:, :8] = True
    fixed, _, left = slide.follow(slid, 20.0, vol, slide.block_mask(first, 20.0))
    off = np.abs(((fixed - good) * n).sum(-1))
    assert np.median(off[:, -8:]) < 8 and np.nanmax(np.abs(left)) < 4


def test_slide_command(layered, tmp_path, capsys):
    vol, good, slid, _ = layered
    np.save(tmp_path / "scan.npy", vol.a)
    tifxyz.write(tmp_path / "s.tifxyz", slid)
    cli.main(["slide", str(tmp_path / "s.tifxyz"), "--volume", str(tmp_path / "scan.npy"), "--trusted", "0", "14", "0", "8", "--rounds", "1", "--out", str(tmp_path / "f.tifxyz")])
    assert "of the blocks are more than 12 voxels off" in capsys.readouterr().out and (tmp_path / "f.tifxyz" / "x.tif").exists()
