from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from xfc_core.converter import Progress
from xfc_format_raster import Frame, Raster

from xfc_conv_pillow import plugin

SAMPLES = Path(__file__).parent / "samples"


def roundtrip(
    sample: str, target: str, tmp_path: Path, **options: object
) -> tuple[Path, list[str]]:
    r = plugin.decode(SAMPLES / sample, Progress())
    ext = {"image/jpeg": "jpg"}.get(target, target.split("/")[1])
    out = tmp_path / f"out.{ext}"
    warnings = plugin.encode(r, target, out, options, Progress())
    return out, warnings


def test_decode_rgba_png() -> None:
    r = plugin.decode(SAMPLES / "rgba.png", Progress())
    assert (r.width, r.height, r.mode, r.bit_depth) == (16, 12, "RGBA", 8)
    assert len(r.frames) == 1 and r.frame_size == 16 * 12 * 4


def test_decode_animated_gif() -> None:
    r = plugin.decode(SAMPLES / "anim.gif", Progress())
    assert len(r.frames) == 3 and r.loop == 0
    assert [f.duration_ms for f in r.frames] == [100, 200, 300]


@pytest.mark.parametrize("target", sorted(plugin.PIL_FORMATS))
def test_every_target(target: str, tmp_path: Path) -> None:
    out, _ = roundtrip("rgba.png", target, tmp_path)
    with Image.open(out) as img:
        assert img.format == plugin.PIL_FORMATS[target] and img.size == (16, 12)


def test_animation_kept_in_webp(tmp_path: Path) -> None:
    out, warnings = roundtrip("anim.gif", "image/webp", tmp_path)
    with Image.open(out) as img:
        assert img.n_frames == 3
    assert warnings == []


def test_animation_dropped_in_jpeg(tmp_path: Path) -> None:
    _, warnings = roundtrip("anim.gif", "image/jpeg", tmp_path)
    assert any("first of 3 frames" in w for w in warnings)


def test_alpha_dropped_in_jpeg(tmp_path: Path) -> None:
    out, warnings = roundtrip("rgba.png", "image/jpeg", tmp_path)
    assert any("alpha" in w for w in warnings)
    with Image.open(out) as img:
        assert img.mode == "RGB"


def test_quality_option(tmp_path: Path) -> None:
    big = Image.effect_noise((64, 64), 60).convert("RGB")
    src = tmp_path / "noise.png"
    big.save(src)
    r = plugin.decode(src, Progress())
    hi, lo = tmp_path / "hi.jpg", tmp_path / "lo.jpg"
    plugin.encode(r, "image/jpeg", hi, {"quality": 95}, Progress())
    plugin.encode(r, "image/jpeg", lo, {"quality": 10}, Progress())
    assert lo.stat().st_size < hi.stat().st_size


def test_lossless_webp(tmp_path: Path) -> None:
    out, _ = roundtrip("rgba.png", "image/webp", tmp_path, lossless=True)
    with Image.open(SAMPLES / "rgba.png") as a, Image.open(out) as b:
        assert a.convert("RGBA").tobytes() == b.convert("RGBA").tobytes()


def test_sixteen_bit(tmp_path: Path) -> None:
    data = b"".join(v.to_bytes(2, "little") for v in (0, 1000, 40000, 65535))
    r = Raster.single(2, 2, "L", data, bit_depth=16)
    out = tmp_path / "g16.png"
    plugin.encode(r, "image/png", out, {}, Progress())
    back = plugin.decode(out, Progress())
    assert back.bit_depth == 16 and bytes(back.frames[0].data) == data
    jpg = tmp_path / "g16.jpg"
    warnings = plugin.encode(r, "image/jpeg", jpg, {}, Progress())
    assert any("8-bit" in w for w in warnings)


def test_metadata_kept(tmp_path: Path) -> None:
    img = Image.new("RGB", (4, 4), "white")
    exif = Image.Exif()
    exif[0x010E] = "description"
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif.tobytes(), dpi=(300, 300))
    src = tmp_path / "meta.jpg"
    src.write_bytes(buf.getvalue())
    r = plugin.decode(src, Progress())
    assert r.exif and r.dpi == (300.0, 300.0)
    out = tmp_path / "meta.png"
    plugin.encode(r, "image/png", out, {}, Progress())
    with Image.open(out) as back:
        assert back.getexif().get(0x010E) == "description"


def test_cmyk_to_png(tmp_path: Path) -> None:
    r = Raster(2, 1, "CMYK", [Frame(bytes(8))])
    out = tmp_path / "c.png"
    plugin.encode(r, "image/png", out, {}, Progress())
    with Image.open(out) as img:
        assert img.mode == "RGB"


def test_probe() -> None:
    ctx = SimpleNamespace(manifest=SimpleNamespace(conversions=[]))
    assert plugin.PillowConverter(ctx).probe().ok  # type: ignore[arg-type]


def test_size_limit(tmp_path: Path) -> None:
    big = tmp_path / "big.png"
    Image.new("L", (2000, 1000)).save(big)  # 2 megapixels
    with pytest.raises(plugin.ImageTooLarge, match="max_megapixels 3"):
        plugin.decode(big, Progress(), max_pixels=1_000_000)
    assert plugin.decode(big, Progress(), max_pixels=None).width == 2000
    assert plugin.decode(big, Progress(), max_pixels=2_000_000).height == 1000


def test_larger_than_pillow_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Pillow refuses images over 2 × MAX_IMAGE_PIXELS; the module's limit replaces that check
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    small = tmp_path / "small.png"
    Image.new("RGB", (100, 100)).save(small)
    assert plugin.decode(small, Progress()).width == 100


def test_limit_from_config() -> None:
    def conv(config: dict) -> plugin.PillowConverter:
        return plugin.PillowConverter(SimpleNamespace(config=config))  # type: ignore[arg-type]

    assert conv({}).max_pixels() == plugin.DEFAULT_MAX_MEGAPIXELS * 1_000_000
    assert conv({"max_megapixels": 5}).max_pixels() == 5_000_000
    assert conv({"max_megapixels": 0}).max_pixels() is None


# ---- regression tests ---------------------------------------------------------------------


def test_total_frame_pixels_limited(tmp_path: Path) -> None:
    frames = [Image.new("RGB", (100, 100), (i * 40, 0, 0)) for i in range(5)]
    src = tmp_path / "many.gif"
    frames[0].save(src, save_all=True, append_images=frames[1:], duration=50)
    # one frame (0.01 MP) is below the limit, all five (0.05 MP) are not
    with pytest.raises(plugin.ImageTooLarge, match="5 frames"):
        plugin.decode(src, Progress(), max_pixels=30_000)
    assert len(plugin.decode(src, Progress(), max_pixels=50_000).frames) == 5
    assert len(plugin.decode(src, Progress(), max_pixels=None).frames) == 5


def test_tiff_pages_of_other_size_warned(tmp_path: Path) -> None:
    src = tmp_path / "pages.tif"
    a, b = Image.new("RGB", (4, 4)), Image.new("RGB", (8, 8))
    a.save(src, save_all=True, append_images=[a, b, a])
    warnings: list[str] = []
    r = plugin.decode(src, Progress(), warnings=warnings)
    assert len(r.frames) == 2
    assert any("2 pages of a different size dropped" in w for w in warnings)


def test_tiff_pages_of_other_mode_converted(tmp_path: Path) -> None:
    src = tmp_path / "modes.tif"
    g16 = Image.new("I;16", (2, 2), 1000)
    rgb = Image.new("RGB", (2, 2), (255, 255, 255))
    g16.save(src, save_all=True, append_images=[rgb])
    r = plugin.decode(src, Progress())
    assert (r.mode, r.bit_depth, len(r.frames)) == ("L", 16, 2)
    assert bytes(r.frames[1].data) == (65535).to_bytes(2, "little") * 4

    src2 = tmp_path / "modes2.tif"
    rgb.save(src2, save_all=True, append_images=[g16, Image.new("L", (2, 2), 7)])
    r2 = plugin.decode(src2, Progress())
    assert (r2.mode, r2.bit_depth, len(r2.frames)) == ("RGB", 8, 3)
    assert bytes(r2.frames[1].data) == bytes([3]) * 12  # 1000 / 256
    assert bytes(r2.frames[2].data) == bytes([7]) * 12


def test_float_tiff_scaled(tmp_path: Path) -> None:
    img = Image.new("F", (3, 1))
    img.putpixel((0, 0), 0.0)
    img.putpixel((1, 0), 0.5)
    img.putpixel((2, 0), 1.0)
    src = tmp_path / "f.tif"
    img.save(src)
    r = plugin.decode(src, Progress())
    values = [int.from_bytes(bytes(r.frames[0].data)[i : i + 2], "little") for i in (0, 2, 4)]
    assert (r.bit_depth, values) == (16, [0, 32768, 65535])

    big = Image.new("F", (2, 1))
    big.putpixel((0, 0), 300.0)
    big.putpixel((1, 0), 1e6)
    src2 = tmp_path / "f2.tif"
    big.save(src2)
    data = bytes(plugin.decode(src2, Progress()).frames[0].data)
    assert [int.from_bytes(data[i : i + 2], "little") for i in (0, 2)] == [300, 65535]
