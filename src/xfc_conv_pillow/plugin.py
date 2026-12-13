"""Pillow decoder (file → xfc/raster) and encoder (xfc/raster → file).

Pillow-to-Pillow conversions run both steps in one worker; the raster is passed in memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageSequence, features
from xfc_core.converter import Availability, Converter, Job, Progress, Result
from xfc_format_raster import Frame, Raster

# format id -> Pillow format name
PIL_FORMATS = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/webp": "WEBP",
    "image/gif": "GIF",
    "image/bmp": "BMP",
    "image/tiff": "TIFF",
}
# Largest image decoded by default, in megapixels (config ``max_megapixels``; 0 = no limit).
# Pillow's own guard (Image.MAX_IMAGE_PIXELS, ~89 MP warning, ~179 MP error) is replaced by this
# check, which names the setting to change. 1000 MP of RGBA is ~4 GB of memory.
DEFAULT_MAX_MEGAPIXELS = 1000

ANIMATED = {"image/png", "image/webp", "image/gif", "image/tiff"}  # can hold several frames
ALPHA_OK = {"image/png", "image/webp", "image/gif", "image/bmp", "image/tiff"}


class PillowConverter(Converter):
    def max_pixels(self) -> int | None:
        mp = self.ctx.config.get("max_megapixels", DEFAULT_MAX_MEGAPIXELS)
        return int(mp * 1_000_000) if mp else None

    def probe(self) -> Availability:
        # WebP support is optional in Pillow builds
        if features.check("webp"):
            return Availability()
        disabled = tuple(
            (s, t)
            for c in self.ctx.manifest.conversions
            for s in c.sources
            for t in c.targets
            if "image/webp" in (s, t)
        )
        return Availability(disabled=disabled)

    def convert(self, job: Job, progress: Progress) -> Result:
        if job.target == "xfc/raster":
            warnings: list[str] = []
            raster = decode(job.input_path, progress, self.max_pixels(), warnings)
            return Result(object=raster, warnings=warnings)
        if job.source == "xfc/raster":
            warnings = encode(job.input, job.target, job.output, job.options, progress)
            return Result(warnings=warnings)
        raise ValueError(f"unsupported step {job.source} → {job.target}")


# ---- decoding -------------------------------------------------------------------------------


def _to_raster_mode(img: Image.Image) -> tuple[Image.Image, str, int]:
    """Convert a Pillow frame to a mode xfc/raster knows; returns (image, mode, bit depth)."""
    m = img.mode
    if m in ("L", "LA", "RGB", "RGBA", "CMYK"):
        return img, m, 8
    if m in ("I;16", "I;16L"):
        return img, "L", 16
    if m == "F":
        return _float_to16(img), "L", 16
    if m in ("I;16B", "I"):
        return img.convert("I;16"), "L", 16  # "I" values outside 0..65535 are clipped
    if m == "1":
        return img.convert("L"), "L", 8
    if m in ("P", "PA"):
        has_alpha = m == "PA" or "transparency" in img.info
        return (img.convert("RGBA"), "RGBA", 8) if has_alpha else (img.convert("RGB"), "RGB", 8)
    if m == "La":
        return img.convert("LA"), "LA", 8
    if m == "RGBa":
        return img.convert("RGBA"), "RGBA", 8
    return img.convert("RGB"), "RGB", 8  # YCbCr, LAB, HSV, …


def _float_to16(img: Image.Image) -> Image.Image:
    """Floating-point grayscale → 16-bit. Data in 0..1 (the usual range of float TIFFs) is
    scaled to 0..65535; anything else is taken as already in 16-bit units. Clipped either way."""
    _, hi = img.getextrema()
    if hi <= 1.0:
        img = img.point(lambda v: v * 65535)
    # F → I;16 directly saturates at 255; F → I → I;16 clips to 0..65535
    return img.point(lambda v: v + 0.5).convert("I").convert("I;16")


def _match(img: Image.Image, depth: int, to_mode: str, to_depth: int) -> Image.Image:
    """A frame already passed through _to_raster_mode, converted to another mode/depth (frames
    of one raster all share the first frame's)."""
    if to_depth == 16:  # 16-bit raster frames are always L
        if depth == 16:
            return img
        return img.convert("L").point(lambda v: v * 257, "I").convert("I;16")
    if depth == 16:
        img = _to8(img)
    return img.convert(to_mode)


class ImageTooLarge(ValueError):
    pass


def _open(path: Path, max_pixels: int | None) -> Image.Image:
    """Image.open with our size limit instead of Pillow's decompression-bomb guard."""
    Image.MAX_IMAGE_PIXELS = None  # this worker only runs Pillow for us: our check replaces it
    img = Image.open(path)
    w, h = img.size
    if max_pixels is not None and w * h > max_pixels:
        img.close()
        mp = w * h / 1_000_000
        need = int(mp) + 1
        raise ImageTooLarge(
            f"the image is {w}×{h} ({mp:,.0f} megapixels), more than the limit of "
            f"{max_pixels / 1_000_000:,.0f}; to allow it: "
            f"xfc-cli config set conv.pillow max_megapixels {need} (0 = no limit)"
        )
    return img


def decode(
    path: Path,
    progress: Progress,
    max_pixels: int | None = DEFAULT_MAX_MEGAPIXELS * 1_000_000,
    warnings: list[str] | None = None,
) -> Raster:
    """Decode a file; problems the user should know about are appended to ``warnings``."""
    if warnings is None:
        warnings = []
    with _open(path, max_pixels) as img:
        info = dict(img.info)
        n = getattr(img, "n_frames", 1)
        frames: list[Frame] = []
        mode = None
        depth = 8
        size = img.size
        w, h = size
        for i, frame in enumerate(ImageSequence.Iterator(img)):
            progress.check()
            if frame.size != size:
                # e.g. TIFF pages of different sizes: keep the first run of equal pages
                dropped = n - i
                kind = "page" if img.format == "TIFF" else "frame"
                warnings.append(
                    f"kept the first {i} of {n} {kind}s: {dropped} {kind}"
                    f"{'s' if dropped != 1 else ''} of a different size dropped "
                    f"(first is {w}×{h}, {kind} {i + 1} is {frame.size[0]}×{frame.size[1]})"
                )
                break
            # all frames are decoded and held in memory: limit their total size too
            if max_pixels is not None and (i + 1) * w * h > max_pixels:
                total = n * w * h / 1_000_000
                raise ImageTooLarge(
                    f"the image has {n} frames of {w}×{h} ({total:,.0f} megapixels in all), "
                    f"more than the limit of {max_pixels / 1_000_000:,.0f}; to allow it: "
                    f"xfc-cli config set conv.pillow max_megapixels {int(total) + 1} "
                    "(0 = no limit)"
                )
            conv, m, d = _to_raster_mode(frame)
            if mode is None:
                mode, depth = m, d
            elif (m, d) != (mode, depth):
                conv = _match(conv, d, mode, depth)
            data = conv.tobytes("raw", "I;16") if depth == 16 else conv.tobytes()
            frames.append(Frame(data, frame.info.get("duration", info.get("duration"))))
            progress.update((i + 1) / n)
    xmp = info.get("xmp")
    dpi = info.get("dpi")
    return Raster(
        width=size[0],
        height=size[1],
        mode=mode or "RGB",
        bit_depth=depth,
        frames=frames,
        icc_profile=info.get("icc_profile") or None,
        exif=info.get("exif") or None,
        xmp=xmp.encode("utf-8") if isinstance(xmp, str) else xmp,
        dpi=(float(dpi[0]), float(dpi[1])) if dpi else None,
        loop=info.get("loop") if n > 1 else None,
    )


# ---- encoding -------------------------------------------------------------------------------


def _frame_image(r: Raster, frame: Frame) -> Image.Image:
    if r.bit_depth == 16:
        if r.mode == "L":
            return Image.frombuffer(
                "I;16", (r.width, r.height), bytes(frame.data), "raw", "I;16", 0, 1
            )
        # Pillow has no 16-bit colour modes: keep the high byte of each little-endian sample
        data = bytes(memoryview(frame.data)[1::2])
        return Image.frombuffer(r.mode, (r.width, r.height), data, "raw", r.mode, 0, 1)
    return Image.frombuffer(r.mode, (r.width, r.height), bytes(frame.data), "raw", r.mode, 0, 1)


def _to8(img: Image.Image) -> Image.Image:
    """16-bit grayscale → 8-bit, scaled (not clipped)."""
    return img.convert("I").point(lambda v: v * (1 / 256)).convert("L")


def _on_white(img: Image.Image) -> Image.Image:
    """RGBA/LA → RGB/L, composited onto white (the colour under transparent pixels is often
    black or garbage)."""
    rgba = img.convert("RGBA")
    flat = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    return flat.convert("RGB" if img.mode == "RGBA" else "L")


GIF_TRANSPARENT = 255  # palette index used for transparent pixels in GIF output


def _gif_with_alpha(img: Image.Image) -> Image.Image:
    """RGBA/LA → palette image with binary transparency: 255 colours for the visible pixels,
    index 255 where alpha < 128."""
    rgba = img.convert("RGBA")
    pal = rgba.convert("RGB").quantize(255)
    clear = rgba.getchannel("A").point(lambda a: 255 if a < 128 else 0, "1")
    pal.paste(GIF_TRANSPARENT, mask=clear)
    pal.info["transparency"] = GIF_TRANSPARENT
    return pal


def _family(mode: str) -> str:
    """Colour space of a mode, as an ICC profile sees it."""
    if mode in ("L", "LA", "I;16", "I", "F", "1"):
        return "gray"
    return "cmyk" if mode == "CMYK" else "rgb"


# EXIF orientation → the transpose that makes the pixels upright (as ImageOps.exif_transpose)
ORIENTATION = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def _orientation(exif: bytes | None) -> int:
    if not exif:
        return 1
    try:
        e = Image.Exif()
        e.load(exif)
        return int(e.get(0x0112, 1))
    except Exception:  # unreadable EXIF: leave the pixels as they are
        return 1


def _fit(img: Image.Image, target: str, warnings: list[str]) -> Image.Image:
    """Convert to a mode the target format can store."""
    m = img.mode
    if target == "image/jpeg":
        if m in ("RGBA", "LA"):
            warnings.append(
                "JPEG has no transparency: alpha channel dropped, transparent areas made white"
            )
            return _on_white(img)
        if m == "I;16":
            warnings.append("JPEG is 8-bit: reduced from 16 bits")
            return _to8(img)
        return img
    if target == "image/gif":
        if m == "I;16":
            img, m = _to8(img), "L"
        if m in ("RGBA", "LA"):
            return _gif_with_alpha(img)
        return img.convert("RGB").quantize(256)
    if target == "image/webp":
        if m == "I;16":
            warnings.append("WebP is 8-bit: reduced from 16 bits")
            return _to8(img).convert("RGB")
        return (
            img.convert("RGBA" if m in ("LA", "RGBA") else "RGB")
            if m not in ("RGB", "RGBA")
            else img
        )
    if target == "image/bmp":
        if m in ("RGBA", "LA"):
            warnings.append(
                "BMP transparency is unreliable: most programs ignore the alpha channel"
            )
        if m == "CMYK":
            return img.convert("RGB")
        if m == "I;16":
            return _to8(img)
        return img.convert("RGBA") if m == "LA" else img
    if target == "image/png" and m == "CMYK":
        return img.convert("RGB")
    return img


def encode(
    r: Raster, target: str, output: Path | None, options: Any, progress: Progress
) -> list[str]:
    if output is None:
        raise ValueError(f"{target} is a file format: an output path is required")
    fmt = PIL_FORMATS[target]
    warnings: list[str] = []
    if r.bit_depth == 16 and r.mode != "L":
        warnings.append("16-bit colour reduced to 8 bits (Pillow limitation)")
    frames = r.frames
    if len(frames) > 1 and target not in ANIMATED:
        warnings.append(f"{fmt} holds one image: kept the first of {len(frames)} frames")
        frames = frames[:1]

    keeps_exif = target in ("image/jpeg", "image/png", "image/webp", "image/tiff")
    # The output can't say which way is up: turn the pixels instead
    turn = None if keeps_exif else ORIENTATION.get(_orientation(r.exif))
    if turn is not None:
        warnings.append(f"{fmt} has no EXIF orientation: image rotated/flipped to be upright")

    images = []
    for i, f in enumerate(frames):
        progress.check()
        img = _frame_image(r, f)
        if turn is not None:
            img = img.transpose(turn)
        images.append(_fit(img, target, warnings))
        progress.update((i + 1) / (len(frames) + 1))

    params: dict[str, Any] = {}
    if target in ("image/jpeg", "image/webp"):
        params["quality"] = options.get("quality", 90)
    if target == "image/webp" and options.get("lossless"):
        params["lossless"] = True
    if target in ("image/png", "image/jpeg", "image/gif") and options.get("optimize"):
        params["optimize"] = True
    lost: list[str] = []
    if r.icc_profile:
        src, out = _family(r.mode), _family(images[0].mode)
        if target in ("image/gif", "image/bmp"):
            lost.append("icc_profile")
        elif src == out:
            params["icc_profile"] = r.icc_profile
        else:  # a profile for another colour space would be invalid or give wrong colours
            warnings.append(f"ICC profile dropped: the image was converted from {src} to {out}")
    if r.exif:
        if keeps_exif:
            params["exif"] = r.exif
        else:
            lost.append("exif")
    if r.xmp:
        if target in ("image/webp", "image/jpeg"):
            params["xmp"] = r.xmp
        elif target == "image/tiff":  # Pillow's TIFF writer takes XMP as tag 700
            exif = Image.Exif()
            if r.exif:
                exif.load(r.exif)
            exif[700] = r.xmp
            params["exif"] = exif
        else:
            lost.append("xmp")
    if r.dpi and target in ("image/png", "image/jpeg", "image/tiff", "image/bmp"):
        params["dpi"] = r.dpi
    if len(images) > 1:
        params["save_all"] = True
        params["append_images"] = images[1:]
        durations = [f.duration_ms for f in frames]
        if any(d is not None for d in durations):
            params["duration"] = [d or 100 for d in durations]
        if r.loop is not None:
            params["loop"] = r.loop
        if target == "image/gif" and "transparency" in images[0].info:
            params["disposal"] = 2  # clear each frame, so transparent areas stay transparent
    if target == "image/gif" and "transparency" in images[0].info:
        params["transparency"] = GIF_TRANSPARENT
    if lost:
        warnings.append(f"{fmt} can't keep: {', '.join(lost)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(output, format=fmt, **params)
    progress.update(1.0)
    return list(dict.fromkeys(warnings))
