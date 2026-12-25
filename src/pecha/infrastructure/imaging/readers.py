"""Image reader port implementations (ADR-006R).

Backend selection is by content signature, never by file extension. A
post-decode bit-depth guard refuses silently down-converted data.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from pecha.domain.errors import (
    ImageDecodeError,
    ResourceLimitError,
    UnsupportedFormatError,
)
from pecha.domain.value_objects import ImageData, ImageMetadata, ImageProbe, Rect

try:  # tifffile is the authoritative TIFF backend
    import tifffile
except ImportError:  # pragma: no cover - exercised on minimal installs
    tifffile = None  # type: ignore[assignment]

try:  # pure-Python 16-bit PNG decoder
    import png as pypng
except ImportError:  # pragma: no cover
    pypng = None  # type: ignore[assignment]

MAX_PIXELS = 500_000_000
GUARD_MEGAPIXELS = 500

_FORMAT_BY_SIGNATURE = {
    b"\x89PNG\r\n\x1a\n": "PNG",
    b"\xff\xd8\xff": "JPEG",
    b"II*\x00": "TIFF",
    b"MM\x00*": "TIFF",
    b"BM": "BMP",
}



def _is_cancelled(cancel: Any) -> bool:
    """Accept a CancelToken protocol object, a callable, or None."""
    if cancel is None:
        return False
    is_cancelled = getattr(cancel, "is_cancelled", None)
    if callable(is_cancelled):
        return bool(is_cancelled())
    if callable(cancel):
        return bool(cancel())
    return False


def sniff_format(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            header = handle.read(32)
    except OSError as exc:
        raise ImageDecodeError(f"Cannot read file: {exc}") from exc
    for signature, fmt in _FORMAT_BY_SIGNATURE.items():
        if header.startswith(signature):
            return fmt
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "WEBP"
    raise UnsupportedFormatError("Unsupported or unrecognised image format")


def _png_header(path: Path) -> dict[str, int]:
    with path.open("rb") as handle:
        header = handle.read(33)
    if len(header) < 33 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ImageDecodeError("Invalid PNG header")
    width = int.from_bytes(header[16:20], "big")
    height = int.from_bytes(header[20:24], "big")
    return {
        "width": width,
        "height": height,
        "bit_depth": header[24],
        "color_type": header[25],
    }


def _png_has_icc(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            handle.seek(8)
            remaining = 8 * 1024 * 1024
            while remaining > 0:
                length_bytes = handle.read(4)
                if len(length_bytes) < 4:
                    return False
                length = int.from_bytes(length_bytes, "big")
                kind = handle.read(4)
                if kind == b"iCCP":
                    return True
                if kind == b"IDAT" or kind == b"IEND":
                    return False
                handle.seek(length + 4, io.SEEK_CUR)
                remaining -= length + 12
    except OSError:
        return False
    return False


def _channels_for_color_type(color_type: int) -> tuple[int, str, bool]:
    mapping = {
        0: (1, "L", False),
        2: (3, "RGB", False),
        3: (1, "P", False),
        4: (2, "LA", True),
        6: (4, "RGBA", True),
    }
    return mapping.get(color_type, (1, "L", False))


def _dtype_for_bit_depth(bit_depth: int) -> str:
    if bit_depth == 16:
        return "uint16"
    if bit_depth in (32, 64):
        return "float32" if bit_depth == 32 else "float64"
    return "uint8"


def _pil_mode_info(mode: str) -> tuple[str, int, bool, str]:
    mode = mode.upper()
    if mode in {"L", "1", "I;16", "I;16B", "I;16L", "I", "F"}:
        dtype = {
            "I;16": "uint16",
            "I;16B": "uint16",
            "I;16L": "uint16",
            "I": "int32",
            "F": "float32",
        }.get(mode, "uint8")
        return "L", 1, False, dtype
    if mode in {"LA", "La"}:
        return "LA", 2, True, "uint8"
    if mode in {"RGB", "RGBX"}:
        return "RGB", 3, False, "uint8"
    if mode in {"RGBA"}:
        return "RGBA", 4, True, "uint8"
    if mode == "CMYK":
        return "CMYK", 4, False, "uint8"
    if mode == "P":
        return "P", 1, False, "uint8"
    return "RGB", 3, False, "uint8"


class _BaseReader:
    name = "base"

    def probe(self, path: Path) -> ImageProbe:
        raise NotImplementedError

    def read(
        self,
        path: Path,
        *,
        region: Rect | None = None,
        frame: int = 0,
        cancel: Any = None,
    ) -> ImageData:
        raise NotImplementedError

    def read_metadata(self, path: Path) -> ImageMetadata:
        return extract_metadata(path)


class PillowReader(_BaseReader):
    name = "pillow"

    def probe(self, path: Path) -> ImageProbe:
        try:
            with Image.open(path) as image:
                mode = image.mode
                color_model, channels, has_alpha, dtype = _pil_mode_info(mode)
                icc = bool(image.info.get("icc_profile"))
                frames = int(getattr(image, "n_frames", 1) or 1)
                if mode == "P":
                    channels = 4 if "transparency" in image.info else 3
                    color_model = "RGBA" if channels == 4 else "RGB"
                return ImageProbe(
                    format=(image.format or "Unknown").upper(),
                    width=int(image.width),
                    height=int(image.height),
                    dtype=dtype,
                    channels=channels,
                    source_bit_depth=16 if dtype == "uint16" else 8,
                    color_model=color_model,
                    has_alpha=has_alpha or (mode == "P" and channels == 4),
                    frames=frames,
                    icc_present=icc,
                )
        except UnidentifiedImageError as exc:
            raise UnsupportedFormatError("Unsupported or corrupt image") from exc
        except Image.DecompressionBombError as exc:
            raise ResourceLimitError("Image exceeds the decoder pixel limit") from exc

    def read(
        self,
        path: Path,
        *,
        region: Rect | None = None,
        frame: int = 0,
        cancel: Any = None,
    ) -> ImageData:
        warnings: list[str] = []
        try:
            with Image.open(path) as image:
                frames = int(getattr(image, "n_frames", 1) or 1)
                if not (0 <= frame < frames):
                    raise ImageDecodeError(
                        f"frame {frame} out of range for {frames}-frame image"
                    )
                if frames > 1:
                    warnings.append(f"Only frame {frame} of {frames} was imported")
                    try:
                        image.seek(frame)
                    except (EOFError, ValueError) as exc:
                        raise ImageDecodeError(f"cannot seek to frame {frame}") from exc
                mode = image.mode
                icc = image.info.get("icc_profile")
                if mode == "P":
                    has_alpha = "transparency" in image.info
                    image = image.convert("RGBA" if has_alpha else "RGB")
                    warnings.append("Palette image expanded to RGB" + ("A" if has_alpha else ""))
                elif mode == "1":
                    raw = np.asarray(image.convert("L"), dtype=np.uint8)
                    array = (raw > 0).astype(np.uint8)
                    warnings.append("1-bit image expanded to uint8 values 0/1")
                    return ImageData(
                        array=array,
                        channel_names=("Gray",),
                        color_model="L",
                        has_alpha=False,
                        source_bit_depth=1,
                        icc_profile=icc,
                        warnings=tuple(warnings),
                        format="PNG",
                    )
                elif mode in {"I;16", "I;16B", "I;16L"}:
                    array = np.asarray(image, dtype=np.uint16)
                elif mode == "I":
                    array = np.asarray(image, dtype=np.int32)
                elif mode == "F":
                    array = np.asarray(image, dtype=np.float32)
                else:
                    array = np.asarray(image)
                array = _normalise_array(array)
                source_bit_depth = 16 if array.dtype == np.uint16 else (
                    32 if array.dtype == np.float32 else 8
                )
                color_model = _color_model_for(array, mode)
                names = _names_for(color_model, array.shape[-1] if array.ndim == 3 else 1)
                if region is not None:
                    valid = region.clipped(array.shape[1], array.shape[0])
                    array = array[valid.y : valid.bottom, valid.x : valid.right]
                return ImageData(
                    array=array,
                    channel_names=names,
                    color_model=color_model,
                    has_alpha=color_model == "RGBA" or (array.ndim == 3 and array.shape[2] in (2, 4) and mode != "CMYK"),
                    source_bit_depth=source_bit_depth,
                    icc_profile=icc,
                    warnings=tuple(warnings),
                    format=(image.format or "Unknown").upper(),
                )
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageDecodeError(f"Failed to decode {path.name}: {exc}") from exc
        except MemoryError as exc:
            raise ResourceLimitError("Out of memory while decoding image") from exc


class TiffReader(_BaseReader):
    name = "tifffile"

    def probe(self, path: Path) -> ImageProbe:
        if tifffile is None:
            return PillowReader().probe(path)
        try:
            with tifffile.TiffFile(path) as tif:
                page = tif.pages[0]
                shape = page.shape
                height, width = int(shape[0]), int(shape[1])
                samples = int(page.samplesperpixel)
                dtype = np.dtype(page.dtype)
                photometric = str(page.photometric.name).upper()
                color_model = "RGB" if samples == 3 else "RGBA" if samples == 4 else "L"
                if "CMYK" in photometric or "SEPARATED" in photometric:
                    color_model = "CMYK"
                has_alpha = samples in (2, 4) and color_model != "CMYK"
                icc = bool(getattr(page, "icc_profile", None))
                return ImageProbe(
                    format="TIFF",
                    width=width,
                    height=height,
                    dtype=dtype.name,
                    channels=samples,
                    source_bit_depth=int(page.bitspersample or dtype.itemsize * 8),
                    color_model=color_model,
                    has_alpha=has_alpha,
                    frames=len(tif.pages),
                    icc_present=icc,
                )
        except Exception as exc:
            raise ImageDecodeError(f"Cannot probe TIFF: {exc}") from exc

    def read(
        self,
        path: Path,
        *,
        region: Rect | None = None,
        frame: int = 0,
        cancel: Any = None,
    ) -> ImageData:
        if tifffile is None:
            return PillowReader().read(path, region=region, frame=frame, cancel=cancel)
        warnings: list[str] = []
        try:
            with tifffile.TiffFile(path) as tif:
                if not (0 <= frame < len(tif.pages)):
                    raise ImageDecodeError(
                        f"frame {frame} out of range for {len(tif.pages)}-page TIFF"
                    )
                if len(tif.pages) > 1:
                    warnings.append(f"Only page {frame} of {len(tif.pages)} was imported")
                page = tif.pages[frame]
                array = page.asarray()
                if _is_cancelled(cancel):
                    from pecha.domain.errors import TaskCancelled

                    raise TaskCancelled("decode cancelled")
                if array.ndim == 3:
                    samples = int(page.samplesperpixel)
                    planar = int(getattr(page, "planarconfig", 1) or 1)
                    if planar == 2 and array.shape[0] == samples:
                        array = np.moveaxis(array, 0, -1)
                    elif array.shape[0] == samples and array.shape[-1] != samples:
                        array = np.moveaxis(array, 0, -1)
                array = _normalise_array(array)
                photometric = str(page.photometric.name).upper()
                if "CMYK" in photometric or "SEPARATED" in photometric:
                    color_model = "CMYK"
                elif array.ndim == 3 and array.shape[2] == 4:
                    color_model = "RGBA"
                elif array.ndim == 3 and array.shape[2] == 3:
                    color_model = "RGB"
                elif array.ndim == 3 and array.shape[2] == 2:
                    color_model = "LA"
                else:
                    color_model = "L"
                names = _names_for(color_model, array.shape[-1] if array.ndim == 3 else 1)
                if region is not None:
                    valid = region.clipped(array.shape[1], array.shape[0])
                    array = array[valid.y : valid.bottom, valid.x : valid.right]
                return ImageData(
                    array=array,
                    channel_names=names,
                    color_model=color_model,
                    has_alpha=color_model in {"RGBA", "LA"},
                    source_bit_depth=int(page.bitspersample or array.dtype.itemsize * 8),
                    icc_profile=getattr(page, "icc_profile", None),
                    warnings=tuple(warnings),
                    format="TIFF",
                )
        except MemoryError as exc:
            raise ResourceLimitError("Out of memory while decoding TIFF") from exc
        except Exception as exc:
            from pecha.domain.errors import TaskCancelled

            if isinstance(exc, TaskCancelled):
                raise
            raise ImageDecodeError(f"Failed to decode TIFF: {exc}") from exc


class Png16Reader(_BaseReader):
    name = "png16"

    def probe(self, path: Path) -> ImageProbe:
        header = _png_header(path)
        channels, color_model, has_alpha = _channels_for_color_type(header["color_type"])
        if header["color_type"] == 3:
            raise UnsupportedFormatError("Palette PNG is handled by Pillow")
        return ImageProbe(
            format="PNG",
            width=header["width"],
            height=header["height"],
            dtype=_dtype_for_bit_depth(header["bit_depth"]),
            channels=channels,
            source_bit_depth=header["bit_depth"],
            color_model=color_model,
            has_alpha=has_alpha,
            frames=1,
            icc_present=_png_has_icc(path),
        )

    def read(
        self,
        path: Path,
        *,
        region: Rect | None = None,
        frame: int = 0,
        cancel: Any = None,
    ) -> ImageData:
        if frame != 0:
            raise ImageDecodeError("16-bit PNG backend supports only frame 0")
        if pypng is None:
            raise ImageDecodeError(
                "16-bit PNG support requires the 'pypng' package; refusing to down-convert"
            )
        try:
            reader = pypng.Reader(filename=str(path))
            width, height, rows, info = reader.read()
            bit_depth = int(info.get("bitdepth", 16))
            if bit_depth != 16:
                raise ImageDecodeError(f"PNG16 backend received {bit_depth}-bit data")
            bands = int(info.get("planes", 1))
            collected: list[np.ndarray] = []
            for index, row in enumerate(rows):
                if index % 64 == 0 and _is_cancelled(cancel):
                    from pecha.domain.errors import TaskCancelled

                    raise TaskCancelled("decode cancelled")
                collected.append(np.asarray(row, dtype=np.uint16))
            array = np.vstack(collected) if collected else np.zeros((height, width), dtype=np.uint16)
            if bands > 1:
                array = array.reshape(height, width, bands)
            if info.get("greyscale"):
                color_model = "LA" if bands == 2 else "L"
            else:
                color_model = "RGBA" if bands == 4 else "RGB"
            names = _names_for(color_model, bands)
            if region is not None:
                valid = region.clipped(width, height)
                array = array[valid.y : valid.bottom, valid.x : valid.right]
            icc = None
            return ImageData(
                array=array,
                channel_names=names,
                color_model=color_model,
                has_alpha=bands in (2, 4),
                source_bit_depth=16,
                icc_profile=icc,
                format="PNG",
            )
        except MemoryError as exc:
            raise ResourceLimitError("Out of memory while decoding 16-bit PNG") from exc
        except Exception as exc:
            from pecha.domain.errors import TaskCancelled

            if isinstance(exc, TaskCancelled):
                raise
            raise ImageDecodeError(f"Failed to decode 16-bit PNG: {exc}") from exc


class ReaderRegistry:
    """Selects a backend per content signature and enforces the guard."""

    def __init__(self) -> None:
        self.pillow = PillowReader()
        self.tiff = TiffReader()
        self.png16 = Png16Reader()

    def probe(self, path: Path) -> ImageProbe:
        path = Path(path)
        if not path.is_file():
            raise ImageDecodeError(f"File does not exist: {path}")
        fmt = sniff_format(path)
        if fmt == "TIFF" and tifffile is not None:
            probe = self.tiff.probe(path)
        elif fmt == "PNG":
            header = _png_header(path)
            if header["bit_depth"] == 16 and header["color_type"] in (0, 2, 4, 6):
                probe = self.png16.probe(path)
            else:
                probe = self.pillow.probe(path)
        else:
            probe = self.pillow.probe(path)
        if probe.width <= 0 or probe.height <= 0:
            raise ImageDecodeError("Image has invalid dimensions")
        if probe.pixel_count > MAX_PIXELS:
            raise ResourceLimitError(
                f"Image has {probe.megapixels:.1f} MP; the supported limit is "
                f"{GUARD_MEGAPIXELS} MP"
            )
        return probe

    def read(
        self,
        path: Path,
        *,
        region: Rect | None = None,
        frame: int = 0,
        cancel: Any = None,
    ) -> ImageData:
        probe = self.probe(path)
        fmt = probe.format
        if fmt == "TIFF" and tifffile is not None:
            reader: _BaseReader = self.tiff
        elif fmt == "PNG" and probe.source_bit_depth == 16 and probe.channels != 1:
            reader = self.png16
        elif fmt == "PNG" and probe.source_bit_depth == 16:
            # 16-bit grayscale: Pillow is exact, but use pypng when available.
            reader = self.png16 if pypng is not None else self.pillow
        else:
            reader = self.pillow
        data = reader.read(path, region=region, frame=frame, cancel=cancel)
        # Bit-depth guard: never accept silent precision loss.
        if probe.dtype == "uint16" and data.array.dtype != np.uint16:
            raise ImageDecodeError(
                f"Decoder reduced {probe.source_bit_depth}-bit data to {data.array.dtype}"
            )
        if probe.dtype in {"float32", "float64"} and data.array.dtype != np.dtype(probe.dtype):
            raise ImageDecodeError(
                f"Decoder dtype {data.array.dtype} does not match source {probe.dtype}"
            )
        return data

    def read_metadata(self, path: Path) -> ImageMetadata:
        return extract_metadata(path)


def _normalise_array(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim not in (2, 3):
        raise ImageDecodeError(f"Unsupported array shape: {array.shape}")
    return np.ascontiguousarray(array)


def _color_model_for(array: np.ndarray, pil_mode: str) -> str:
    if pil_mode.upper() == "CMYK":
        return "CMYK"
    if array.ndim == 2:
        return "L"
    channels = array.shape[2]
    if channels == 2:
        return "LA"
    if channels == 3:
        return "RGB"
    if channels == 4:
        return "RGBA"
    return "RGB"


def _names_for(color_model: str, channels: int) -> tuple[str, ...]:
    if color_model == "CMYK":
        return ("C", "M", "Y", "K")[:channels]
    if channels == 1:
        return ("Gray",)
    if channels == 2:
        return ("Gray", "Alpha")
    if channels == 3:
        return ("R", "G", "B")
    if channels == 4:
        return ("R", "G", "B", "Alpha")
    return tuple(f"Ch{i}" for i in range(channels))


def extract_metadata(path: Path) -> ImageMetadata:
    """Extract metadata defensively; malformed tags never fail an import."""
    warnings: list[str] = []
    try:
        stat = path.stat()
    except OSError as exc:
        raise ImageDecodeError(f"Cannot stat image: {exc}") from exc
    try:
        probe = ReaderRegistry().probe(path)
    except Exception:
        probe = None
    exif: dict[str, dict[str, str]] = {}
    raw: dict[str, str] = {}
    icc_present = bool(probe.icc_present) if probe else False
    icc_description = ""
    try:
        with Image.open(path) as image:
            info = image.info
            icc = info.get("icc_profile")
            if icc:
                icc_present = True
                try:
                    from PIL import ImageCms

                    profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
                    icc_description = ImageCms.getProfileDescription(profile).strip()
                except Exception as exc:  # metadata is best effort
                    warnings.append(f"ICC description unavailable: {exc}")
            try:
                from PIL import ExifTags

                tags = image.getexif()
                image_group: dict[str, str] = {}
                exif_group: dict[str, str] = {}
                gps_group: dict[str, str] = {}
                for tag_id, value in tags.items():
                    name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    image_group[name] = _stringify(value)
                try:
                    exif_ifd = tags.get_ifd(ExifTags.IFD.Exif)
                    for tag_id, value in exif_ifd.items():
                        name = ExifTags.TAGS.get(tag_id, str(tag_id))
                        exif_group[name] = _stringify(value)
                except Exception:
                    pass
                try:
                    gps_ifd = tags.get_ifd(ExifTags.IFD.GPSInfo)
                    for tag_id, value in gps_ifd.items():
                        name = ExifTags.GPSTAGS.get(tag_id, str(tag_id))
                        gps_group[name] = _stringify(value)
                except Exception:
                    pass
                if image_group:
                    exif["Image"] = image_group
                if exif_group:
                    exif["Exif"] = exif_group
                if gps_group:
                    exif["GPS"] = gps_group
            except Exception as exc:
                warnings.append(f"EXIF unavailable: {exc}")
            for key in ("dpi", "jfif_density", "compression"):
                if key in info:
                    raw[key] = _stringify(info[key])
    except Exception as exc:
        warnings.append(f"Metadata reader fell back: {exc}")

    mode = probe.color_model if probe else "Unknown"
    return ImageMetadata(
        format=probe.format if probe else "Unknown",
        file_size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        width=probe.width if probe else 0,
        height=probe.height if probe else 0,
        color_mode=mode,
        bit_depth=probe.source_bit_depth if probe else 0,
        channels=probe.channels if probe else 0,
        has_alpha=probe.has_alpha if probe else False,
        icc_present=icc_present,
        icc_description=icc_description,
        exif=exif,
        raw=raw,
        warnings=tuple(warnings),
    )


def _stringify(value: Any) -> str:
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = value.decode("latin-1")
            except UnicodeDecodeError:
                text = value.hex()
    else:
        text = str(value)
    text = "".join(ch if ch.isprintable() or ch in "\t\n" else " " for ch in text)
    return text[:512]
