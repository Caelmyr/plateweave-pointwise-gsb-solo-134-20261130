"""Stable image ingest and sampling in original, oriented pixel coordinates."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import ceil
from pathlib import Path
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError
import numpy as np
from scipy import ndimage

from .model import Affine, BenchError, Box, Point, require_support, scalar


MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 4_800_000
MIN_SIDE = 24
MAX_SIDE = 3400
MAX_RESULT_PIXELS = 3_200_000
FORMATS = {"PNG", "JPEG", "TIFF", "WEBP", "BMP"}
LUMA = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def display_name(name):
    basename = Path(str(name).replace("\\", "/")).name
    cleaned = "".join(c for c in basename if c.isprintable() and c not in '<>&"').strip()
    return (cleaned or "Uploaded source")[:160]


@dataclass(frozen=True)
class Decoded:
    rgba: np.ndarray
    image_format: str
    sha256: str
    size: int

    @property
    def width(self):
        return self.rgba.shape[1]

    @property
    def height(self):
        return self.rgba.shape[0]

    def png(self):
        return png_bytes(self.rgba)


def decode(payload):
    if not isinstance(payload, bytes) or not 12 <= len(payload) <= MAX_BYTES:
        raise BenchError("An image source must be below 20 MiB and include actual image bytes.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(payload)) as image:
                if image.format not in FORMATS:
                    raise BenchError("Choose a single PNG, JPEG, TIFF, WebP or BMP image.")
                if getattr(image, "n_frames", 1) != 1:
                    raise BenchError("Use a single layer image file for each source role.")
                image_format = image.format
                w, h = image.size
                if min(w, h) < MIN_SIDE or max(w, h) > MAX_SIDE or w * h > MAX_PIXELS:
                    raise BenchError("Images must be 24–3400 pixels on each side and below 4.8 million pixels.")
                arr = np.array(ImageOps.exif_transpose(image).convert("RGBA"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise BenchError("The source image could not be opened at the supported size.") from exc
    return Decoded(arr, image_format, sha256(payload).hexdigest(), len(payload))


def png_bytes(array):
    out = BytesIO()
    Image.fromarray(array.astype(np.uint8)).save(out, "PNG", compress_level=4)
    return out.getvalue()


def luminance(rgb):
    array = np.asarray(rgb)
    out = (array[..., 0] * LUMA[0] +
           array[..., 1] * LUMA[1] +
           array[..., 2] * LUMA[2])
    return out.astype(np.float32, copy=False)


@dataclass
class Source:
    rgba: np.ndarray

    @classmethod
    def from_png(cls, path):
        with Image.open(path) as image:
            return cls(np.array(image.convert("RGBA"), dtype=np.uint8))

    @property
    def width(self):
        return self.rgba.shape[1]

    @property
    def height(self):
        return self.rgba.shape[0]

    @property
    def bounds(self):
        return Box(0, 0, self.width, self.height)

    @property
    def rgb(self):
        return self.rgba[..., :3].astype(np.float32) / 255

    @property
    def valid(self):
        return self.rgba[..., 3] >= 250

    @property
    def gray(self):
        return luminance(self.rgba[..., :3]) / 255

    def local(self, box):
        return self.rgb[box.slices], self.valid[box.slices]

    def raw_pixel(self, pt, window=0):
        x = round(pt.x)
        y = round(pt.y)
        if not 0 <= x < self.width or not 0 <= y < self.height:
            return {"x": x, "y": y, "valid": False, "support": 0, "rgba": None, "luma": None}
        y0, y1 = max(0, y - window), min(self.height, y + window + 1)
        x0, x1 = max(0, x - window), min(self.width, x + window + 1)
        region = self.rgba[y0:y1, x0:x1]
        flat = region[region[..., 3] >= 250]
        native = self.rgba[y, x]
        if len(flat):
            values = luminance(flat[..., :3]) / 255
            median = scalar(np.median(values))
        else:
            median = None
        return {"x": x, "y": y, "valid": bool(native[3] >= 250), "support": len(flat),
                "rgba": [int(v) for v in native], "luma": median}

    def extract(self, box):
        return np.ascontiguousarray(self.rgba[box.slices])


def coordinate_grid(box):
    if box.area > MAX_RESULT_PIXELS:
        raise BenchError("Use a work rectangle under 3.2 million pixels.")
    x, y = np.meshgrid(np.arange(box.x, box.right, dtype=np.float32),
                       np.arange(box.y, box.bottom, dtype=np.float32))
    return x, y


def sample_channel(array, x, y, order=1):
    return ndimage.map_coordinates(array, [y, x], order=order, mode="constant", cval=0, prefilter=False)


def sample(source, x, y, rgb=False):
    """Require all interpolation weight to come from supported source pixels."""
    native = source.rgba
    h, w = native.shape[:2]
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    alpha = native[..., 3].astype(np.float32) / 255
    support = sample_channel(alpha, x, y)
    valid = inside & (support >= 0.98)
    if rgb:
        output = []
        for idx in range(3):
            plane = native[..., idx].astype(np.float32) / 255
            output.append(sample_channel(plane * alpha, x, y))
        values = np.stack(output, axis=-1)
        np.divide(values, support[..., None], out=values, where=valid[..., None])
        values[~valid] = 0
    else:
        gray = luminance(native[..., :3]) / 255
        values = sample_channel(gray * alpha, x, y)
        np.divide(values, support, out=values, where=valid)
        values[~valid] = 0
    return values, valid


def positioned(source, box, placement, rgb=False):
    x, y = coordinate_grid(box)
    inverse = placement.inverse()
    sx, sy = inverse.arrays(x, y)
    return sample(source, sx, sy, rgb=rgb)


def line_grid(start, end, half=0, steps=None):
    length = start.distance(end)
    if length < 2:
        raise BenchError("Choose two line endpoints at least two original pixels apart.")
    steps = int(steps) if steps else min(4001, ceil(length) + 1)
    t = np.linspace(0, length, steps)
    ux, uy = (end.x - start.x) / length, (end.y - start.y) / length
    offsets = np.arange(-half, half + 1, dtype=float)
    x = start.x + t[None, :] * ux - offsets[:, None] * uy
    y = start.y + t[None, :] * uy + offsets[:, None] * ux
    return t, x, y


def scan_line(source, box, start, end, half=0, placement=None, rgb=False):
    t, x, y = line_grid(start, end, half)
    inverse = placement.inverse() if placement else Affine()
    sx, sy = inverse.arrays(x, y)
    scan, support = sample(source, sx, sy, rgb=rgb)
    valid = support & (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
    return t, x, y, scan, valid


def masked_mean(values, mask, axis=0):
    totals = np.sum(np.where(mask, values, 0), axis=axis)
    count = np.sum(mask, axis=axis)
    output = np.full(count.shape, np.nan, dtype=float)
    np.divide(totals, count, out=output, where=count > 0)
    return output, count


def gaussian_supported(values, valid, sigma, minimum=0.45):
    weight = ndimage.gaussian_filter(valid.astype(np.float32), sigma, mode="constant", cval=0)
    flux = ndimage.gaussian_filter(np.where(valid, values, 0).astype(np.float32), sigma, mode="constant", cval=0)
    good = weight >= minimum
    out = np.full(weight.shape, np.nan, dtype=np.float32)
    np.divide(flux, weight, out=out, where=good)
    return out, good


def indices(values):
    v = np.asarray(values, dtype=bool)
    delta = np.diff(np.r_[False, v, False].astype(np.int8))
    return list(zip(np.flatnonzero(delta == 1), np.flatnonzero(delta == -1)))


def alpha_rgba(values, valid):
    if values.ndim == 2:
        values = np.repeat(values[..., None], 3, axis=2)
    out = np.zeros((*valid.shape, 4), dtype=np.uint8)
    out[..., :3] = (np.clip(values, 0, 1) * 255 + 0.5).astype(np.uint8)
    out[..., 3] = valid.astype(np.uint8) * 255
    out[~valid] = 0
    return out


def normalized_ink(grayscale, paper, dark):
    if not 0 < paper <= 1:
        raise BenchError("Paper reference must be brighter than zero.")
    dynamic = max(0.08, paper if dark else 1 - paper)
    measure = (paper - grayscale if dark else grayscale - paper) / dynamic
    return np.clip(measure, 0, 1)


def densities(grayscale, paper):
    return -np.log10(np.clip(grayscale / max(float(paper), 0.05), 1e-4, 1.25))


def paper_reference(source, box):
    values = source.gray[box.slices]
    have = source.valid[box.slices]
    count = require_support(have, 12, "Paper reference needs at least 12 opaque pixels.")
    ref = np.median(values[have])
    if ref < 0.1:
        raise BenchError("The paper reference is too dark to serve as a blank source.")
    return scalar(ref, 7), count


def local_maxima(field, valid, minimum, radius):
    if radius < 1:
        raise ValueError("Radius must be positive")
    finite = np.where(valid, field, -np.inf)
    maximum = ndimage.maximum_filter(finite, size=radius * 2 + 1, mode="constant", cval=-np.inf)
    plateau = valid & (finite >= minimum) & (finite == maximum)
    labels, blocks = ndimage.label(plateau)
    if not blocks:
        return []
    found = []
    for label, slc in enumerate(ndimage.find_objects(labels), start=1):
        if slc is None:
            continue
        is_label = labels[slc] == label
        coordinates = np.argwhere(is_label)
        if coordinates.size == 0:
            continue
        offset = np.array([slc[0].start, slc[1].start])
        centroid = coordinates.mean(axis=0)
        best = coordinates[np.argmin(np.sum((coordinates - centroid) ** 2, axis=1))] + offset
        y, x = best
        found.append((int(x), int(y), float(finite[y, x])))
    return sorted(found, key=lambda item: (-item[2], item[1], item[0]))


def oriented_crop(source, origin, width_vector, height_vector, width, height):
    if width < 4 or height < 4 or width * height > MAX_RESULT_PIXELS:
        raise BenchError("A crop needs at least 4 × 4 output pixels and cannot exceed 3.2 million pixels.")
    columns, rows = np.meshgrid(np.linspace(0, 1, width), np.linspace(0, 1, height))
    x = origin.x + columns * width_vector[0] + rows * height_vector[0]
    y = origin.y + columns * width_vector[1] + rows * height_vector[1]
    rgb, valid = sample(source, x, y, rgb=True)
    return alpha_rgba(rgb, valid), valid
