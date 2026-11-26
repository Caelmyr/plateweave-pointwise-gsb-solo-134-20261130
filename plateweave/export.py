"""Stable source bundles, native proof images and millimeter sheet files."""

from csv import DictWriter
from datetime import datetime
from hashlib import sha256
from io import BytesIO, StringIO
import json
from math import ceil
from pathlib import PurePath
from zipfile import ZIP_DEFLATED, ZipFile
import zlib

from PIL import Image, ImageDraw
import numpy as np

from .model import BenchError, Box, Point, scalar
from .pixels import png_bytes
from .store import json_bytes


PT_PER_MM = 72 / 25.4
PALETTE = {"cyan": "#21d4bd", "magenta": "#fa7cb0", "blue": "#91aaff", "gray": "#a8a8aa"}


def _safe_name(name, default="source"):
    stripped = PurePath(str(name).replace("\\", "/")).name.strip(". ")
    simple = "".join(c if c.isalnum() or c in "-_." else "_" for c in stripped)
    return (simple or default)[:110]


def data_csv(rows):
    if not rows:
        return b""
    keys = list(dict.fromkeys(k for row in rows for k in row))
    stream = StringIO(newline="")
    csv = DictWriter(stream, fieldnames=keys, extrasaction="ignore")
    csv.writeheader()
    for row in rows:
        fields = {}
        for k, item in row.items():
            if isinstance(item, (dict, list)):
                item = json.dumps(item, ensure_ascii=False, allow_nan=False)
            if isinstance(item, str) and item[:1] in ("=", "+", "-", "@", "\t", "\r"):
                item = "'" + item
            fields[k] = item
        csv.writerow(fields)
    return stream.getvalue().encode("utf-8-sig")


def _crop_for_reading(source, reading):
    box = Box.parse(reading["box"], source.width, source.height)
    if box.area > 3_200_000:
        raise BenchError("Choose a work crop of at most 3.2 million original pixels for a native proof image.")
    return box, source.extract(box)


def _mark_label(draw, x, y, label, color):
    marker = str(label)[:74]
    if not marker:
        return
    x += 5
    if hasattr(draw, "textbbox"):
        bbox = draw.textbbox((x, y), marker)
        draw.rectangle((bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1), fill="#121d2a")
    draw.text((x, y), marker, fill=color, stroke_width=0)


def _draw_mark(draw, mark, box):
    color = PALETTE.get(mark.get("color"), PALETTE["cyan"])
    if mark.get("kind") == "dot":
        pt = Point.parse(mark.get("xy"))
        x, y = pt.x - box.x, pt.y - box.y
        size = min(14, max(1, int(mark.get("radius", 4))))
        draw.ellipse((x - size, y - size, x + size, y + size), outline=color, width=2)
        _mark_label(draw, x + size, y - size, mark.get("text", ""), color)
    elif mark.get("kind") == "path":
        seq = [Point.parse(value) for value in mark.get("xy", [])]
        if len(seq) < 2:
            return
        pts = [(p.x - box.x, p.y - box.y) for p in seq]
        if mark.get("closed"):
            pts += [pts[0]]
        draw.line(pts, fill=color, width=2, joint="curve")
        _mark_label(draw, *pts[0], mark.get("text", ""), color)


def native_proof(source, reading):
    box, rgba = _crop_for_reading(source, reading)
    native = Image.fromarray(rgba, "RGBA")
    layer = Image.new("RGBA", native.size, (0, 0, 0, 0))
    brush = ImageDraw.Draw(layer)
    for mark in reading.get("marks", [])[:1000]:
        _draw_mark(brush, mark, box)
    output = Image.alpha_composite(native, layer)
    output.putalpha(native.getchannel("A"))
    datum = BytesIO()
    output.save(datum, "PNG", compress_level=4)
    return datum.getvalue()


def _decorate_panel(image, draw, title, metrics, source_box):
    background = "#111b24"
    front = "#eef2f0"
    accent = "#78e5d0"
    width, height = image.size
    draw.rectangle((0, 0, width, 109), fill=background)
    draw.text((24, 21), title[:66], fill=front, font_size=26)
    draw.text((24, 61), f"Original x {source_box['x']}   y {source_box['y']}   "
              f"{source_box['width']} × {source_box['height']} px", fill=accent, font_size=15)
    start = height - 147
    draw.rectangle((0, start, width, height), fill=background)
    for i, metric in enumerate(metrics[:6]):
        y = start + 24 + (i // 3) * 60
        x = 24 + (i % 3) * ((width - 48) // 3)
        draw.text((x, y), str(metric["name"])[:38], fill="#b4c0c8", font_size=14)
        value = "—" if metric["value"] is None else str(metric["value"])
        unit = metric.get("units", "")
        draw.text((x, y + 22), f"{value[:30]} {unit}", fill=front, font_size=17)


def docket_image(source, reading):
    proof = Image.open(BytesIO(native_proof(source, reading)))
    canvas = Image.new("RGBA", (1050, 840), "#e9e5d8")
    fit = min(1002 / proof.width, 550 / proof.height)
    new_size = max(1, floor_px(proof.width * fit)), max(1, floor_px(proof.height * fit))
    resized = proof.resize(new_size, Image.Resampling.LANCZOS)
    canvas.alpha_composite(resized, ((1050 - resized.width) // 2, 122 + (550 - resized.height) // 2))
    _decorate_panel(canvas, ImageDraw.Draw(canvas), reading["title"], reading["metrics"], reading["box"])
    target = BytesIO()
    canvas.convert("RGB").save(target, "PNG", compress_level=4)
    return target.getvalue()


def floor_px(value):
    return int(value + 0.5)


def _q(value):
    return f"{value:.6f}".rstrip("0").rstrip(".") if abs(value) > 1e-9 else "0"


def _pdf_strings(value):
    plain = str(value).encode("ascii", errors="replace").decode()
    return plain.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").replace("\n", " ").replace("\r", " ")


class PdfFile:
    def __init__(self):
        self.parts = []

    def reserve(self):
        self.parts.append(None)
        return len(self.parts)

    def add(self, body):
        i = self.reserve()
        self.set(i, body)
        return i

    def set(self, number, body):
        if self.parts[number - 1] is not None:
            raise ValueError("An object was already supplied to this PDF number")
        self.parts[number - 1] = body.encode("ascii") if isinstance(body, str) else body

    def stream(self, content, metadata=""):
        packed = zlib.compress(content, level=6)
        return self.add(f"<< /Length {len(packed)} /Filter /FlateDecode {metadata} >>\nstream\n".encode()
                        + packed + b"\nendstream")

    def finish(self, root, info=None):
        result = BytesIO()
        result.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        addresses = []
        for i, blob in enumerate(self.parts, start=1):
            if blob is None:
                raise ValueError("The PDF contains an unresolved object")
            addresses.append(result.tell())
            result.write(f"{i} 0 obj\n".encode())
            result.write(blob)
            result.write(b"\nendobj\n")
        start = result.tell()
        result.write(f"xref\n0 {len(addresses)+1}\n0000000000 65535 f \n".encode())
        for at in addresses:
            result.write(f"{at:010d} 00000 n \n".encode())
        trailer = f"/Info {info} 0 R " if info else ""
        result.write((f"trailer\n<< /Size {len(addresses)+1} /Root {root} 0 R {trailer}>>\n"
                      f"startxref\n{start}\n%%EOF\n").encode())
        return result.getvalue()


def _image_object(pdf, color):
    height, width = color.shape[:2]
    array = np.clip(color, 0, 255).astype(np.uint8, copy=False)
    descriptor = (f"/Type /XObject /Subtype /Image /Width {width} /Height {height} "
                  "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Interpolate false")
    return pdf.stream(array.tobytes(), descriptor)


def _paper_fill(rgba):
    arr = rgba.astype(np.float32)
    a = arr[..., 3:4] / 255
    return (arr[..., :3] * a + (1 - a) * 255).astype(np.uint8)


def _path_command(x0, y0, x1, y1):
    return f"{_q(x0)} {_q(y0)} m {_q(x1)} {_q(y1)} l S"


def _place_commands(places, page_height):
    image_ops = []
    for item in places:
        x, y, width, height = [item[k] * PT_PER_MM for k in ("x", "y", "width", "height")]
        bottom = page_height - y - height
        if item["rotation"] == 90:
            matrix = (0, -height, width, 0, x, bottom + height)
        else:
            matrix = (width, 0, 0, height, x, bottom)
        ops = " ".join(_q(n) for n in matrix)
        image_ops.append(f"q {ops} cm /Source Do Q")
    return image_ops


def _add_ruler(ops, font, width, height):
    # A 25 mm gauge provides a direct print-scale check.
    size = 25 * PT_PER_MM
    if width < size + 16 or height < 35:
        return
    x = width - size - 8
    y = 9.0
    ops.append(_path_command(x, y, x + size, y))
    ops.append(_path_command(x, y - 2, x, y + 3))
    ops.append(_path_command(x + size, y - 2, x + size, y + 3))
    ops.append(f"BT /{font} 6 Tf {_q(x+5)} {_q(y+2.5)} Td (25 mm / actual size) Tj ET")


def sheet_pdf(pixels, value, title):
    size = value.get("sheet")
    places = value.get("places")
    if not isinstance(size, dict) or not isinstance(places, list) or not places:
        raise BenchError("Adopt or compute a real press-sheet layout before downloading its PDF.")
    pdf = PdfFile()
    root = pdf.reserve()
    tree = pdf.reserve()
    page = pdf.reserve()
    raster = _image_object(pdf, _paper_fill(pixels))
    font = pdf.add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    width, height = size["width_mm"] * PT_PER_MM, size["height_mm"] * PT_PER_MM
    ops = ["0.12 0.17 0.24 RG", "0.12 0.17 0.24 rg", "0.30 w"]
    ops.extend(_place_commands(places, height))
    for x0, y0, x1, y1 in value.get("trim_segments", []):
        ops.append(_path_command(x0 * PT_PER_MM, height - y0 * PT_PER_MM,
                                 x1 * PT_PER_MM, height - y1 * PT_PER_MM))
    if size["bottom_mm"] >= 7:
        _add_ruler(ops, "Mark", width, height)
    stream = pdf.stream("\n".join(ops).encode())
    pdf.set(page, f"<< /Type /Page /Parent {tree} 0 R /MediaBox [0 0 {_q(width)} {_q(height)}] "
            f"/Resources << /XObject << /Source {raster} 0 R >> /Font << /Mark {font} 0 R >> >> "
            f"/Contents {stream} 0 R >>")
    pdf.set(tree, f"<< /Type /Pages /Count 1 /Kids [{page} 0 R] >>")
    pdf.set(root, f"<< /Type /Catalog /Pages {tree} 0 R /ViewerPreferences << /PrintScaling /None >> >>")
    info = pdf.add(f"<< /Title ({_pdf_strings(title)}) /Creator (PlateWeave press bench) >>")
    return pdf.finish(root, info)


def sheet_preview(source_pixels, value, limit=1020):
    options = value["sheet"]
    plan = value["places"]
    ratio = min(limit / options["width_mm"], (limit * .80) / options["height_mm"])
    width, height = ceil(options["width_mm"] * ratio), ceil(options["height_mm"] * ratio)
    out = Image.new("RGB", (width, height), "#fffdf4")
    brush = ImageDraw.Draw(out)
    border = [round(options["left_mm"] * ratio), round(options["top_mm"] * ratio),
              round((options["width_mm"] - options["right_mm"]) * ratio),
              round((options["height_mm"] - options["bottom_mm"]) * ratio)]
    brush.rectangle(border, outline="#a5aaa6", width=1)
    source = Image.fromarray(_paper_fill(source_pixels), "RGB")
    for placement in plan:
        p = source
        if placement["rotation"] == 90:
            p = p.transpose(Image.Transpose.ROTATE_270)
        size = tuple(max(1, round(placement[k] * ratio)) for k in ("width", "height"))
        point = tuple(round(placement[k] * ratio) for k in ("x", "y"))
        out.paste(p.resize(size, Image.Resampling.LANCZOS), point)
    for a, b, c, d in value.get("trim_segments", []):
        brush.line(tuple(round(t * ratio) for t in (a, b, c, d)), fill="#1a2934")
    return png_bytes(np.asarray(out))


class ProofBundle:
    def __init__(self, job, metadata):
        self.job = job
        self.metadata = metadata
        self.content = BytesIO()
        self.zipfile = ZipFile(self.content, "w", compression=ZIP_DEFLATED, compresslevel=5)
        self.manifest = []

    def add(self, path, payload, media):
        self.zipfile.writestr(path, payload)
        self.manifest.append({"path": path, "media": media, "sha256": sha256(payload).hexdigest(), "bytes": len(payload)})

    def original(self, store, role, key):
        asset, payload = store.verified_original(key)
        name = _safe_name(asset.filename)
        self.add(f"original/{role}/{name}", payload, "application/octet-stream")

    def record(self, store, item, i):
        reading = item["data"]
        role = reading.get("value", {}).get("source_role", "reference")
        sources = item["source_set"]
        source = sources.get(role) or sources.get("reference") or next(iter(sources.values()))
        src = store.source(source)
        root = f"readings/{i:02d}-{_safe_name(item['tool'])}"
        metadata = {k: item[k] for k in ("tool", "key", "title", "method", "source_set", "created_at")}
        self.add(root + "/reading.json", json_bytes({**metadata, "result": reading}), "application/json")
        self.add(root + "/measurements.csv", data_csv(reading.get("rows", [])), "text/csv")
        self.add(root + "/proof.png", native_proof(src, reading), "image/png")

    def finish(self):
        data = {"format": "plateweave.proof.v1", "job_key": self.job.key, "job_title": self.job.title,
                "revision": self.job.revision, "source_metadata": self.metadata, "files": self.manifest}
        self.zipfile.writestr("manifest.json", json_bytes(data))
        self.zipfile.close()
        return self.content.getvalue()


def export_bundle(store, job, selected, include_sources):
    if not isinstance(selected, list) or not 1 <= len(selected) <= 16:
        raise BenchError("Choose from one to 16 saved inspections in a proof package.")
    if len(set(selected)) != len(selected):
        raise BenchError("A reading can only be included once in a proof package.")
    readings = [store.reading(job.key, key) for key in selected]
    sources = {role: store.get_asset(key).dump() for role, key in job.assets.items()}
    unique = {key for item in readings for key in item["source_set"].values()}
    size = sum(store.get_asset(key).byte_size for key in unique)
    if include_sources and size > 64 * 1024 * 1024:
        raise BenchError("Keep original source attachments across these readings under 64 MiB.")
    bundle = ProofBundle(job, sources)
    try:
        for i, item in enumerate(readings, start=1):
            bundle.record(store, item, i)
        if include_sources:
            saved = set()
            for item in readings:
                for role, key in item["source_set"].items():
                    if key not in saved:
                        bundle.original(store, f"{role}-{key[:6]}", key)
                        saved.add(key)
        return bundle.finish()
    finally:
        bundle.zipfile.close()
