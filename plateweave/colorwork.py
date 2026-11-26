"""Relative color observations on the original press proof."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .model import BenchError, Box, Point, Reading, describe, require_support, scalar, text
from .paper import grid_boxes
from .pixels import line_grid, masked_mean, sample


SRGB_TO_XYZ = np.array([
    [.4124564, .3575761, .1804375],
    [.2126729, .7151522, .0721750],
    [.0193339, .1191920, .9503041],
], dtype=np.float32)
D65 = np.array([.95047, 1.0, 1.08883], dtype=np.float32)
DELTA = 6 / 29


def linear_rgb(srgb):
    return np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)


def relative_lab(rgb, white=None):
    arr = np.asarray(rgb, dtype=np.float32)
    illuminant = D65 if white is None else linear_rgb(np.asarray(white, dtype=np.float32)) @ SRGB_TO_XYZ.T
    raw = (linear_rgb(arr) @ SRGB_TO_XYZ.T) / np.maximum(illuminant, .009)
    high = np.cbrt(raw)
    value = np.where(raw > DELTA ** 3, high, raw / (3 * DELTA ** 2) + 4 / 29)
    lum = 116 * value[..., 1] - 16
    alpha = 500 * (value[..., 0] - value[..., 1])
    beta = 200 * (value[..., 1] - value[..., 2])
    return np.stack((lum, alpha, beta), axis=-1)


def _source(sources, setup):
    role = setup.options.choice("source_role", "proof" if "proof" in sources else "reference", tuple(sources))
    src = sources[role]
    box = setup.box if role == "reference" else Box.parse(
        setup.options.values.get("moving_box"), src.width, src.height, minimum=4)
    if box.area > 1_000_000:
        raise BenchError("Keep color observation under one million original pixels.")
    return src, box, role


def _white(src, opts):
    if "relative_white_box" not in opts.values:
        return None
    area = Box.parse(opts.values["relative_white_box"], src.width, src.height, minimum=4)
    rgb, supported = src.local(area)
    n = require_support(supported, 20, "Relative paper white needs at least 20 original pixels.")
    usable = rgb[supported]
    white = np.median(usable, axis=0)
    if np.min(white) < .47:
        raise BenchError("The selected paper white is too dark or strongly colored.")
    return white, n, area


def _selected_color(opts):
    raw = opts.bounded_numbers("color_compare_rgb", [247, 246, 229], 3, 0, 255)
    return np.asarray(raw, dtype=np.float32) / 255


def _default_palette():
    return (
        ("Paper", (247, 244, 229)),
        ("Cool layer", (162, 186, 176)),
        ("Deep ink", (70, 82, 80)),
        ("Warm layer", (226, 158, 120)),
    )


@dataclass(frozen=True)
class Swatch:
    label: str
    rgb: np.ndarray
    count: int
    native: Box | None

    def dump(self):
        return {"label": self.label, "rgb": [scalar(v * 255, 3) for v in self.rgb],
                "support": self.count, "source_box": self.native.dump() if self.native else None}


def read_palette(src, opts):
    requested = opts.values.get("color_swatches")
    if requested is None:
        return [Swatch(name, np.asarray(rgb, dtype=np.float32) / 255, 0, None)
                for name, rgb in _default_palette()]
    if not isinstance(requested, list) or not 2 <= len(requested) <= 12:
        raise BenchError("Use two to twelve distinctly labeled proof swatches.")
    result = []
    used_labels = set()
    for item in requested:
        values = type(opts).parse(item)
        title = text(values.values.get("title"), "Swatch label", 32)
        if title in used_labels:
            raise BenchError("Each measured swatch needs a unique label.")
        used_labels.add(title)
        if "box" in values.values:
            box = Box.parse(values.values["box"], src.width, src.height, minimum=3)
            data, live = src.local(box)
            n = require_support(live, 9, "A measured swatch needs at least nine opaque source pixels.")
            color = np.median(data[live], axis=0)
            result.append(Swatch(title, color, n, box))
        else:
            raw = values.bounded_numbers("rgb", [250, 247, 228], 3, 0, 255)
            result.append(Swatch(title, np.asarray(raw, dtype=np.float32) / 255, 0, None))
    return result


def color_cells(sources, setup):
    source, box, role = _source(sources, setup)
    opts = setup.options
    reference = _selected_color(opts)
    white = _white(source, opts)
    color_white = white[0] if white else None
    chosen = relative_lab(reference, color_white)
    x_tiles = opts.integer("color_columns", 5, 2, 25)
    y_tiles = opts.integer("color_rows", 5, 2, 25)
    limit = opts.number("color_delta_gate", 15, 1, 140)
    coverage = opts.number("color_min_support", 0.6, 0.15, 1)
    reading = Reading("color", "Proof color stations", box)
    valid_values = []
    count_risky = 0
    for row, col, local in grid_boxes(box, x_tiles, y_tiles):
        rgb, valid = source.local(local)
        if np.mean(valid) < coverage or np.count_nonzero(valid) < 9:
            reading.rows.append({"Row": row + 1, "Column": col + 1, "Relative color distance": None,
                                 "Original support %": scalar(np.mean(valid) * 100, 2)})
            continue
        samples = rgb[valid]
        lab = relative_lab(samples, color_white)
        mid = np.median(lab, axis=0)
        distance = np.linalg.norm(lab - chosen, axis=1)
        d = float(np.median(distance))
        count_risky += d >= limit
        valid_values.append(d)
        if d >= limit:
            reading.outline(local, "", "magenta")
        reading.rows.append({"Row": row + 1, "Column": col + 1, "L*": scalar(mid[0]),
                             "a*": scalar(mid[1]), "b*": scalar(mid[2]), "Relative color distance": scalar(d),
                             "Distance p90": scalar(np.percentile(distance, 90)),
                             "Original support %": scalar(np.mean(valid) * 100, 2)})
    if not valid_values:
        raise BenchError("No station contains enough original color evidence.")
    reading.metric("Measured stations", len(valid_values))
    reading.metric("Stations past tolerance", count_risky)
    reading.metric("Relative color distance median", scalar(np.median(valid_values)))
    reading.metric("White reference", "Measured original crop" if white else "sRGB D65")
    if white:
        reading.outline(white[2], "Paper reference", "cyan")
    reading.value.update(source_role=role, comparison_rgb=[scalar(v * 255, 2) for v in reference],
                         tolerance=limit, white_support=white[1] if white else None)
    reading.notes.append("The relative Lab distance depends on the original image and its chosen paper white. The bench is not a spectrometer.")
    return reading, {role}


def palette_coverage(sources, setup):
    source, box, role = _source(sources, setup)
    opts = setup.options
    group = read_palette(source, opts)
    white = _white(source, opts)
    color_white = white[0] if white else None
    rgb, native = source.local(box)
    live = require_support(native, 30, "A swatch map needs enough original colors.")
    palette_lab = relative_lab(np.stack([v.rgb for v in group]), color_white)
    real = relative_lab(rgb[native], color_white)
    distance, indices = cKDTree(palette_lab).query(real, k=2)
    limit = opts.number("palette_distance", 18, 1, 150)
    margin = opts.number("palette_margin", 4, 0, 30)
    final = (distance[:, 0] <= limit) & (distance[:, 1] - distance[:, 0] >= margin)
    clusters = np.full(native.shape, -1, dtype=np.int16)
    current = np.where(final, indices[:, 0], -1)
    clusters[native] = current
    report = Reading("palette", "Observed swatch territories", box)
    report.metric("Original color samples", live)
    report.metric("Assigned pixels", int(np.count_nonzero(final)))
    report.metric("Ambiguous or far pixels", int(np.count_nonzero(~final)))
    report.metric("Median accepted relative color distance", describe(distance[:, 0][final])["median"])
    for lab, swatch in enumerate(group):
        member = current == lab
        n = int(np.count_nonzero(member))
        info = describe(distance[:, 0][member])
        report.rows.append({"Swatch": swatch.label, "Pixels": n, "Area mm²": setup.area_mm2(n),
                            "Share of visible %": scalar(n / live * 100, 2), "Distance p90": info["p90"],
                            "Reference RGB": swatch.dump()["rgb"], "Reference samples": swatch.count})
        if swatch.native:
            report.outline(swatch.native, swatch.label, "blue")
        mask = clusters == lab
        if n == 0:
            continue
        components, count = ndimage.label(mask)
        lengths = np.bincount(components.ravel())[1:]
        observed = ndimage.find_objects(components)
        biggest = np.argsort(lengths)[-3:][::-1]
        for j in biggest:
            a, b = observed[j]
            if lengths[j] < 15:
                continue
            native_box = Box(box.x + b.start, box.y + a.start, b.stop - b.start, a.stop - a.start)
            report.outline(native_box, swatch.label, "cyan" if lab % 2 == 0 else "magenta")
    report.value.update(source_role=role, swatches=[item.dump() for item in group],
                        match_radius=limit, margin=margin)
    report.notes.append("Pixels with too little separation from a second reference remain unassigned.")
    return report, {role}


def color_line(sources, setup):
    source = sources["reference"]
    opts = setup.options
    white = _white(source, opts)
    color_white = white[0] if white else None
    half = opts.integer("color_profile_width", 3, 0, 24)
    line, x, y = line_grid(*setup.line, half)
    a, live = sample(source, x, y, rgb=True)
    box = setup.box
    live &= (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
    lab = relative_lab(a, color_white)
    chosen = relative_lab(_selected_color(opts), color_white)
    distance = np.linalg.norm(lab - chosen, axis=-1)
    traces = []
    for j in range(3):
        wave, n = masked_mean(lab[..., j], live)
        traces.append(wave)
    delta, n = masked_mean(distance, live)
    total = require_support(n > 0, 5, "The line lacks original color samples.")
    report = Reading("colorline", "Relative color profile", box)
    report.metric("Original stations on line", total)
    report.metric("Line span", scalar(line[-1]), "px")
    report.metric("Median relative color distance", describe(delta)["median"])
    report.metric("Maximum observed relative color distance", scalar(np.nanmax(delta)))
    report.segment(setup.line, "Color traverse", "cyan")
    for name, values in zip(("L*", "a*", "b*", "Relative distance"), [*traces, delta]):
        report.curve(name, line, values, "relative")
    for i in range(0, len(n), max(1, ceil(len(n) / 140))):
        report.rows.append({"Along px": scalar(line[i]), "Along mm": setup.mm(line[i]),
                            "X": scalar(x[half, i]), "Y": scalar(y[half, i]), "Original support": int(n[i]),
                            "L*": scalar(traces[0][i]), "a*": scalar(traces[1][i]), "b*": scalar(traces[2][i]),
                            "Color distance": scalar(delta[i])})
    report.notes.append("Samples are transformed on the original RGB before averages are made.")
    report.value.update(role="reference", profile_half_width=half, white_type="paper" if white else "D65")
    return report, {"reference"}


def paper_cast(sources, setup):
    source, box, role = _source(sources, setup)
    opts = setup.options
    rgb, valid = source.local(box)
    size = require_support(valid, 30, "The paper cast read requires a visible unprinted crop.")
    light = relative_lab(rgb)
    gate = opts.number("cast_light_gate", 62, 10, 99)
    eligible = valid & (light[..., 0] >= gate)
    count = require_support(eligible, 20, "The crop does not contain enough bright paper pixels.")
    labs = light[eligible]
    center = np.median(labs, axis=0)
    distances = np.hypot(labs[:, 1], labs[:, 2])
    reading = Reading("cast", "Paper color cast", box)
    reading.metric("Likely paper samples", count)
    reading.metric("Above brightness threshold", scalar(count * 100 / size, 2), "%")
    reading.metric("Paper lightness median", scalar(center[0]))
    reading.metric("Median chroma", scalar(np.median(distances)))
    reading.metric("Yellow–blue component", scalar(center[2]))
    for i, j, native in grid_boxes(box, 4, 4):
        tile = native.translated(-box.x, -box.y)
        inside = eligible[tile.slices]
        local = light[tile.slices][inside]
        m = np.median(local, axis=0) if len(local) >= 5 else [None] * 3
        reading.rows.append({"Row": i + 1, "Column": j + 1, "Bright pixels": len(local),
                             "L*": scalar(m[0]), "a*": scalar(m[1]), "b*": scalar(m[2])})
        if m[2] is not None and abs(m[2] - center[2]) >= 3:
            reading.outline(native, "", "magenta")
    reading.value.update(source_role=role, luminance_floor=gate)
    reading.notes.append("Only bright original pixels contribute. Comparing this with a different paper requires the same camera conditions.")
    return reading, {role}
