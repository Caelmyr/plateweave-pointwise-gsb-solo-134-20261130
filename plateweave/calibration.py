"""Original scales, test-target measurements and sheet geometry."""

from dataclasses import dataclass
from math import hypot, log10

import numpy as np

from .model import BenchError, Box, Point, Reading, describe, require_support, scalar
from .pixels import gaussian_supported, line_grid, masked_mean, sample


@dataclass(frozen=True)
class PhysicalFrame:
    ox: float
    oy: float
    ux: float
    uy: float
    vx: float
    vy: float
    scale: float

    @classmethod
    def from_scale(cls, scale):
        if scale is None:
            raise BenchError("Mark a known length on the original before using physical sheet dimensions.")
        distance = scale.origin.distance(scale.end)
        ux = (scale.end.x - scale.origin.x) / distance
        uy = (scale.end.y - scale.origin.y) / distance
        return cls(scale.origin.x, scale.origin.y, ux, uy, -uy, ux, scale.mm_per_pixel)

    def sheet(self, point):
        x, y = point.x - self.ox, point.y - self.oy
        return (x * self.ux + y * self.uy) * self.scale, (x * self.vx + y * self.vy) * self.scale

    def original(self, x, y):
        u, v = x / self.scale, y / self.scale
        return Point(self.ox + self.ux * u + self.vx * v, self.oy + self.uy * u + self.vy * v)


def line_level(source, start, end, width):
    pos, xs, ys = line_grid(start, end, width)
    values, mask = sample(source, xs, ys)
    mean, count = masked_mean(values, mask)
    return pos, xs[width], ys[width], mean, count


def _band_span(mark_counts, margin, windows):
    y0 = margin
    y1 = len(mark_counts) - margin
    edges = np.linspace(y0, y1, windows + 1, dtype=int)
    return zip(edges[:-1], edges[1:])


def physical_scale(sources, setup):
    src = sources["reference"]
    f = PhysicalFrame.from_scale(setup.scale)
    opts = setup.options
    left, right = setup.line
    uncertainty = opts.number("placement_uncertainty", 0.5, 0, 10)
    distance = left.distance(right)
    span_px = setup.scale.origin.distance(setup.scale.end)
    span_mm = setup.scale.length_mm
    low = max(0, distance - uncertainty * 2) * span_mm / (span_px + uncertainty * 2)
    high = (distance + uncertainty * 2) * span_mm / (span_px - uncertainty * 2) if span_px > 2 * uncertainty else None
    reading = Reading("scale", "Physical ruler", setup.box)
    reading.metric("Original ruler length", scalar(span_px), "px")
    reading.metric("Known ruler length", span_mm, "mm")
    reading.metric("Physical scale", scalar(setup.scale.mm_per_pixel, 8), "mm/px")
    reading.metric("Measured line", setup.mm(distance), "mm")
    reading.metric("Lower endpoint estimate", scalar(low), "mm")
    reading.metric("Upper endpoint estimate", scalar(high), "mm")
    reading.segment([setup.scale.origin, setup.scale.end], "Known ruler", "cyan")
    reading.segment([left, right], "Measured span", "magenta")
    for label, point in (("Ruler start", setup.scale.origin), ("Ruler end", setup.scale.end),
                         ("Span start", left), ("Span end", right)):
        x_mm, y_mm = f.sheet(point)
        read = src.raw_pixel(point)
        reading.rows.append({"Point": label, "Original X": point.x, "Original Y": point.y,
                             "Sheet X mm": scalar(x_mm), "Sheet Y mm": scalar(y_mm), "Opaque": read["valid"],
                             "Local luma": read["luma"]})
    reading.value.update(scale=setup.scale.dump(), adoptable_as=["scale"])
    reading.notes.append("This scale assumes a flat image at constant magnification. The range covers clicked endpoint placement.")
    return reading, {"reference"}


def control_strip(sources, setup):
    """Read explicitly arranged tone steps from the original selected strip."""
    opts = setup.options
    role = opts.choice("source_role", "reference", tuple(sources))
    source = sources[role]
    options_box = opts.values.get("moving_box")
    box = setup.box if role == "reference" else Box.parse(options_box, source.width, source.height)
    vals = source.gray[box.slices]
    mask = source.valid[box.slices]
    steps = opts.integer("tone_steps", 7, 3, 25)
    vertical = opts.choice("strip_direction", "horizontal", ("horizontal", "vertical")) == "vertical"
    paper_white = opts.number("strip_white", 0.95, 0.12, 1)
    margin = opts.integer("strip_margin", 2, 0, 20)
    vals = vals if vertical else vals.T
    mask = mask if vertical else mask.T
    if vals.shape[0] - 2 * margin < steps * 4 or vals.shape[1] < 4:
        raise BenchError("Make the control strip large enough for original non-overlapping swatches.")
    levels = []
    nominal = np.linspace(0, 100, steps)
    usable = 0
    reading = Reading("strip", "Tone control strip", box)
    for k, (a, b) in enumerate(_band_span(vals, margin, steps)):
        skip = min(3, max(1, (b - a) // 5))
        patch = vals[a + skip:b - skip, 1:-1]
        valid = mask[a + skip:b - skip, 1:-1]
        count = np.count_nonzero(valid)
        fraction = float(np.mean(valid))
        info = describe(patch[valid]) if count >= 9 and fraction >= 0.6 else describe([])
        m = info["median"]
        density = scalar(-log10(max(m, 1e-4) / paper_white)) if m is not None else None
        levels.append(np.nan if density is None else density)
        usable += density is not None
        xy = Point(box.x + box.width / 2, box.y + (a + b - 1) / 2) if vertical else Point(
            box.x + (a + b - 1) / 2, box.y + box.height / 2)
        reading.dot(xy, f"{nominal[k]:.0f}%", "cyan" if density is not None else "gray", 3)
        reading.rows.append({"Nominal %": scalar(nominal[k]), "Luma": m, "Density": density,
                             "Luma p10": info["p10"], "Luma p90": info["p90"],
                             "Original X": scalar(xy.x), "Original Y": scalar(xy.y),
                             "Visible %": scalar(fraction * 100, 1)})
    if usable < 3:
        raise BenchError("At least three real swatches are needed for evaluating the strip.")
    levels = np.asarray(levels)
    adjacent = np.diff(levels)
    reading.metric("Measured steps", usable)
    reading.metric("Decreasing adjacent steps", int(np.sum(adjacent < -0.03)))
    reading.metric("Maximum density", scalar(np.nanmax(levels)))
    reading.curve("Measured optical density", nominal, levels, "density")
    reading.notes.append("Positions use the selected strip and the stated step count. Missing swatches are gaps in the curve.")
    reading.value.update(step_rows=reading.rows, source_role=role)
    return reading, {role}


def square_check(sources, setup):
    src = sources["reference"]
    pts = setup.options.points("square-corners", 4, 4) if "square-corners" in setup.options.values else setup.box.corners
    wanted = setup.options.number("target_side_mm", 40, 0.01, 2000)
    if not all(pt.visible(src.width, src.height) and src.raw_pixel(pt)["valid"] for pt in pts):
        raise BenchError("All four check card corners require real source evidence.")
    vectors = [b.shove(-a.x, -a.y) for a, b in zip(pts, [*pts[1:], pts[0]])]
    sides = [hypot(vector.x, vector.y) for vector in vectors]
    if min(sides) < 5:
        raise BenchError("Use four separated corners ordered around the physical target.")
    turns = [a.x * b.y - a.y * b.x for a, b in zip(vectors, [*vectors[1:], vectors[0]])]
    if not (min(turns) > 0 or max(turns) < 0):
        raise BenchError("Choose a non-crossing convex sequence of four card corners.")
    angles = []
    reading = Reading("square", "Target squareness", setup.box)
    for k, (a, b) in enumerate(zip(vectors, [*vectors[1:], vectors[0]])):
        cross = a.x * b.x + a.y * b.y
        angle = float(np.degrees(np.arccos(np.clip(-cross / (sides[k] * sides[(k + 1) % 4]), -1, 1))))
        angles.append(angle)
        reading.dot(pts[k], str(k + 1), "cyan", 4)
        reading.rows.append({"Side": k + 1, "Length px": scalar(sides[k]), "Length mm": setup.mm(sides[k]),
                             "Local mm per pixel": scalar(wanted / sides[k], 8),
                             "Angle at next corner": scalar(angle, 3)})
    d = [pts[0].distance(pts[2]), pts[1].distance(pts[3])]
    reading.metric("Mean measured side", scalar(np.mean(sides)), "px")
    reading.metric("Max departure from 90°", scalar(np.max(np.abs(np.array(angles) - 90))), "°")
    reading.metric("Diagonal difference", scalar(abs(d[0] - d[1])), "px")
    reading.metric("Side scale spread", scalar(max(wanted / v for v in sides) - min(wanted / v for v in sides), 8), "mm/px")
    reading.segment(pts, "Source card", "cyan", closed=True)
    reading.segment([pts[0], pts[2]], "Diagonal", "magenta")
    reading.segment([pts[1], pts[3]], "Diagonal", "magenta")
    reading.notes.append("The check reports variation. It does not deform the photograph.")
    return reading, {"reference"}


def ruler_contrast(sources, setup):
    src = sources["reference"]
    opts = setup.options
    blur = opts.number("tick_blur", 1, 0.3, 8)
    half = opts.integer("tick_band", 2, 0, 15)
    base, xs, ys, intensity, count = line_level(src, *setup.line, half)
    live = np.isfinite(intensity)
    require_support(live, 10, "The ruler line needs at least ten actual samples.")
    filtered, valid = gaussian_supported(intensity, live, blur, 0.65)
    slope = np.r_[0.0, np.diff(filtered)]
    measured = np.abs(slope[np.isfinite(slope)])
    if not len(measured):
        raise BenchError("The ruler line does not contain a continuous usable region.")
    gate = opts.number("tick_change", 0.075, 0.005, 0.7)
    candidates = np.flatnonzero((np.abs(slope) >= gate) & valid)
    used = []
    reading = Reading("ruler", "Ruler contrast", setup.box)
    for i in sorted(candidates, key=lambda k: -abs(slope[k])):
        if any(abs(i - j) < 3 for j in used):
            continue
        used.append(i)
        if len(used) >= 100:
            break
    for k in sorted(used):
        xy = Point(xs[k], ys[k])
        reading.dot(xy, "", "magenta", 2)
        reading.rows.append({"Along px": scalar(base[k]), "Along mm": setup.mm(base[k]),
                             "Original X": scalar(xy.x), "Original Y": scalar(xy.y),
                             "Signed luma step": scalar(slope[k]), "Support": int(count[k])})
    reading.metric("Transitions above threshold", len(used))
    reading.metric("Median absolute contrast", scalar(np.median(measured)))
    reading.metric("Supported line stations", int(np.count_nonzero(live)))
    reading.curve("Measured luma", base, intensity, "luma")
    reading.curve("Signed luma step", base, slope, "luma")
    reading.notes.append("The line reports dark and light transitions without assigning printed tick numbers.")
    return reading, {"reference"}
