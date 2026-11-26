"""Inspect native guide marks and physical clearance for a printing frame."""

from dataclasses import dataclass
from math import atan2, degrees, hypot
from itertools import combinations

import numpy as np
from scipy import ndimage

from .calibration import PhysicalFrame
from .model import BenchError, Box, Point, Reading, describe, require_support, scalar
from .pixels import coordinate_grid, line_grid, masked_mean, sample


@dataclass(frozen=True)
class Side:
    title: str
    start: Point
    end: Point
    expected: float | None = None

    @property
    def length(self):
        return self.start.distance(self.end)

    @property
    def normal(self):
        length = self.length
        return (self.start.y - self.end.y) / length, (self.end.x - self.start.x) / length

    def middle(self):
        return Point((self.start.x + self.end.x) / 2, (self.start.y + self.end.y) / 2)


def _input_sides(source, setup, expected=None):
    if "frame_corners" in setup.options.values:
        corners = setup.options.points("frame_corners", 4, 4)
    else:
        corners = setup.box.corners
    names = ("Top", "Trailing side", "Bottom", "Leading side")
    edges = [Side(label, a, b, expected[i] if expected else None) for i, (label, a, b) in enumerate(
        zip(names, corners, [*corners[1:], corners[0]]))]
    if any(edge.length < 6 for edge in edges):
        raise BenchError("The four frame edges need at least six original pixels.")
    if not all(p.visible(source.width, source.height) for p in corners):
        raise BenchError("Mark the four frame corners on the reference original.")
    ww = [edge.normal for edge in edges]
    determinants = [x * v - y * u for (x, y), (u, v) in zip(ww, [*ww[1:], ww[0]])]
    if not min(determinants) > 0 and not max(determinants) < 0:
        raise BenchError("Mark the frame corners in order around a convex frame.")
    return edges


def _side_luminance(source, side, work, half, steps):
    t, x, y = line_grid(side.start, side.end, half, steps=steps)
    values, live = sample(source, x, y)
    live &= (x >= work.x) & (x < work.right) & (y >= work.y) & (y < work.bottom)
    return t, x, y, values, live


def register_frame(sources, setup):
    src = sources["reference"]
    opts = setup.options
    width = opts.number("frame_target_width", 125, 1, 800)
    height = opts.number("frame_target_height", 76, 1, 800)
    check = opts.number("frame_side_tolerance", 1.0, 0.01, 40)
    frame = PhysicalFrame.from_scale(setup.scale)
    sides = _input_sides(src, setup, [width, height, width, height])
    errors = []
    read = Reading("frame", "Frame size and skew", setup.box)
    for side in sides:
        sample, transformed = side.middle(), frame.sheet(side.middle())
        radius = max(2, min(6, int(side.length / 12)))
        q = src.raw_pixel(sample, radius)
        a, b = frame.sheet(side.start), frame.sheet(side.end)
        millimeters = hypot(b[0] - a[0], b[1] - a[1])
        error = millimeters - side.expected
        errors.append(error)
        read.segment([side.start, side.end], side.title, "cyan" if abs(error) <= check else "magenta")
        read.rows.append({"Side": side.title, "Requested mm": side.expected, "Actual mm": scalar(millimeters),
                          "Difference mm": scalar(error), "Middle in source": sample.dump(),
                          "Middle in sheet mm": [scalar(t) for t in transformed],
                          "Source samples near middle": q["support"]})
    top, right, bottom, left = sides
    p00, p01, p11, p10 = top.start, top.end, right.end, bottom.end
    direction = top.start.direction_to(top.end)
    angle_other = bottom.end.direction_to(bottom.start)
    skew = (angle_other - direction + 90) % 180 - 90
    read.metric("Top and bottom direction difference", scalar(skew), "°")
    read.metric("Diagonal mismatch", scalar(abs(p00.distance(p11) - p01.distance(p10)) * frame.scale), "mm")
    read.metric("Largest absolute side difference", scalar(max(abs(e) for e in errors)), "mm")
    read.metric("Sides out of tolerance", sum(abs(e) > check for e in errors))
    read.value.update(frame_corners=[edge.start.dump() for edge in sides],
                      size_mm=[width, height], side_tolerance=check)
    read.notes.append("Confirm the paper lies flat before using these physical comparisons.")
    return read, {"reference"}


def edge_margin(sources, setup):
    src = sources["reference"]
    opts = setup.options
    edges = _input_sides(src, setup)
    reach = opts.integer("press_margin_reach", 12, 2, 90)
    bins = opts.integer("press_margin_stations", 18, 3, 80)
    threshold = opts.number("press_margin_luma", .46, .02, .95)
    side = opts.choice("press_margin_side", "inside", ("inside", "outside"))
    signed = 1 if side == "inside" else -1
    if edges[0].normal[0] * edges[1].normal[1] - edges[0].normal[1] * edges[1].normal[0] < 0:
        signed = -signed
    output = Reading("margin", "Press edge ink clearance", setup.box)
    minima = []
    for edge in edges:
        t, x, y, values, valid = _side_luminance(src, edge, src.bounds, reach, bins + 2)
        offsets = np.arange(-reach, reach + 1)
        relevant = (offsets * signed) >= 0
        distances = np.abs(offsets[relevant])
        relevant_idx = np.flatnonzero(relevant)
        if signed < 0:
            relevant_idx = relevant_idx[::-1]
            distances = distances[::-1]
        checked, blocked = 0, 0
        observed = []
        for column in range(1, len(t) - 1):
            data = relevant_idx[valid[relevant_idx, column]]
            if len(data) <= 2:
                continue
            first = relevant_idx[0]
            if not valid[first, column]:
                continue
            checked += 1
            window = relevant_idx[valid[relevant_idx, column] & (values[relevant_idx, column] <= threshold)]
            if not len(window):
                continue
            idx = window[0]
            last = int(np.flatnonzero(relevant_idx == idx)[0])
            if not np.all(valid[relevant_idx[:last + 1], column]):
                blocked += 1
                continue
            measured = distances[last]
            original = Point(x[idx, column], y[idx, column])
            observed.append((int(measured), original))
        output.segment([edge.start, edge.end], edge.title, "cyan")
        if observed:
            distance, point = min(observed, key=lambda spot: spot[0])
            minima.append(distance)
            output.dot(point, f"{distance}px", "magenta", 3)
        else:
            distance, point = None, None
        output.rows.append({"Edge": edge.title, "Measured stations": checked, "First ink found": len(observed),
                            "Unknown before ink": blocked, "Nearest ink px": distance,
                            "Nearest ink mm": setup.mm(distance), "Original ink point": point.dump() if point else None})
    output.metric("Closest recorded ink", min(minima) if minima else None, "px")
    output.metric("Closest recorded ink", setup.mm(min(minima)) if minima else None, "mm")
    output.metric("Transverse reach", reach, "px")
    output.metric("Image side measured", side)
    output.value.update(side=side, support_reach=reach, cutoff=threshold)
    output.notes.append("A missing interval before an ink point prevents that station from certifying a clearance.")
    return output, {"reference"}


def fiducial_axis(sources, setup):
    src = sources["reference"]
    opts = setup.options
    positions = opts.points("fiducial_points", 2, 24) if "fiducial_points" in opts.values else [*setup.line]
    if not all(p.visible(src.width, src.height) for p in positions):
        raise BenchError("All fiducials must lie on the source original.")
    amount = opts.number("fiducial_luma", .43, 0.03, .95)
    radius = opts.integer("fiducial_radius", 8, 2, 45)
    strong = []
    reread = []
    for i, point in enumerate(positions, start=1):
        x, y = round(point.x), round(point.y)
        a = max(0, x - radius)
        b = max(0, y - radius)
        region = Box(a, b, min(src.width, x + radius + 1) - a, min(src.height, y + radius + 1) - b)
        gray = src.gray[region.slices]
        valid = src.valid[region.slices]
        label = {"Fiducial": i, "Selected original": point.dump(), "Support %": scalar(np.mean(valid) * 100, 1)}
        made = valid & (gray <= amount)
        if np.count_nonzero(made) < 5:
            label.update({"Refined original": None, "Ink count": int(np.count_nonzero(made))})
            reread.append(label)
            continue
        yy, xx = np.where(made)
        weight = (1 - gray[made]).astype(float)
        found_x = a + float(np.average(xx, weights=weight))
        found_y = b + float(np.average(yy, weights=weight))
        target = Point(found_x, found_y)
        strong.append((i, target))
        label.update({"Refined original": target.dump(), "Ink count": len(xx),
                      "Click displacement": scalar(target.distance(point))})
        reread.append(label)
    if len(strong) < 2:
        raise BenchError("Two source marks need direct dark pixel evidence within their windows.")
    coords = np.array([[p.x, p.y] for _, p in strong])
    center = coords.mean(axis=0)
    raw = coords - center
    _, singular, components = np.linalg.svd(raw, full_matrices=False)
    if singular[0] < 3:
        raise BenchError("Use separated fiduciary marks to read the straight edge.")
    direction = components[0]
    if np.dot(direction, raw[-1] - raw[0]) < 0:
        direction = -direction
    shifts = raw @ direction
    residual = raw @ np.array([-direction[1], direction[0]])
    a = center + direction * shifts.min()
    b = center + direction * shifts.max()
    report = Reading("fidaxis", "Press fiducial line", setup.box)
    report.segment([Point(*a), Point(*b)], "Printed fiducial alignment", "cyan")
    report.metric("Resolved original fiducials", len(strong))
    report.metric("Fiducial span", scalar(shifts.max() - shifts.min()), "px")
    report.metric("Fiducial span", setup.mm(shifts.max() - shifts.min()), "mm")
    report.metric("Axis angle", scalar(degrees(atan2(direction[1], direction[0]))), "°")
    report.metric("Maximum perpendicular error", scalar(np.max(abs(residual))), "px")
    for (i, point), t, err in zip(strong, shifts, residual):
        reread[i - 1].update({"Projected along axis px": scalar(t - shifts.min()), "Residual px": scalar(err),
                             "Residual mm": setup.mm(err)})
        report.dot(point, str(i), "magenta")
    report.rows.extend(reread)
    report.value.update(original_axis=[Point(*a).dump(), Point(*b).dump()], count=len(strong))
    report.notes.append("This reads marked small dark shapes. It does not assign correspondent IDs in a second plate.")
    return report, {"reference"}


def ink_dryness(sources, setup):
    src = sources["reference"]
    opts = setup.options
    box = setup.box
    if box.area > 800_000:
        raise BenchError("Narrow the actual film area before checking fine ink spread.")
    threshold = opts.number("dry_check_luma", .49, .02, .95)
    bridge_width = opts.integer("dry_zone_width", 4, 1, 28)
    source = src.gray[box.slices]
    original = src.valid[box.slices]
    unbroken = ndimage.distance_transform_edt(np.pad(original, 1))[1:-1, 1:-1] > bridge_width + 1
    require_support(unbroken, 20, "The film needs enough fully supported local margin regions.")
    area = (source <= threshold) & original
    ink_side = ndimage.distance_transform_edt(np.pad(area, 1))[1:-1, 1:-1]
    blank_side = ndimage.distance_transform_edt(~area)
    inside = area & unbroken & (ink_side <= bridge_width)
    outside = ~area & unbroken & (blank_side <= bridge_width)
    before = source[inside]
    after = source[outside]
    a, b = describe(before), describe(after)
    result = Reading("halos", "Ink edge halo read", box)
    result.metric("Clear-area neighbor samples", len(after))
    result.metric("Ink boundary samples", len(before))
    result.metric("Ink-side median", a["median"])
    result.metric("Clear-side median", b["median"])
    for i in range(1, bridge_width + 1):
        a = inside & (ink_side > i - 1) & (ink_side <= i)
        b = outside & (blank_side > i - 1) & (blank_side <= i)
        result.rows.append({"Boundary distance bucket px": i, "Boundary distance mm": setup.mm(i),
                            "Ink-side pixels": int(np.count_nonzero(a)),
                            "Paper-side pixels": int(np.count_nonzero(b)),
                            "Ink side luma": describe(source[a])["median"],
                            "Paper side luma": describe(source[b])["median"]})
    result.value.update(limit=threshold, reach=bridge_width)
    result.notes.append("Distances use only source-supported sides of the thresholded ink footprint. The observed halo is a relative image reading.")
    return result, {"reference"}
