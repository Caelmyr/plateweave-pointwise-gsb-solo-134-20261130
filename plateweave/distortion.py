"""Local geometric checks on the actual film and the ruled press targets."""

from math import atan2, degrees, hypot

import numpy as np
from scipy import ndimage

from .model import BenchError, Box, Point, Reading, describe, require_support, scalar
from .pixels import line_grid, sample


def _edge_metrics(xx, yy):
    x, y = np.asarray(xx, dtype=float), np.asarray(yy, dtype=float)
    reference = [x.mean(), y.mean()]
    coordinates = np.column_stack((x - reference[0], y - reference[1]))
    _, spread, directions = np.linalg.svd(coordinates, full_matrices=False)
    if spread[0] < 8:
        raise BenchError("Edges must cover a visible original span.")
    along, normal = directions[0], directions[1]
    if np.dot(along, coordinates[-1] - coordinates[0]) < 0:
        along = -along
    if along[0] * normal[1] - along[1] * normal[0] < 0:
        normal = -normal
    on_axis = coordinates @ along
    off_axis = coordinates @ normal
    return reference, along, on_axis, off_axis


def ruled_edge(sources, setup):
    source = sources["reference"]
    opts = setup.options
    radius = opts.integer("rule_search_width", 8, 2, 30)
    count = opts.integer("rule_stations", 30, 6, 135)
    mode = opts.choice("rule_edge_direction", "falling", ("falling", "rising"))
    minimum = opts.number("rule_min_slope", .18, .01, .8)
    tt, xs, ys = line_grid(*setup.line, radius, steps=count)
    gray, valid = sample(source, xs, ys)
    box = setup.box
    have = valid & (xs >= box.x) & (xs < box.right) & (ys >= box.y) & (ys < box.bottom)
    signal = np.diff(gray, axis=0)
    if mode == "falling":
        signal = -signal
    live = have[:-1] & have[1:]
    signal[~live] = -np.inf
    rank = np.argmax(signal, axis=0)
    strength = signal[rank, np.arange(count)]
    fit_gate = strength >= minimum
    require_support(fit_gate, 4, "The selected guide needs at least four supported edge stations.")
    selected_x = (xs[rank, np.arange(count)] + xs[rank + 1, np.arange(count)]) / 2
    selected_y = (ys[rank, np.arange(count)] + ys[rank + 1, np.arange(count)]) / 2
    ref, trend, along, residual = _edge_metrics(selected_x[fit_gate], selected_y[fit_gate])
    low = ref + trend * np.min(along)
    high = ref + trend * np.max(along)
    positions = np.full(len(tt), np.nan)
    positions[fit_gate] = residual
    result = Reading("ruledge", "Ruled edge straightness", box)
    result.metric("Measured edge stations", int(np.count_nonzero(fit_gate)))
    result.metric("Missing or weak", int(np.count_nonzero(~fit_gate)))
    result.metric("Fitted edge direction", scalar(degrees(atan2(trend[1], trend[0]))), "°")
    result.metric("RMS straightness error", scalar(np.sqrt(np.mean(residual ** 2))), "px")
    result.metric("Peak-to-valley deviation", scalar(np.ptp(residual)), "px")
    result.metric("Peak-to-valley deviation", setup.mm(np.ptp(residual)), "mm")
    result.segment([Point(*low), Point(*high)], "Fitted edge", "cyan")
    result.segment(setup.line, "Initial guide", "blue")
    for i, t in enumerate(tt):
        xy = Point(selected_x[i], selected_y[i])
        if fit_gate[i]:
            result.dot(xy, "", "magenta", 2)
        result.rows.append({"Along px": scalar(t), "Evidence X": scalar(xy.x) if fit_gate[i] else None,
                            "Evidence Y": scalar(xy.y) if fit_gate[i] else None,
                            "Strongest signed edge": scalar(strength[i]), "Straightness residual px": scalar(positions[i])})
    result.curve("Signed straightness error", tt, positions, "px")
    result.value.update(guide=setup.dump()["line_start"], edge_direction=mode, contrast_gate=minimum)
    result.notes.append("Each station independently measures a signed original edge within the guide. A missing or weak edge has no residual.")
    return result, {"reference"}


def _target_grid(opts, source):
    width = opts.integer("target_columns", 3, 2, 9)
    height = opts.integer("target_rows", 3, 2, 9)
    pts = opts.points("grid_points", width * height, width * height)
    if not all(p.visible(source.width, source.height) for p in pts):
        raise BenchError("Every selected grid position must be on the reference original.")
    return width, height, pts


def square_grid(sources, setup):
    src = sources["reference"]
    opts = setup.options
    width, height, pts = _target_grid(opts, src)
    data = np.array([[p.x, p.y] for p in pts]).reshape(height, width, 2)
    opaque = np.asarray([src.raw_pixel(p)["valid"] for p in pts]).reshape(height, width)
    wanted_x = opts.number("target_period_x", 45, .1, 600)
    wanted_y = opts.number("target_period_y", 43, .1, 600)
    accepted = []
    factors = [[], []]
    read = Reading("gridline", "Measured press grid", setup.box)
    for dr, dc, need, name in ((0, 1, wanted_x, "Horizontal"), (1, 0, wanted_y, "Vertical")):
        for r in range(height - dr):
            for c in range(width - dc):
                p, q = pts[r * width + c], pts[(r + dr) * width + c + dc]
                length = p.distance(q)
                valid = bool(opaque[r, c] and opaque[r + dr, c + dc] and length > 2)
                ratio = need / length if valid else None
                if valid:
                    axis = 0 if dc else 1
                    factors[axis].append(ratio)
                    accepted.append(length)
                    read.segment([p, q], "", "cyan" if dc else "blue")
                read.rows.append({"Axis": name, "Start row": r + 1, "Start column": c + 1,
                                  "First original": p.dump(), "Second original": q.dump(),
                                  "Length px": scalar(length) if valid else None,
                                  "Measured scale mm/px": scalar(ratio, 8)})
    if not accepted:
        raise BenchError("The target grid has no evidenced pair of neighboring marks.")
    angles = []
    for r in range(height - 1):
        for c in range(width - 1):
            if not (opaque[r, c] and opaque[r + 1, c] and opaque[r, c + 1]):
                continue
            h = data[r, c + 1] - data[r, c]
            v = data[r + 1, c] - data[r, c]
            product = np.linalg.norm(h) * np.linalg.norm(v)
            if product > 8:
                a = np.clip(h @ v / product, -1, 1)
                angles.append(float(np.degrees(np.arccos(a))))
    read.metric("Measured neighboring lengths", len(accepted))
    read.metric("Median horizontal scale", describe(factors[0])["median"], "mm/px")
    read.metric("Median vertical scale", describe(factors[1])["median"], "mm/px")
    read.metric("Measured corner angles", len(angles))
    read.metric("Median corner angle", describe(angles)["median"], "°")
    read.value.update(target_rows=height, target_columns=width, physical_period=[wanted_x, wanted_y])
    read.notes.append("The check uses the marked original intersections and the supplied physical periods in each direction.")
    return read, {"reference"}


def skew_histogram(sources, setup):
    src = sources["reference"]
    opts = setup.options
    box = setup.box
    if box.area > 490_000:
        raise BenchError("Limit the skew distribution to 490,000 native pixels.")
    luminance, valid = src.gray[box.slices], src.valid[box.slices]
    support = ndimage.binary_erosion(valid, iterations=1)
    require_support(support, 25, "The skew distribution needs an original luminance field.")
    sigma = opts.number("skew_sigma", 1.1, .4, 4)
    fill = np.where(valid, luminance, np.median(luminance[valid]))
    dx = ndimage.gaussian_filter(fill, sigma, order=(0, 1))
    dy = ndimage.gaussian_filter(fill, sigma, order=(1, 0))
    sq = np.hypot(dx, dy)
    gate = opts.number("skew_slope_gate", .09, .012, .45)
    accepted = support & (sq >= gate)
    count = require_support(accepted, 14, "Too few strongly supported gradients under the chosen threshold.")
    angles = (np.degrees(np.arctan2(dy[accepted], dx[accepted])) - 90) % 180
    magnitudes = sq[accepted]
    bins = opts.integer("skew_bins", 36, 9, 90)
    edges = np.linspace(0, 180, bins + 1)
    histogram, _ = np.histogram(angles, bins=edges, weights=magnitudes)
    accepted_count, _ = np.histogram(angles, bins=edges)
    centers = (edges[1:] + edges[:-1]) / 2
    signal = np.asarray(histogram, dtype=float) / np.maximum(np.sum(histogram), 1e-5)
    selected = np.argsort(signal)[::-1][:4]
    report = Reading("inkangles", "Directional ink structure", box)
    report.metric("Strong original gradients", count, "px²")
    report.metric("Leading edge direction", scalar(centers[selected[0]], 2), "°")
    report.metric("Leading share of signal", scalar(signal[selected[0]] * 100, 2), "%")
    report.curve("Weighted printed edge orientation", centers, signal * 100, "%")
    center = Point(box.x + box.width / 2, box.y + box.height / 2)
    reach = min(box.height, box.width) / 4
    for i in selected:
        angle = np.radians(centers[i])
        a, b = reach * np.cos(angle), reach * np.sin(angle)
        report.segment([center.shove(-a, -b), center.shove(a, b)], "", "cyan" if i == selected[0] else "blue")
        report.rows.append({"Main direction °": scalar(centers[i]), "Source gradients": int(accepted_count[i]),
                            "Signal share %": scalar(signal[i] * 100, 2)})
    report.value.update(angle_stride=180 / bins, slope_gate=gate)
    report.notes.append("Directions are those of visible image edges and are reported modulo 180 degrees.")
    return report, {"reference"}
