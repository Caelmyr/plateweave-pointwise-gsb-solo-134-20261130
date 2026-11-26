"""Matched physical press controls for source and plate release review."""

from itertools import combinations
from math import atan2, degrees, hypot

import numpy as np
from scipy import ndimage

from .model import BenchError, Box, Point, Reading, describe, require_support, scalar
from .paper import grid_boxes
from .pixels import indices, line_grid, luminance, masked_mean, sample
from .separations import joint_support, layers


def _similarity_band(layer, other, minimum, maximum):
    src = layer.hard(minimum)
    dst = other.hard(minimum)
    joint = layer.support & other.support
    available = ndimage.distance_transform_edt(np.pad(joint, 1))[1:-1, 1:-1] > maximum
    outside = ~src & joint
    if not np.any(dst & joint) or not np.any(src & joint):
        zeros = np.zeros(src.shape, dtype=bool)
        return zeros, np.full(src.shape, np.nan), available
    dd = ndimage.distance_transform_edt(~(dst & joint))
    thin = src & ~ndimage.binary_erosion(src)
    proximity = thin & available & (dd > 0) & (dd <= maximum)
    return proximity, dd, available


def boundary_risk(job, sources, setup, adopted, paper):
    opts = setup.options
    if setup.box.area > 420_000:
        raise BenchError("Limit plate boundary risk to 420,000 reference pixels.")
    color = layers(job, sources, setup, adopted, sampled_paper=paper)
    if len(color) < 2:
        raise BenchError("Boundary risk compares at least two attached films.")
    gate = opts.number("plate_threshold", .42, .02, .98)
    px = opts.number("trap_distance_px", 4, .5, 25)
    result = Reading("traps", "Inter-plate boundary risk", setup.box)
    minima = []
    flagged = 0
    usable = 0
    for first, second in combinations(color, 2):
        a, ad, am = _similarity_band(first, second, gate, px)
        b, bd, bm = _similarity_band(second, first, gate, px)
        known = int(np.count_nonzero(am & bm))
        usable += known
        coords_a = np.argwhere(a)
        coords_b = np.argwhere(b)
        support_rows = [len(coords_a), len(coords_b)]
        count = sum(support_rows)
        flagged += count
        pool = np.r_[ad[a], bd[b]]
        stats = describe(pool)
        minima.extend(pool.tolist())
        result.rows.append({"Plate pair": f"{first.title} / {second.title}", "Edges with close gap": count,
                            "Mean gap px": stats["mean"], "Gap p10 px": stats["p10"],
                            "Gap p10 mm": setup.mm(stats["p10"]), "Supported neighborhood px²": known})
        for coords, distances in ((coords_a, ad), (coords_b, bd)):
            if not len(coords):
                continue
            source_y, source_x = coords[np.argmin(distances[coords[:, 0], coords[:, 1]])]
            q = Point(setup.box.x + source_x, setup.box.y + source_y)
            result.dot(q, "", "magenta", 4)
    result.metric("Close boundary detections", flagged)
    result.metric("Paired original support", usable, "px²")
    result.metric("Minimum shared supported gap", scalar(min(minima, default=None)), "px")
    result.metric("Search width", px, "px")
    result.value.update(plate_roles=[p.role for p in color], maximum_distance=px)
    result.notes.append("This marks close non-overlapping boundaries. A transparent comparison neighborhood does not establish a gap.")
    return result, {p.role for p in color}


def _density_source(sources, setup):
    opts = setup.options
    role = opts.choice("source_role", "reference", tuple(sources))
    src = sources[role]
    box = setup.box if role == "reference" else Box.parse(opts.values.get("moving_box"), src.width, src.height)
    if box.area > 1_200_000:
        raise BenchError("Choose at most 1.2 million native pixels for this tone read.")
    im = src.gray[box.slices]
    support = src.valid[box.slices]
    require_support(support, 28, "The plate tones need enough original source pixels.")
    return src, box, role, im, support


def clipping_report(sources, setup):
    _, box, role, shade, mask = _density_source(sources, setup)
    opts = setup.options
    high = opts.number("white_clip", .98, .5, 1)
    low = opts.number("black_clip", .035, 0, high - .05)
    bands = opts.integer("tone_bands", 24, 8, 80)
    lower = mask & (shade <= low)
    upper = mask & (shade >= high)
    result = Reading("cliptone", "Exposure clipping", box)
    val = shade[mask]
    quantiles = np.percentile(val, [1, 5, 25, 50, 75, 95, 99])
    histogram, bins = np.histogram(val, range=(0, 1), bins=bands)
    plotted = np.array(histogram, dtype=float) * 100 / len(val)
    result.curve("Original luma distribution", (bins[1:] + bins[:-1]) / 2, plotted, "%")
    result.metric("Opaque original pixels", len(val))
    result.metric("Near-black clipping", scalar(np.mean(lower[mask]) * 100, 2), "%")
    result.metric("Near-white clipping", scalar(np.mean(upper[mask]) * 100, 2), "%")
    result.metric("Evidence luma span p1–p99", scalar(quantiles[-1] - quantiles[0]))
    for pct, value in zip((1, 5, 25, 50, 75, 95, 99), quantiles):
        result.rows.append({"Percentile of original": pct, "Luminance": scalar(value, 5)})
    for row, col, cell in grid_boxes(box, 5, 4):
        r = cell.translated(-box.x, -box.y)
        n = np.count_nonzero(mask[r.slices])
        if n >= 8 and (np.count_nonzero(lower[r.slices]) + np.count_nonzero(upper[r.slices])) / n > 0.9:
            result.outline(cell, "", "magenta")
    result.value.update(source_role=role, black_gate=low, white_gate=high)
    result.notes.append("Clipping measures original image data. A printable white part and an overexposed part require physical review.")
    return result, {role}


def group_noise(sources, setup):
    _, box, role, intensity, live = _density_source(sources, setup)
    opts = setup.options
    radius = opts.number("noise_window", 2.2, .6, 12)
    clip = opts.number("noise_warning", .075, .005, .30)
    minimize = opts.number("noise_min_live", .65, .15, 1)
    intended = opts.choice("station_tones", "all", ("all", "paper", "ink"))
    from .pixels import gaussian_supported

    baseline, known = gaussian_supported(intensity, live, radius, .6)
    valid = live & known
    if intended == "paper":
        valid &= baseline >= .65
    elif intended == "ink":
        valid &= baseline <= .49
    residual = intensity - baseline
    result = Reading("noise", "Film grain disturbance", box)
    levels = []
    for row, col, sample_area in grid_boxes(box, 5, 5):
        rect = sample_area.translated(-box.x, -box.y)
        effective = valid[rect.slices]
        known = np.count_nonzero(effective)
        completeness = known / sample_area.area
        if known < 12 or completeness < minimize:
            result.rows.append({"Row": row + 1, "Column": col + 1, "Source condition": "insufficient selected tone",
                                "Visible %": scalar(completeness * 100, 1), "Absolute ripple p90": None})
            continue
        locally = residual[rect.slices][effective]
        p90 = float(np.percentile(abs(locally), 90))
        levels.append(p90)
        result.rows.append({"Row": row + 1, "Column": col + 1, "Source condition": "read",
                            "Visible %": scalar(completeness * 100, 1), "Absolute ripple p90": scalar(p90),
                            "Signed ripple mean": scalar(np.mean(locally))})
        if p90 >= clip:
            result.outline(sample_area, "", "magenta")
    result.metric("Usable areas", len(levels))
    result.metric("Areas above disturbance threshold", sum(v >= clip for v in levels))
    result.metric("Measured median ripple p90", describe(levels)["median"])
    result.metric("Specified tones", intended)
    result.value.update(source_role=role, noise_radius=radius, tone_policy=intended)
    result.notes.append("The estimate includes ink grain and camera variations. It applies only to stations with direct evidence in the chosen tone.")
    return result, {role}


def ink_profile_swatches(sources, setup):
    src = sources["reference"]
    opts = setup.options
    bands = opts.integer("swatch_count", 7, 2, 35)
    half = opts.integer("swatch_half_width", 10, 1, 60)
    margin = opts.number("swatch_inset", .18, 0, .42)
    min_cover = opts.number("swatch_min_support", .65, .2, 1)
    t, x, y = line_grid(*setup.line, half)
    raw, opaque = sample(src, x, y, rgb=True)
    box = setup.box
    opaque &= (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
    n = len(t)
    if n < bands * 5:
        raise BenchError("The press strip needs at least five original line samples per requested swatch.")
    boundaries = np.linspace(0, n, bands + 1, dtype=int)
    reading = Reading("swatches", "Printed control swatches", box)
    kept, pp = [], []
    for i, (first, last) in enumerate(zip(boundaries[:-1], boundaries[1:]), start=1):
        off = round((last - first) * margin)
        left, right = first + off, max(first + off + 1, last - off)
        valid = opaque[:, left:right]
        ref = raw[:, left:right]
        count, fraction = np.count_nonzero(valid), np.mean(valid)
        pt = Point(float(x[half, (left + right) // 2]), float(y[half, (left + right) // 2]))
        if count < 8 or fraction < min_cover:
            rgb, var = [None] * 3, None
            pp.append(np.nan)
        else:
            colors = ref[valid]
            gray = luminance(colors)
            rgb = [scalar(value * 255, 2) for value in np.median(colors, axis=0)]
            var = scalar(np.percentile(gray, 90) - np.percentile(gray, 10))
            pp.append(float(np.median(gray)))
            kept.append(i)
            reading.dot(pt, str(i), "cyan")
        reading.rows.append({"Swatch": i, "Original": pt.dump(), "Samples": int(count),
                             "Support %": scalar(fraction * 100, 1), "Median RGB": rgb, "Luma spread": var})
    reading.metric("Read press control swatches", len(kept))
    reading.metric("Swatches lacking evidence", bands - len(kept))
    reading.curve("Actual swatch luma", np.arange(1, bands + 1), pp, "luma")
    reading.segment(setup.line, "Patch path", "blue")
    reading.value.update(swatch_count=bands, width_px=2 * half + 1, inset=margin)
    reading.notes.append("The control swatches are read in the selected original order, with a margin between neighboring prints.")
    return reading, {"reference"}


def mask_origin(sources, setup):
    _, box, role, gray, raw_support = _density_source(sources, setup)
    opts = setup.options
    minimum = opts.integer("missing_zone_minimum", 11, 1, 2000)
    m = ~raw_support
    labels, total = ndimage.label(m, structure=ndimage.generate_binary_structure(2, 1))
    regions = ndimage.find_objects(labels)
    n = np.bincount(labels.ravel())
    result = Reading("evidence", "Original support map", box)
    rows = []
    front, backs = 0, 0
    for i, bounds in enumerate(regions, start=1):
        if n[i] < minimum:
            continue
        region = labels[bounds] == i
        origin = Box(box.x + bounds[1].start, box.y + bounds[0].start,
                     bounds[1].stop - bounds[1].start, bounds[0].stop - bounds[0].start)
        wall = origin.x == box.x or origin.y == box.y or origin.right == box.right or origin.bottom == box.bottom
        if wall:
            front += 1
        else:
            backs += 1
        y, x = np.mean(np.argwhere(region), axis=0)
        rows.append((int(n[i]), origin, Point(origin.x + x, origin.y + y), wall))
    for count, region, point, edge in sorted(rows, key=lambda item: -item[0])[:80]:
        result.outline(region, "", "magenta" if edge else "gray")
        result.rows.append({"Unresolved native pixels": count, "Area mm²": setup.area_mm2(count),
                            "Source X": scalar(point.x), "Source Y": scalar(point.y),
                            "Touches work area edge": edge})
    result.metric("Opaque work area", int(np.count_nonzero(raw_support)), "px²")
    result.metric("All missing pixels", int(np.count_nonzero(m)), "px²")
    result.metric("Listed internal gaps", backs)
    result.metric("Listed gaps touching crop edge", front)
    result.value.update(source_role=role, minimum_unknown_area=minimum)
    result.notes.append("This map distinguishes transparent or unsupported pixels from pale opaque paper.")
    return result, {role}
