"""Production checks on developed film, proof contrast and native print stations."""

from math import ceil, hypot

import numpy as np
from scipy import ndimage

from .detail import component_slices
from .model import BenchError, Box, Point, Reading, describe, require_support, scalar
from .paper import grid_boxes
from .pixels import indices, line_grid, normalized_ink, sample


def film_context(sources, setup, references, maximum=920_000):
    opts = setup.options
    role = opts.choice("source_role", "reference", tuple(sources))
    source = sources[role]
    box = setup.box if role == "reference" else Box.parse(opts.values.get("moving_box"), source.width, source.height)
    if box.area > maximum:
        raise BenchError(f"Narrow the film inspection to at most {maximum:,} original pixels.")
    values, known = source.gray[box.slices], source.valid[box.slices]
    require_support(known, 20, "The film crop needs at least twenty original opaque pixels.")
    mode = opts.choice("plate_polarity", "dark", ("dark", "light"))
    dark = mode == "dark"
    level = references.get(role, opts.number("paper_white", .96, .15, 1)) if dark else opts.number(
        "film_floor", .08, .01, .90
    )
    return source, box, role, normalized_ink(values, level, dark), known, level


def transfer_ladder(sources, setup, references):
    _, box, role, ink, live, paper = film_context(sources, setup, references)
    opts = setup.options
    start = opts.number("ladder_start", 0.15, 0.01, .89)
    stop = opts.number("ladder_end", 0.75, start + .01, .99)
    steps = opts.integer("ladder_steps", 9, 3, 20)
    contrast = opts.number("film_soft_band", 0.07, .002, .25)
    loop = np.linspace(start, stop, steps)
    reading = Reading("ladder", "Exposure threshold ladder", box)
    areas, ambiguous = [], []
    evidence = ink[live]
    have = len(evidence)
    for gate in loop:
        active = evidence >= gate
        uncertain = np.abs(evidence - gate) <= contrast
        first = int(np.count_nonzero(active))
        second = int(np.count_nonzero(uncertain))
        areas.append(first * 100 / have)
        ambiguous.append(second * 100 / have)
        reading.rows.append({"Exposure gate": scalar(gate, 3), "Solid px²": first,
                             "Solid mm²": setup.area_mm2(first), "Solid %": scalar(areas[-1], 2),
                             "Inside tolerance window": second, "Window share %": scalar(ambiguous[-1], 2)})
    gain = np.array(areas)
    changes = abs(np.diff(gain))
    first = int(np.argmax(changes))
    reading.metric("Source pixels evaluated", have, "px²")
    reading.metric("Solid area at first exposure", scalar(areas[0], 2), "%")
    reading.metric("Solid area at last exposure", scalar(areas[-1], 2), "%")
    reading.metric("Largest adjacent area change", scalar(changes[first], 2), "pp")
    reading.metric("Blank reference", scalar(paper))
    reading.curve("Developed solid coverage", loop, gain, "%")
    reading.curve("Borderline exposure", loop, ambiguous, "%")
    reading.value.update(source_role=role, exposure_interval=[start, stop], tolerance=contrast)
    reading.notes.append("These gates compare the original exposure evidence. They do not recommend a physical exposure duration.")
    return reading, {role}


def bridge_check(sources, setup, references):
    _, box, role, ink, live, _ = film_context(sources, setup, references, 530_000)
    opts = setup.options
    level = opts.number("plate_threshold", 0.44, .03, .98)
    radius = opts.integer("bridge_radius", 2, 1, 12)
    minimum = opts.integer("bridge_area", 14, 3, 2000)
    mask = (ink >= level) & live
    stable = ndimage.distance_transform_edt(np.pad(live, 1))[1:-1, 1:-1] > radius
    dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    supported = mask & stable & (dist > radius)
    labels, pieces = component_slices(mask & stable, 1)
    core_labels, core_pieces = component_slices(supported, 1)
    centers = {}
    for tag, area, section in core_pieces:
        if area >= minimum:
            inner = core_labels[section] == tag
            parent = labels[section][inner]
            tally = np.bincount(parent)
            if len(tally) > 1:
                centers.setdefault(int(np.argmax(tally[1:])) + 1, []).append((tag, area, section))
    reading = Reading("bridges", "Fragile film bridges", box)
    verified = 0
    for i, size, s in sorted(pieces, key=lambda z: -z[1]):
        large_cores = centers.get(i, [])
        if len(large_cores) < 2:
            continue
        shape = labels[s] == i
        exposed = shape & (dist[s] <= radius)
        y, x = np.where(exposed)
        if not len(x):
            continue
        origin = Box(box.x + s[1].start, box.y + s[0].start,
                     s[1].stop - s[1].start, s[0].stop - s[0].start)
        verified += 1
        if verified > 60:
            continue
        reading.outline(origin, str(verified), "magenta")
        outline = []
        for name, area, target in large_cores[:12]:
            current = core_labels[target] == name
            cy, cx = np.mean(np.argwhere(current), axis=0)
            p = Point(box.x + target[1].start + cx, box.y + target[0].start + cy)
            outline.append(p.dump())
            reading.dot(p, "", "cyan", 3)
        reading.rows.append({"Film island": verified, "Ink px²": size, "Surviving cores": len(large_cores),
                             "Bridge-radius ink px²": len(x), "Core centers": outline})
    reading.metric("Evidenced film islands", len(pieces))
    reading.metric("Islands split by clearance radius", verified)
    reading.metric("Unmapped near source boundaries", int(np.count_nonzero(mask & ~stable)), "px²")
    reading.metric("Probe radius", radius, "px")
    reading.metric("Probe radius", setup.mm(radius), "mm")
    reading.value.update(source_role=role, probe_radius=radius, exposure_gate=level)
    reading.notes.append("An island with several surviving centers may rely on a narrow connection. Unknown film near an interrupted source stays separate.")
    return reading, {role}


def transfer_options(opts):
    half = opts.integer("transfer_half_width", 5, 0, 30)
    gate = opts.number("plate_threshold", .44, .03, .98)
    min_support = opts.number("transfer_axis_support", .60, 0.05, 1)
    choose = opts.number("solid_band_gate", 70, 5, 100)
    return half, gate, min_support, choose


def transfer_profile(source, line, box, half, gate, min_support, paper, choose):
    """Scan one original along a guide and return solid ink runs between stations."""
    axis, x, y = line_grid(*line, half)
    values, valid = sample(source, x, y)
    valid &= (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
    mask = normalized_ink(values, paper, True) >= gate
    known = np.sum(valid, axis=0)
    good = known >= max(1, ceil(len(values) * min_support))
    require_support(good, 8, "The line has too few evidence-supported stations.")
    active = np.sum(mask & valid, axis=0)
    opt = np.full(len(axis), np.nan)
    np.divide(active * 100, known, out=opt, where=good)
    intervals = indices(good & (opt >= choose))
    return axis, x, y, known, good, opt, intervals


def transfer_axis(sources, setup, references):
    source = sources["reference"]
    opts = setup.options
    half, gate, min_support, choose = transfer_options(opts)
    scale = references.get("reference", opts.number("paper_white", 0.96, .15, 1))
    box = setup.box
    axis, x, y, known, good, opt, intervals = transfer_profile(
        source, setup.line, box, half, gate, min_support, scale, choose)
    reading = Reading("transfer", "Plate transfer line", box)
    reading.metric("Valid line stations", int(np.count_nonzero(good)))
    reading.metric("Ink run count", len(intervals))
    reading.metric("Median solids along guide", describe(opt)["median"], "%")
    reading.metric("Supported line proportion", scalar(np.mean(good) * 100, 2), "%")
    reading.curve("Ink row occupancy", axis, opt, "%")
    reading.curve("Visible original", axis, known, "px")
    reading.segment(setup.line, "Reference guide", "blue")
    for a, b in intervals[:90]:
        start, end = Point(x[half, a], y[half, a]), Point(x[half, b - 1], y[half, b - 1])
        px = float(axis[b - 1] - axis[a])
        reading.segment([start, end], "", "cyan")
        reading.rows.append({"Start original": start.dump(), "End original": end.dump(), "Visible stations": b - a,
                             "Length px": scalar(px), "Length mm": setup.mm(px),
                             "Complete near first edge": bool(a and good[a - 1]),
                             "Complete near final edge": bool(b < len(axis) and good[b])})
    reading.value.update(source_role="reference", threshold=gate, occupancy_gate=choose)
    reading.notes.append("A run stops at a missing source column even when the next supported station is also solid.")
    return reading, {"reference"}


def speckle(sources, setup, references):
    _, box, role, ink, support, _ = film_context(sources, setup, references)
    opts = setup.options
    maximum = opts.integer("speckle_max", 14, 1, 300)
    minimum = opts.integer("speckle_min", 2, 1, maximum)
    threshold = opts.number("plate_threshold", .50, .03, .98)
    shape = support & (ink >= threshold)
    labels, islands = component_slices(shape, 2)
    supported_distance = ndimage.distance_transform_edt(np.pad(support, 1))[1:-1, 1:-1]
    blanks = supported_distance <= 1.5
    reading = Reading("specks", "Film speckle count", box)
    candidates = []
    for label, size, s in islands:
        if not minimum <= size <= maximum:
            continue
        mask = labels[s] == label
        if np.any(blanks[s] & mask):
            continue
        yy, xx = np.where(mask)
        c = Point(box.x + s[1].start + float(xx.mean()), box.y + s[0].start + float(yy.mean()))
        strength = float(np.median(ink[s][mask]))
        candidates.append((size, c, strength))
    n = len(candidates)
    supported = np.count_nonzero(support)
    reading.metric("Isolated supported speckles", n)
    reading.metric("Visible crop area", int(supported), "px²")
    reading.metric("Per 100,000 opaque pixels", scalar(n * 100_000 / supported))
    reading.metric("Median speck area", describe([item[0] for item in candidates])["median"], "px²")
    candidates.sort(key=lambda item: (-item[0], item[1].y, item[1].x))
    for size, pt, value in candidates[:110]:
        reading.dot(pt, "", "magenta", 3)
        reading.rows.append({"Original X": scalar(pt.x), "Original Y": scalar(pt.y),
                             "Speck area px²": size, "Speck area mm²": setup.area_mm2(size),
                             "Median evidence": scalar(value)})
    reading.value.update(source_role=role, threshold=threshold, area_range_px=[minimum, maximum])
    reading.notes.append("Only small ink islands separated from the source boundary and any transparency gap are counted.")
    return reading, {role}


def film_cells(sources, setup, references):
    _, box, role, ink, support, _ = film_context(sources, setup, references)
    opts = setup.options
    cols = opts.integer("film_columns", 6, 2, 25)
    rows = opts.integer("film_rows", 4, 2, 25)
    hard_min = opts.number("film_solid_gate", .66, .15, .98)
    paper_max = opts.number("film_clear_gate", .14, .01, hard_min - .01)
    min_visible = opts.number("film_station_support", .65, .1, 1)
    read = Reading("filmmap", "Film exposure stations", box)
    usable, distressed = 0, 0
    relative_gate = opts.number("film_margin_gate", .18, .02, .85)
    for row, col, native in grid_boxes(box, cols, rows):
        inner = native.translated(-box.x, -box.y)
        valid = support[inner.slices]
        original = ink[inner.slices]
        n = np.count_nonzero(valid)
        values = original[valid]
        fraction = n / native.area
        report = {"Row": row + 1, "Column": col + 1, "Opaque %": scalar(fraction * 100)}
        if n < 8 or fraction < min_visible:
            report["State"] = "no film evidence"
            read.rows.append(report)
            continue
        usable += 1
        dark = int(np.count_nonzero(values >= hard_min))
        light = int(np.count_nonzero(values <= paper_max))
        in_between = (n - dark - light) / n
        state = "borderline" if in_between >= relative_gate else "defined"
        if in_between >= relative_gate:
            distressed += 1
            read.outline(native, "", "magenta")
        report.update({"Clear %": scalar(light * 100 / n, 2), "Solid %": scalar(dark * 100 / n, 2),
                       "Mid-tone %": scalar(in_between * 100, 2), "State": state})
        read.rows.append(report)
    read.metric("Measured exposure cells", usable, "cells")
    read.metric("Cells with excessive midtones", distressed, "cells")
    read.metric("Unresolved cells", rows * cols - usable, "cells")
    read.value.update(source_role=role, solid_gate=hard_min, clear_gate=paper_max, midtone_ratio=relative_gate)
    read.notes.append("The exposure map tests contrast, leaving clear paper and solid ink as separate parts of every supported cell.")
    return read, {role}
