"""Original paired evidence and prepared source-image views."""

from math import ceil, degrees, hypot, atan2

import numpy as np
from scipy import ndimage

from .model import Affine, BenchError, Box, Point, Reading, describe, require_support, scalar
from .pixels import alpha_rgba, coordinate_grid, indices, line_grid, luminance, masked_mean, oriented_crop, sample


def _pair_role(sources, setup):
    candidates = tuple(k for k in ("cyan", "magenta", "yellow", "proof") if k in sources)
    if not candidates:
        raise BenchError("Attach a moving original before comparing source evidence.")
    return setup.options.choice("moving_role", candidates[0], candidates)


def _paired_pixels(sources, setup, adopted):
    role = _pair_role(sources, setup)
    base = sources["reference"]
    moving = sources[role]
    box = setup.box
    opts = setup.options
    if box.area > 950_000:
        raise BenchError("Limit paired original evidence to 950,000 reference pixels.")
    where = opts.values.get("placements", {})
    if not isinstance(where, dict):
        raise BenchError("Moving original placements need named sources.")
    transform = Affine.parse(where.get(role, adopted.get(role)))
    x, y = coordinate_grid(box)
    xx, yy = transform.inverse().arrays(x, y)
    ref_rgb, ref_live = base.local(box)
    move_rgb, move_live = sample(moving, xx, yy, rgb=True)
    return role, ref_rgb, ref_live, move_rgb, move_live, xx, yy, transform


def _split_pair(left, right, base_has, move_has, both, direction):
    sets = [(left, base_has), (right, move_has)]
    if both:
        common = base_has & move_has
        sets = [(left, common), (right, common)]
    a, b = [alpha_rgba(pixels, support) for pixels, support in sets]
    gutter = 8
    if direction == "vertical":
        canvas = np.zeros((a.shape[0] * 2 + gutter, a.shape[1], 4), dtype=np.uint8)
        canvas[:a.shape[0]] = a
        canvas[a.shape[0] + gutter:] = b
    else:
        canvas = np.zeros((a.shape[0], a.shape[1] * 2 + gutter, 4), dtype=np.uint8)
        canvas[:, :a.shape[1]] = a
        canvas[:, a.shape[1] + gutter:] = b
    return canvas


def registered_crop(sources, setup, adopted):
    role, a, mask_a, b, mask_b, x, y, t = _paired_pixels(sources, setup, adopted)
    common = mask_a & mask_b
    choose = setup.options.choice("paired_crop_support", "common", ("common", "both originals"))
    view = setup.options.choice("paired_crop_layout", "horizontal", ("horizontal", "vertical"))
    minimum = setup.options.number("paired_min_coverage", 0.15, 0, 1)
    count = np.count_nonzero(common)
    if count < 9 or np.mean(common) < minimum:
        raise BenchError("The same work rectangle has too little common source-pixel support.")
    box = setup.box
    reading = Reading("paired", "Registered source crop", box)
    reading.metric("Selected original", role)
    reading.metric("Reference visible area", int(np.count_nonzero(mask_a)), "px²")
    reading.metric("Moving visible area", int(np.count_nonzero(mask_b)), "px²")
    reading.metric("Both originally visible", int(count), "px²")
    reading.metric("Common footprint", scalar(100 * np.mean(common), 2), "%")
    reading.segment(box.corners, "Reference crop", "cyan", True)
    inv = t.inverse()
    for label, pair in zip(("Top left", "Top right", "Bottom right", "Bottom left"), box.corners):
        q = inv.point(pair)
        dx, dy = round(pair.x) - box.x, round(pair.y) - box.y
        report = {"Corner": label, "Reference original": pair.dump(), "Moving original": q.dump(),
                  "Reference opaque": bool(mask_a[dy, dx]), "Moving opaque": bool(mask_b[dy, dx])}
        reading.rows.append(report)
    reading.value.update(preview="paired", role=role, placement=t.dump(), common_only=choose == "common",
                         preview_layout=view, matched_box=box.dump())
    reading.notes.append("The left or upper image uses reference pixels. The matching view samples the same positions from the moving original.")
    return reading, {"reference", role}


def crop_image(sources, setup, adopted):
    reading, _ = registered_crop(sources, setup, adopted)
    _, left, base, right, moving, _, _, _ = _paired_pixels(sources, setup, adopted)
    plan = reading.value
    return _split_pair(left, right, base, moving, plan["common_only"], plan["preview_layout"])


def _stats(a, b, mask):
    common_a = a[mask]
    common_b = b[mask]
    delta = common_b - common_a
    if len(delta) < 8:
        return {"samples": len(delta), "rms": None, "bias": None, "corr": None, "p95": None}
    x = common_a - common_a.mean()
    y = common_b - common_b.mean()
    support = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return {"samples": len(delta), "rms": scalar(np.sqrt(np.mean(delta * delta))),
            "bias": scalar(np.median(delta)), "corr": scalar(np.sum(x * y) / support) if support > 1e-6 else None,
            "p95": scalar(np.percentile(np.abs(delta), 95))}


def aligned_evidence(sources, setup, adopted):
    role, rgb_a, a_has, rgb_b, b_has, _, _, transform = _paired_pixels(sources, setup, adopted)
    mask = a_has & b_has
    require_support(mask, 20, "Reference and moving images do not overlap in supported original pixels.")
    opts = setup.options
    dark = opts.number("comparison_swing", 0.14, 0.01, 0.8)
    box = setup.box
    gray_a, gray_b = luminance(rgb_a), luminance(rgb_b)
    d = gray_b - gray_a
    error = abs(d) >= dark
    weak = mask & error
    all_stats = _stats(gray_a, gray_b, mask)
    reading = Reading("keycheck", "Aligned originals check", box)
    reading.metric("Common opaque pixels", all_stats["samples"], "px²")
    reading.metric("Median signed luma change", all_stats["bias"])
    reading.metric("Luma RMS difference", all_stats["rms"])
    reading.metric("Correlation", all_stats["corr"])
    reading.metric("Difference above gate", int(np.count_nonzero(weak)), "px²")
    connectivity = ndimage.generate_binary_structure(2, 1)
    found, n = ndimage.label(weak, structure=connectivity)
    sizes = np.bincount(found.ravel())[1:]
    regions = ndimage.find_objects(found)
    gate = opts.integer("comparison_region", 26, 4, 12000)
    ranked = np.flatnonzero(sizes >= gate)
    ranked = sorted(ranked, key=lambda i: (-sizes[i], i))[:60]
    for i in ranked:
        s = regions[i]
        local = (found[s] == i + 1)
        native = Box(box.x + s[1].start, box.y + s[0].start,
                     s[1].stop - s[1].start, s[0].stop - s[0].start)
        stats = _stats(gray_a[s], gray_b[s], local)
        y, x = np.mean(np.argwhere(local), axis=0)
        p = Point(native.x + x, native.y + y)
        ink = transform.inverse().point(p)
        reading.outline(native, "", "magenta")
        reading.rows.append({"Original X": scalar(p.x), "Original Y": scalar(p.y), "Moving X": scalar(ink.x),
                             "Moving Y": scalar(ink.y), "Pixels": stats["samples"], "Median shift": stats["bias"],
                             "Difference p95": stats["p95"], "RMS": stats["rms"]})
    reading.metric("Marked groups", len(ranked))
    reading.value.update(moving_role=role, signed_lightness_gate=dark, placement=transform.dump())
    reading.notes.append("Marks denote strongly differing supported pixels, not which ink or paper caused the difference.")
    return reading, {"reference", role}


def region_correlation(sources, setup, adopted):
    role, rgb_a, a_has, rgb_b, b_has, _, _, transform = _paired_pixels(sources, setup, adopted)
    opts = setup.options
    grid_x = opts.integer("match_tiles_x", 4, 2, 16)
    grid_y = opts.integer("match_tiles_y", 4, 2, 16)
    min_support = opts.number("match_local_support", 0.55, 0.15, 1)
    min_corr = opts.number("match_local_correlation", 0.55, -0.5, 1)
    a, b = luminance(rgb_a), luminance(rgb_b)
    both = a_has & b_has
    from .paper import grid_boxes

    reading = Reading("tiles", "Registration check regions", setup.box)
    overall = []
    known, low, untextured = 0, 0, 0
    for row, col, native in grid_boxes(setup.box, grid_x, grid_y):
        relative = native.translated(-setup.box.x, -setup.box.y)
        shared = both[relative.slices]
        coverage = np.mean(shared)
        mid = Point(native.x + (native.width - 1) / 2, native.y + (native.height - 1) / 2)
        moved = transform.inverse().point(mid)
        report = {"Row": row + 1, "Column": col + 1, "Common %": scalar(coverage * 100, 1),
                  "Reference center": mid.dump(), "Moving center": moved.dump()}
        if coverage < min_support:
            report.update({"State": "low original overlap", "Correlation": None})
        else:
            s = _stats(a[relative.slices], b[relative.slices], shared)
            corr = s["corr"]
            if corr is None:
                untextured += 1
                report.update({"State": "low texture", "Correlation": None})
            else:
                known += 1
                low += corr < min_corr
                overall.append(corr)
                report.update({"State": "above gate" if corr >= min_corr else "below gate", "Correlation": corr,
                               "Median luma shift": s["bias"]})
                if corr < min_corr:
                    reading.outline(native, "", "magenta")
        reading.rows.append(report)
    reading.metric("Resolved stations", known)
    reading.metric("Low-correlation stations", low)
    reading.metric("Flat stations with no reliable correlation", untextured)
    reading.metric("Median measured station correlation", describe(overall)["median"])
    reading.value.update(moving_role=role, placement=transform.dump(), coverage_gate=min_support)
    reading.notes.append("Each station compares already positioned sources. It never estimates a new placement from a flat patch.")
    return reading, {"reference", role}


def _oblique_frame(setup, source):
    op = setup.options
    start, end = setup.line
    length = start.distance(end)
    if length < 4:
        raise BenchError("Draw a source reference edge at least four pixels long.")
    depth = op.number("extract_depth", max(8, setup.box.height / 2), 4, 950)
    step = op.number("extract_sampling", 1, 0.65, 3)
    direction = op.choice("extract_side", "right", ("right", "left"))
    ysign = 1 if direction == "right" else -1
    dx, dy = end.x - start.x, end.y - start.y
    xx, yy = (-dy / length * depth * ysign, dx / length * depth * ysign)
    width, height = round(length / step) + 1, round(depth / step) + 1
    color, valid = oriented_crop(source, start, (dx, dy), (xx, yy), width, height)
    corners = [start, end, end.shove(xx, yy), start.shove(xx, yy)]
    return color, valid, corners, step


def oblique_extract(sources, setup):
    rgba, valid, corners, step = _oblique_frame(setup, sources["reference"])
    require_support(valid, 15, "The prepared crop cannot be supported on this original.")
    length, depth = corners[0].distance(corners[1]), corners[0].distance(corners[3])
    reading = Reading("oblique", "Oriented evidence crop", setup.box)
    reading.metric("Output width", rgba.shape[1], "px")
    reading.metric("Output height", rgba.shape[0], "px")
    reading.metric("Original edge length", scalar(length), "px")
    reading.metric("Original edge angle", scalar(degrees(atan2(corners[1].y - corners[0].y, corners[1].x - corners[0].x))), "°")
    reading.metric("Output supported", scalar(np.mean(valid) * 100, 2), "%")
    reading.metric("Approximate physical width", setup.mm(length), "mm")
    reading.metric("Approximate physical height", setup.mm(depth), "mm")
    reading.segment(corners, "Original crop corners", "cyan", closed=True)
    for label, point in zip(("Start", "End", "Far end", "Far start"), corners):
        reading.rows.append({"Corner": label, "Original X": scalar(point.x), "Original Y": scalar(point.y),
                             "Input used": "reference"})
    reading.value.update(preview="oblique", corners=[p.dump() for p in corners], sampling_px=step,
                         output_size=[rgba.shape[1], rgba.shape[0]])
    reading.notes.append("The prepared image is square to the chosen reference edge. Wherever source imagery is unavailable it remains transparent.")
    return reading, {"reference"}


def oblique_preview(sources, setup):
    data, valid, _, _ = _oblique_frame(setup, sources["reference"])
    require_support(valid, 15, "The prepared crop cannot be supported on this original.")
    return data


def paired_line(sources, setup, adopted):
    role, a, a_ok, b, b_ok, _, _, placement = _paired_pixels(sources, setup, adopted)
    half = setup.options.integer("paired_profile_width", 3, 0, 20)
    t, x, y = line_grid(*setup.line, half)
    local_x, local_y = x - setup.box.x, y - setup.box.y
    from .pixels import sample_channel

    have = (sample_channel((a_ok & b_ok).astype(np.float32), local_x, local_y) >= .98)
    ref = sample_channel(luminance(a), local_x, local_y)
    moving = sample_channel(luminance(b), local_x, local_y)
    by_ref, n = masked_mean(ref, have)
    by_mov, _ = masked_mean(moving, have)
    use = require_support(n > 0, 6, "The line needs six stations with common original evidence.")
    difference = by_mov - by_ref
    reading = Reading("matchline", "Registered line evidence", setup.box)
    reading.metric("Common supported stations", use)
    reading.metric("Native line length", scalar(t[-1]), "px")
    reading.metric("Luma difference median", describe(difference)["median"])
    reading.metric("Difference RMS", scalar(np.sqrt(np.nanmean(difference ** 2))))
    reading.curve("Reference original", t, by_ref, "luma")
    reading.curve(role.capitalize(), t, by_mov, "luma")
    reading.curve("Signed source difference", t, difference, "luma")
    reading.segment(setup.line, "Original traverse", "cyan")
    for a, b in indices(n == 0):
        if b - a >= 3:
            reading.segment([Point(x[half, a], y[half, a]), Point(x[half, b - 1], y[half, b - 1])], "", "gray")
    inverse = placement.inverse()
    stride = max(1, ceil(len(t) / 140))
    for i in range(0, len(t), stride):
        pt = Point(x[half, i], y[half, i])
        reading.rows.append({"Along px": scalar(t[i]), "Along mm": setup.mm(t[i]),
                             "Reference original": pt.dump(), "Moving original": inverse.point(pt).dump(),
                             "Opaque samples": int(n[i]), "Reference luma": scalar(by_ref[i]),
                             "Moving luma": scalar(by_mov[i]), "Difference": scalar(difference[i])})
    reading.value.update(moving_role=role, common_half_width=half, placement=placement.dump())
    reading.notes.append("Both luma averages use only the same supported samples on the two originals.")
    return reading, {"reference", role}
