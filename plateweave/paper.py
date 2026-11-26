"""Reference paper readouts, uneven illumination and fixed local density profiles."""

from math import ceil

import numpy as np
from scipy import ndimage

from .model import BenchError, Box, Point, Reading, describe, require_support, scalar
from .pixels import densities, gaussian_supported, luminance, masked_mean, paper_reference, scan_line


def _source(sources, setup):
    role = setup.options.choice("source_role", "reference", tuple(sources))
    source = sources[role]
    box = setup.box if role == "reference" else Box.parse(
        setup.options.values.get("moving_box"), source.width, source.height, minimum=4)
    return source, box, role


def _pool_channels(rgb, valid):
    flat = rgb[valid]
    if len(flat) == 0:
        return [None, None, None]
    return [scalar(v * 255, 2) for v in np.median(flat, axis=0)]


def reference_paper(sources, setup):
    src, box, role = _source(sources, setup)
    luma, used = paper_reference(src, box)
    rgb, valid = src.local(box)
    result = Reading("paper", "Paper base", box)
    med = _pool_channels(rgb, valid)
    values = luminance(rgb)[valid]
    ray = describe(values)
    result.metric("Opaque source pixels", used)
    result.metric("Reference luma", luma)
    result.metric("Luma spread", scalar(ray["p90"] - ray["p10"]))
    result.metric("Median RGB", " / ".join(str(int(round(v))) for v in med))
    result.metric("Unsupported pixels", box.area - used)
    blocks = setup.options.integer("paper_cells", 4, 2, 10)
    good = 0
    grid = grid_boxes(box, blocks, blocks)
    for r, c, sample_box in grid:
        cell_rgb, cell_valid = src.local(sample_box)
        count = int(np.count_nonzero(cell_valid))
        if count < 5:
            result.rows.append({"Area": f"{r + 1} / {c + 1}", "Opaque": count, "Median luma": None})
            continue
        mean = luminance(cell_rgb)[cell_valid]
        good += 1
        median = float(np.median(mean))
        result.rows.append({"Area": f"{r + 1} / {c + 1}", "Opaque": count,
                            "Median luma": scalar(median), "Departure from reference": scalar(median - luma)})
        if abs(median - luma) > 0.06:
            result.outline(sample_box, "", "magenta")
    result.metric("Measured paper cells", good)
    result.outline(box, "Blank support", "cyan")
    result.value.update(luma=luma, role=role, box=box.dump(), rgb=med,
                        adoptable_as=["paper_" + role])
    result.notes.append("Select unprinted paper. The density and film tools may reuse the adopted scalar on this original.")
    return result, {role}


def grid_boxes(box, nx, ny):
    if box.width // nx < 2 or box.height // ny < 2:
        raise BenchError("The selected grid has fewer than two original pixels per cell.")
    xx = np.linspace(box.x, box.right, nx + 1, dtype=int)
    yy = np.linspace(box.y, box.bottom, ny + 1, dtype=int)
    for r in range(ny):
        for c in range(nx):
            yield r, c, Box(int(xx[c]), int(yy[r]), int(xx[c + 1] - xx[c]), int(yy[r + 1] - yy[r]))


def density_grid(sources, setup, adopted_papers):
    source, box, role = _source(sources, setup)
    opts = setup.options
    rows = opts.integer("density_rows", 5, 2, 30)
    columns = opts.integer("density_columns", 7, 2, 30)
    threshold = opts.number("dense_gate", 0.22, 0.02, 2.4)
    min_support = opts.number("grid_support", 0.6, 0.1, 1)
    adopted = adopted_papers.get(role)
    paper = float(opts.number("paper_white", 0.95, 0.15, 1) if adopted is None else adopted)
    result = Reading("density", "Ink density grid", box)
    accepted = []
    total = dense = 0
    for y, x, cell in grid_boxes(box, columns, rows):
        values = source.gray[cell.slices]
        valid = source.valid[cell.slices]
        fraction = np.mean(valid)
        center = Point(cell.x + (cell.width - 1) / 2, cell.y + (cell.height - 1) / 2)
        count = int(np.count_nonzero(valid))
        if count < 5 or fraction < min_support:
            result.dot(center, "", "gray", 2)
            result.rows.append({"Row": y + 1, "Column": x + 1, "Support %": scalar(fraction * 100, 1),
                                "Density": None, "Spread": None, "Dense area %": None})
            continue
        d = densities(values[valid], paper)
        numbers = describe(d)
        after = int(np.count_nonzero(d >= threshold))
        dense += after
        total += count
        accepted.append(numbers["median"])
        result.rows.append({"Row": y + 1, "Column": x + 1, "Support %": scalar(fraction * 100, 1),
                            "Density": numbers["median"], "Spread": scalar(numbers["p90"] - numbers["p10"]),
                            "Dense area %": scalar(after * 100 / count, 2),
                            "Original X": scalar(center.x), "Original Y": scalar(center.y)})
        if numbers["median"] >= threshold:
            result.outline(cell, "", "magenta")
    if not total:
        raise BenchError("No density cell has enough original image evidence.")
    result.metric("Valid grid cells", len(accepted))
    result.metric("Unresolved cells", rows * columns - len(accepted))
    result.metric("Median cell density", scalar(np.median(accepted)))
    result.metric("Area above density threshold", scalar(dense * 100 / total, 2), "%")
    result.metric("Blank luma used", scalar(paper))
    result.value.update(source_role=role, paper_luma=paper, minimum_support=min_support, density_gate=threshold)
    result.notes.append("Grid cells with insufficient original evidence have no density. Dense area uses only valid cells.")
    return result, {role}


def uniformity(sources, setup):
    src, box, role = _source(sources, setup)
    opts = setup.options
    if box.area > 490_000:
        raise BenchError("Choose a smaller sample for estimating paper shading.")
    sigma = opts.number("shading_radius", 25, 2, 120)
    exclusion = opts.number("shade_exclusion", 0.12, 0.01, 0.55)
    vals = src.gray[box.slices]
    valid = src.valid[box.slices]
    require_support(valid, 36, "Shading estimates need more real blank paper pixels.")
    bright = np.percentile(vals[valid], 84)
    base = valid & (vals >= bright - exclusion)
    estimate, support = gaussian_supported(vals, base, sigma, 0.28)
    require_support(support, 30, "Too few regions contain credible blank paper.")
    drift = estimate - np.median(estimate[support])
    scale = opts.number("shade_amount", 0.05, 0.003, 0.4)
    result = Reading("uniform", "Paper shading", box)
    result.metric("Estimated stations", int(np.count_nonzero(support)))
    result.metric("Dark paper deviation", scalar(np.nanpercentile(drift, 5)))
    result.metric("Light paper deviation", scalar(np.nanpercentile(drift, 95)))
    result.metric("Usable blank pixels", int(np.count_nonzero(base)))
    result.metric("Area beyond shade tolerance", scalar(np.mean(np.abs(drift[support]) > scale) * 100, 2), "%")
    for y, x, cell in grid_boxes(box, 5, 5):
        inner = cell.translated(-box.x, -box.y)
        live = support[inner.slices]
        changes = drift[inner.slices][live]
        shift = float(np.median(changes)) if len(changes) >= 6 else None
        if shift is not None and abs(shift) > scale:
            result.outline(cell, "", "magenta" if shift < 0 else "cyan")
        result.rows.append({"Row": y + 1, "Column": x + 1, "Original area": str(cell.dump()),
                            "Support %": scalar(np.mean(live) * 100, 1), "Luma deviation": scalar(shift)})
    result.notes.append("The shading model estimates paper from nearby bright pixels. Low blank support remains unresolved.")
    result.value.update(source_role=role, exclusion=exclusion)
    return result, {role}


def density_profile(sources, setup, adopted_papers):
    src = sources["reference"]
    opts = setup.options
    half = opts.integer("profile_half_width", 3, 0, 28)
    n, x, y, intensity, live = scan_line(src, setup.box, *setup.line, half)
    a, support = masked_mean(intensity, live)
    paper = adopted_papers.get("reference", opts.number("paper_white", 0.95, 0.15, 1))
    per_pixel = densities(intensity, paper)
    d, count = masked_mean(per_pixel, live)
    enough = np.isfinite(a)
    require_support(enough, 5, "The inspection line needs five original visible stations.")
    wet = opts.number("dense_gate", 0.21, 0.02, 2.4)
    high = np.count_nonzero((d >= wet) & enough)
    result = Reading("profile", "Original density profile", setup.box)
    result.metric("Line span", scalar(n[-1]), "px")
    result.metric("Line span", setup.mm(n[-1]), "mm")
    result.metric("Opaque stations", int(np.count_nonzero(enough)))
    result.metric("Stations beyond density threshold", int(high))
    result.metric("Median optical density", scalar(np.median(d[enough])))
    result.metric("Blank luma used", scalar(paper))
    result.segment(setup.line, "Inspection line", "cyan")
    result.curve("Original luma", n, a, "luma")
    result.curve("Relative optical density", n, d, "density")
    result.curve("Opaque samples", n, support, "px")
    stride = max(1, ceil(len(n) / 130))
    for i in range(0, len(n), stride):
        result.rows.append({"Along px": scalar(n[i]), "Along mm": setup.mm(n[i]),
                            "Original X": scalar(x[half, i]), "Original Y": scalar(y[half, i]),
                            "Luma": scalar(a[i]), "Density": scalar(d[i]), "Samples": int(count[i])})
    result.notes.append("You can adopt a blank-paper read first. Density is determined for each opaque source sample before averaging.")
    result.value.update(role="reference", paper_luma=paper, native_width=half * 2 + 1)
    return result, {"reference"}


def _box_bands(box, width):
    if min(box.width, box.height) - 2 * width < 4:
        raise BenchError("The edge margin removes the inner work area.")
    yield "Top", Box(box.x, box.y, box.width, width)
    yield "Right", Box(box.right - width, box.y + width, width, box.height - 2 * width)
    yield "Bottom", Box(box.x, box.bottom - width, box.width, width)
    yield "Left", Box(box.x, box.y + width, width, box.height - 2 * width)


def blank_border(sources, setup, adopted_papers):
    src, box, role = _source(sources, setup)
    opts = setup.options
    width = opts.integer("border_px", 15, 2, 350)
    gate = opts.number("border_density", 0.15, 0.01, 2)
    paper = adopted_papers.get(role, opts.number("paper_white", 0.95, 0.15, 1))
    total_dirty = 0
    highest = (-1, "")
    result = Reading("border", "Blank margin check", box)
    for name, band in _box_bands(box, width):
        gray = src.gray[band.slices]
        have = src.valid[band.slices]
        d = densities(gray[have], paper)
        marks = d > gate
        count = int(np.count_nonzero(marks))
        support = int(np.count_nonzero(have))
        frac = count / support if support else None
        total_dirty += count
        if frac is not None and frac > highest[0]:
            highest = (frac, name)
        result.rows.append({"Edge": name, "Width px": width, "Width mm": setup.mm(width),
                            "Wild marks": count if support else None, "Opaque pixels": support,
                            "Missing": band.area - support, "Dirty %": scalar(100 * frac, 2) if support else None})
        result.outline(band, name, "magenta" if frac is not None and frac > 0.08 else "cyan")
    if not highest[1]:
        raise BenchError("The four border strips do not contain original evidence.")
    result.metric("Total marked border pixels", total_dirty)
    result.metric("Most marked edge", highest[1])
    result.metric("Density gate", scalar(gate))
    result.notes.append("The four disjoint strips do not count corners twice. Missing pixels have no density.")
    return result, {role}
