"""Plate topology, negative spaces and physical stroke inspection."""

from math import ceil, sqrt

import numpy as np
from scipy import ndimage

from .model import BenchError, Box, Point, Reading, describe, require_support, scalar
from .pixels import indices, masked_mean, normalized_ink, sample


def _selected(sources, setup):
    role = setup.options.choice("source_role", "reference", tuple(sources))
    src = sources[role]
    box = setup.box if role == "reference" else Box.parse(setup.options.values.get("moving_box"), src.width, src.height)
    return src, box, role


def _ink(sources, setup, adopted_papers):
    src, box, role = _selected(sources, setup)
    if box.area > 860_000:
        raise BenchError("Choose a topology work rectangle under 860,000 native pixels.")
    opts = setup.options
    gray, opaque = src.gray[box.slices], src.valid[box.slices]
    require_support(opaque, 24, "The film crop needs at least 24 directly supported pixels.")
    dark = opts.choice("plate_polarity", "dark", ("dark", "light")) == "dark"
    default = opts.number("paper_white", 0.95, 0.15, 1) if dark else opts.number("film_floor", 0.07, 0.01, 0.9)
    paper = adopted_papers.get(role, default) if dark else default
    threshold = opts.number("plate_threshold", 0.43, 0.02, 0.98)
    amount = normalized_ink(gray, paper, dark)
    return src, box, role, opaque & (amount >= threshold), opaque, threshold


def component_slices(mask, connectivity):
    labels, total = ndimage.label(mask, ndimage.generate_binary_structure(2, connectivity))
    if total == 0:
        return labels, []
    objects = ndimage.find_objects(labels)
    count = np.bincount(labels.ravel())[1:]
    return labels, [(i, int(count[i - 1]), s) for i, s in enumerate(objects, start=1) if s is not None]


def _native_component(s, area):
    b = Box(area.x + s[1].start, area.y + s[0].start, s[1].stop - s[1].start, s[0].stop - s[0].start)
    return b


def _edge_pixels(active, connectivity):
    kernel = ndimage.generate_binary_structure(2, connectivity)
    return active & ~ndimage.binary_erosion(active, structure=kernel, border_value=0)


def _eccentricity(xx, yy):
    if len(xx) < 3:
        return None, None
    coords = np.stack((xx - xx.mean(), yy - yy.mean()), axis=0)
    value, vector = np.linalg.eigh((coords @ coords.T) / len(xx))
    large = value[1]
    if large < 1e-5:
        return 1.0, None
    angle = np.degrees(np.arctan2(vector[1, 1], vector[0, 1])) % 180
    return sqrt(max(0, 1 - value[0] / large)), angle


def islands(sources, setup, adopted_papers):
    _, box, role, ink, valid, threshold = _ink(sources, setup, adopted_papers)
    opts = setup.options
    connection = opts.integer("connectivity", 1, 1, 2)
    minimum = opts.integer("island_area", 8, 1, 20_000)
    sort = opts.choice("island_sort", "area", ("area", "position"))
    labels, blocks = component_slices(ink, connection)
    candidates = [z for z in blocks if z[1] >= minimum]
    if sort == "area":
        candidates.sort(key=lambda z: (-z[1], z[0]))
    result = Reading("islands", "Ink islands", box)
    result.metric("All detected islands", len(blocks))
    result.metric("Islands above area filter", len(candidates))
    result.metric("Supported original", int(np.count_nonzero(valid)), "px²")
    result.metric("Solid gate", scalar(threshold * 100), "%")
    maybe = ndimage.binary_dilation(~valid, iterations=1)
    maybe[0] = True
    maybe[-1] = True
    maybe[:, 0] = True
    maybe[:, -1] = True
    clipped = 0
    for i, (label, size, slc) in enumerate(candidates[:100], start=1):
        mask = labels[slc] == label
        yy, xx = np.where(mask)
        native = _native_component(slc, box)
        center = Point(native.x + float(np.mean(xx)), native.y + float(np.mean(yy)))
        ecc, angle = _eccentricity(xx, yy)
        uncertain = bool(np.any(mask & maybe[slc]))
        clipped += uncertain
        length = np.count_nonzero(_edge_pixels(mask, connection))
        result.rows.append({"Id": f"I{i:03d}", "Size px²": size, "Size mm²": setup.area_mm2(size),
                            "Center X": scalar(center.x), "Center Y": scalar(center.y),
                            "Box width px": native.width, "Box height px": native.height,
                            "Contour pixels": int(length), "Direction °": scalar(angle),
                            "Eccentricity": scalar(ecc), "At missing edge": uncertain})
        result.outline(native, f"I{i:03d}", "gray" if uncertain else "cyan")
    result.metric("Listed with clipped evidence", clipped)
    result.value.update(source_role=role, gate=threshold, connectivity=connection)
    result.notes.append("A border-limited island can continue beyond the selected rectangle or behind missing source pixels.")
    return result, {role}


def apertures(sources, setup, adopted_papers):
    _, box, role, ink, valid, threshold = _ink(sources, setup, adopted_papers)
    opts = setup.options
    low = opts.integer("opening_area", 10, 1, 50_000)
    clear = valid & ~ink
    labels, objects = component_slices(clear, 1)
    external = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    support_edge = ndimage.binary_dilation(~valid, structure=ndimage.generate_binary_structure(2, 1))
    result = Reading("openings", "Openings and negative spaces", box)
    known = ambiguous = open_edges = 0
    for label, size, s in sorted(objects, key=lambda item: -item[1]):
        if size < low:
            continue
        member = labels[s] == label
        uncertain = np.any(support_edge[s] & member)
        at_border = label in external
        open_edges += bool(at_border)
        ambiguous += bool(uncertain and not at_border)
        known += not at_border and not uncertain
        if at_border and not opts.switch("include_open_background", False):
            continue
        if len(result.rows) >= 80:
            continue
        room = _native_component(s, box)
        yy, xx = np.where(member)
        pt = Point(room.x + float(xx.mean()), room.y + float(yy.mean()))
        dist = ndimage.distance_transform_edt(np.pad(member, 1))[1:-1, 1:-1]
        r = float(np.max(dist))
        state = "open to work boundary" if at_border else "unresolved near missing source" if uncertain else "closed opening"
        result.rows.append({"State": state, "Area px²": size, "Area mm²": setup.area_mm2(size),
                            "Clear diameter px": scalar(2 * r) if not uncertain else None,
                            "Clear diameter mm": setup.mm(2 * r) if not uncertain else None,
                            "Original X": scalar(pt.x), "Original Y": scalar(pt.y)})
        result.outline(room, "", "magenta" if uncertain else "cyan")
    result.metric("Closed openings", known)
    result.metric("Ambiguous negative regions", ambiguous)
    result.metric("Background regions open to work boundary", open_edges)
    result.metric("Ink threshold", scalar(threshold * 100, 1), "%")
    result.notes.append("Only negative regions entirely bounded by visible ink are certified as enclosed openings.")
    result.value.update(source_role=role, threshold=threshold)
    return result, {role}


def cross_strokes(sources, setup, adopted_papers):
    src, box, role = _selected(sources, setup)
    if role != "reference":
        raise BenchError("Draw the stroke-section line on the reference plate.")
    opts = setup.options
    half = opts.integer("stroke_reach", 17, 4, 90)
    limit = opts.number("plate_threshold", 0.43, 0.02, 0.98)
    station_count = opts.integer("stroke_stations", 18, 3, 100)
    tolerance = opts.number("stroke_minimum", 4, 1, 90)
    paper = adopted_papers.get(role, opts.number("paper_white", 0.95, 0.15, 1))
    start, end = setup.line
    length = start.distance(end)
    if length < 8:
        raise BenchError("Draw a stroke guide more than eight original pixels long.")
    ux, uy = (end.x - start.x) / length, (end.y - start.y) / length
    stations = np.linspace(0, length, station_count)
    offsets = np.arange(-half, half + 1, dtype=float)
    x = start.x + stations[None, :] * ux - offsets[:, None] * uy
    y = start.y + stations[None, :] * uy + offsets[:, None] * ux
    data, valid = sample(src, x, y)
    valid &= (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
    amounts = normalized_ink(data, paper, True)
    strong = valid & (amounts >= limit)
    widths = np.full(station_count, np.nan)
    result = Reading("strokes", "Stroke width stations", box)
    for i, t in enumerate(stations):
        matches = indices(strong[:, i])
        nearest = min(matches, key=lambda pair: max(0, pair[0] - half, half - pair[1] + 1), default=None)
        station = Point(start.x + t * ux, start.y + t * uy)
        if not nearest:
            result.rows.append({"Along px": scalar(t), "Original X": scalar(station.x),
                                "Original Y": scalar(station.y), "State": "no evidenced ink here"})
            continue
        a, b = nearest
        closed = 0 < a < b < len(offsets) and valid[a - 1, i] and valid[b, i]
        axy, bxy = Point(x[a, i], y[a, i]), Point(x[b - 1, i], y[b - 1, i])
        if closed:
            widths[i] = b - a
            result.segment([axy, bxy], f"{b-a}px", "magenta" if b - a < tolerance else "cyan")
        result.rows.append({"Along px": scalar(t), "Along mm": setup.mm(t),
                            "Original X": scalar(station.x), "Original Y": scalar(station.y),
                            "Width px": scalar(widths[i]), "Width mm": setup.mm(widths[i]),
                            "Ink runs here": len(matches), "State": "bounded" if closed else "unresolved edge"})
    keep = np.isfinite(widths)
    result.metric("Measured stations", int(np.count_nonzero(keep)))
    result.metric("Median stroke width", describe(widths)["median"], "px")
    result.metric("Below selected minimum", int(np.count_nonzero(widths < tolerance)))
    result.metric("Unknown stations", int(np.count_nonzero(~keep)))
    result.curve("Nearest stroke width", stations, widths, "px")
    result.segment(setup.line, "Original guide", "blue")
    result.notes.append("Each station measures the nearest bounded ink run separately. Missing adjacent evidence leaves a station open.")
    result.value.update(role=role, minimum_width=tolerance)
    return result, {"reference"}


def thin_film(sources, setup, adopted_papers):
    _, box, role, ink, valid, _ = _ink(sources, setup, adopted_papers)
    opts = setup.options
    width = opts.number("film_min_width", 3.2, 1, 60)
    density = opts.number("film_density_gate", 0.035, 0.001, 0.3)
    if not np.any(ink):
        raise BenchError("There are no evidenced ink pixels in the selected film area.")
    padded = np.pad(ink, 1)
    inside = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    clear = ndimage.distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1]
    keep = ink & (clear > max(1, width / 2))
    maxima = keep & (inside == ndimage.maximum_filter(inside, size=3))
    weak = maxima & (2 * inside < width)
    labels, objects = component_slices(weak, 2)
    result = Reading("thin", "Thin film warning", box)
    total = np.count_nonzero(maxima)
    result.metric("Evidenced ridge pixels", int(total))
    result.metric("Thin ridge pixels", int(np.count_nonzero(weak)))
    result.metric("Unknown near a source gap", int(np.count_nonzero(ink & ~keep)))
    result.metric("Weak ridge proportion", scalar(np.sum(weak) / max(total, 1) * 100), "%")
    grouped = 0
    for idx, size, slc in sorted(objects, key=lambda row: -row[1])[:55]:
        paint = labels[slc] == idx
        local = inside[slc][paint] * 2
        native = _native_component(slc, box)
        original = Point(native.x + (native.width - 1) / 2, native.y + (native.height - 1) / 2)
        fraction = size / max(native.area, 1)
        grouped += fraction >= density
        if fraction >= density:
            result.outline(native, "", "magenta")
        result.rows.append({"Ridge pixels": size, "Original X": scalar(original.x),
                            "Original Y": scalar(original.y), "Minimum width proxy px": scalar(np.min(local)),
                            "Width proxy mm": setup.mm(np.min(local)), "Group density": scalar(fraction)})
    result.metric("Marked ridge groups", grouped)
    result.value.update(source_role=role, minimum_width=width)
    result.notes.append("The width proxy comes from distances to nearby film boundaries. It does not replace an inspection cross-section.")
    return result, {role}


def contact_distance(sources, setup, adopted_papers):
    _, box, role, ink, valid, _ = _ink(sources, setup, adopted_papers)
    opts = setup.options
    limit = opts.number("feature_distance", 5, 0.5, 55)
    minimum = opts.integer("contact_area", 16, 2, 3000)
    labels, objects = component_slices(ink, 2)
    options = sorted((item for item in objects if item[1] >= minimum), key=lambda z: -z[1])[:24]
    if len(options) < 2:
        raise BenchError("The crop needs two independent ink features above the area filter.")
    search = np.arange(1, len(options) + 1)
    matrices = {}
    from scipy.spatial import cKDTree

    for seq, (idx, size, slc) in zip(search, options):
        feature = labels[slc] == idx
        yy, xx = np.where(_edge_pixels(feature, 1))
        xy = np.column_stack((xx + slc[1].start, yy + slc[0].start))
        matrices[int(seq)] = xy
    result = Reading("clearance", "Feature gap check", box)
    pairs = []
    for a, feature_a in matrices.items():
        tree = cKDTree(feature_a)
        for b, feature_b in matrices.items():
            if b <= a:
                continue
            dist, index = tree.query(feature_b, k=1)
            best = int(np.argmin(dist))
            ax, ay = feature_a[index[best]]
            bx, by = feature_b[best]
            x = np.rint(np.linspace(ax, bx, max(2, ceil(dist[best] * 2)))).astype(int)
            y = np.rint(np.linspace(ay, by, len(x))).astype(int)
            supported = bool(np.all(valid[y, x]))
            pairs.append((float(dist[best]), a, b, (ax, ay), (bx, by), supported))
    pairs.sort()
    known = [p[0] for p in pairs if p[-1]]
    result.metric("Features compared", len(options))
    result.metric("Nearest supported gap", min(known) if known else None, "px")
    result.metric("Pairs below warning clearance", sum(v < limit for v in known))
    for d, a, b, u, v, supported in pairs[:100]:
        p1 = Point(box.x + u[0], box.y + u[1])
        p2 = Point(box.x + v[0], box.y + v[1])
        if supported and d < limit:
            result.segment([p1, p2], "", "magenta")
        result.rows.append({"First island": int(a), "Second island": int(b),
                            "Clear gap px": scalar(d) if supported else None,
                            "Clear gap mm": setup.mm(d) if supported else None,
                            "First original": p1.dump(), "Second original": p2.dump(),
                            "Support": "direct gap" if supported else "missing path evidence"})
    result.notes.append("The separation uses nearest real island contour pixels. A line going through missing evidence gets no distance.")
    result.value.update(source_role=role, threshold=limit)
    return result, {role}
