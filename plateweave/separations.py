"""Per-plate coverage and a source-aware composite on the reference grid."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import ndimage

from .model import Affine, BenchError, Box, Point, Reading, describe, require_support, scalar
from .pixels import alpha_rgba, coordinate_grid, luminance, normalized_ink, paper_reference, positioned, sample


@dataclass
class Layer:
    role: str
    title: str
    coverage: np.ndarray
    support: np.ndarray
    placement: Affine
    color: tuple[int, int, int]
    strength: float

    def hard(self, threshold):
        return self.support & (self.coverage >= threshold)


def _paper_map(opts):
    supplied = opts.values.get("paper_by_role", {})
    if not isinstance(supplied, dict):
        raise BenchError("Blank paper levels must be assigned to their own plate role.")
    names = ("reference", "cyan", "magenta", "yellow")
    if set(supplied) - set(names):
        raise BenchError("A blank threshold was provided for an unknown ink role.")
    return supplied


def _native_paper(source, opts, role, sampled):
    given = _paper_map(opts).get(role)
    if given is None:
        if role == "reference" and sampled is not None:
            return sampled
        return opts.number("paper_white", 0.96, 0.15, 1)
    if not isinstance(given, dict):
        raise BenchError("Each plate blank can be set from a gray value or an original rectangle.")
    if "box" in given:
        box = Box.parse(given["box"], source.width, source.height, minimum=4)
        return paper_reference(source, box)[0]
    raw = opts.bounded_numbers("paper_range", [0.15, 1], 2, 0.15, 1)
    level = float(given.get("level", 0))
    if not raw[0] <= level <= raw[1]:
        raise BenchError("Original blank levels must stay within the accepted range.")
    return level


def _plate_placements(job, opts, adopted):
    raw = opts.values.get("placements", job.settings.get("placements", {}))
    if not isinstance(raw, dict):
        raise BenchError("Supply geometric placements by plate role.")
    return {ink.role: Affine() if ink.role == "reference" else Affine.parse(
        raw.get(ink.role, adopted.get(ink.role))) for ink in job.inks}


def _plate_polarity(opts, role):
    by_role = opts.values.get("polarity_by_role", {})
    if not isinstance(by_role, dict):
        raise BenchError("Plate polarities need named image roles.")
    polarity = by_role.get(role, opts.choice("plate_polarity", "dark", ("dark", "light")))
    if polarity not in ("dark", "light"):
        raise BenchError("A plate polarity must be dark or light.")
    return polarity == "dark"


def layers(job, sources, setup, adopted, roles=None, sampled_paper=None):
    if setup.box.area > 1_550_000:
        raise BenchError("Keep the composite rectangle below 1.55 million original pixels.")
    opts = setup.options
    placements = _plate_placements(job, opts, adopted)
    out = []
    for ink in job.inks:
        role = ink.role
        if role not in sources or roles is not None and role not in roles:
            continue
        source = sources[role]
        dark = _plate_polarity(opts, role)
        paper = _native_paper(source, opts, role, sampled_paper)
        if not dark and "paper_by_role" not in opts.values and sampled_paper is None:
            paper = opts.number("film_floor", 0.08, 0.01, 0.90)
        if role == "reference":
            gray = source.gray[setup.box.slices]
            valid = source.valid[setup.box.slices]
        else:
            gray, valid = positioned(source, setup.box, placements[role])
        amount = normalized_ink(gray, paper, dark)
        amount[~valid] = 0
        out.append(Layer(role, ink.title, amount, valid, placements[role], ink.color, ink.strength))
    if not out:
        raise BenchError("Attach a color plate before measuring coverage.")
    return out


def joint_support(layer_list, policy):
    masks = [layer.support for layer in layer_list]
    if policy == "common":
        return np.logical_and.reduce(masks)
    if policy == "reference":
        return masks[0]
    return np.logical_or.reduce(masks)


def _mix_color(covered, layers_data, paper):
    units = np.array(paper, dtype=np.float32) / 255
    output = np.broadcast_to(units, (*covered[0].shape, 3)).copy()
    for amount, layer in zip(covered, layers_data):
        color = np.array(layer.color, dtype=np.float32) / 255
        attenuation = amount[..., None] * layer.strength * (1 - color)
        output *= 1.0 - np.clip(attenuation, 0, 1)
    return output


def composite(job, sources, setup, adopted, sampled_paper=None):
    opts = setup.options
    support_mode = opts.choice("support_mode", "common", ("common", "reference", "any"))
    color = opts.bounded_numbers("paper_color", [249, 246, 231], 3, 0, 255)
    threshold = opts.number("plate_threshold", 0.45, 0.02, 0.98)
    style = opts.choice("ink_render", "continuous", ("continuous", "solid"))
    plate_data = layers(job, sources, setup, adopted, sampled_paper=sampled_paper)
    valid = joint_support(plate_data, support_mode)
    require_support(valid, 12, "The selected plates have too little common support here.")
    covered = [layer.coverage if style == "continuous" else layer.hard(threshold).astype(np.float32)
               for layer in plate_data]
    blend = _mix_color(covered, plate_data, color)
    return alpha_rgba(blend, valid), valid, plate_data


def footprint_map(plate_data, threshold):
    return np.stack([p.hard(threshold) for p in plate_data]).sum(axis=0)


def _coverage_row(layer, threshold, setup):
    support = int(np.count_nonzero(layer.support))
    printed = int(np.count_nonzero(layer.hard(threshold)))
    stats = describe(layer.coverage[layer.support])
    return {"Plate": layer.title, "Role": layer.role, "Opaque pixels": support,
            "Missing pixels": int(layer.support.size - support), "Printed pixels": printed,
            "Printed %": scalar(printed * 100 / support, 2) if support else None,
            "Area mm²": setup.area_mm2(printed), "Ink mean": stats["mean"],
            "Ink median": stats["median"], "Ink p90": stats["p90"]}


def coverage_reading(job, sources, setup, adopted, sampled_paper):
    opts = setup.options
    threshold = opts.number("plate_threshold", 0.45, 0.02, 0.98)
    plate_data = layers(job, sources, setup, adopted, sampled_paper=sampled_paper)
    result = Reading("coverage", "Plate coverage", setup.box)
    result.rows.extend(_coverage_row(p, threshold, setup) for p in plate_data)
    result.metric("Plate count", len(plate_data))
    result.metric("Work rectangle", setup.box.area, "px²")
    result.metric("Common evidence", scalar(np.mean(joint_support(plate_data, "common")) * 100, 2), "%")
    max_ink = max(row["Printed pixels"] for row in result.rows)
    result.metric("Largest solid plate footprint", max_ink, "px²")
    result.metric("Solid threshold", scalar(threshold * 100, 1), "%")
    result.outline(setup.box, "Measured rectangle", "cyan")
    result.notes.append("Each plate denominator is its own opaque footprint after placement. Missing evidence never counts as paper.")
    result.value.update(threshold=threshold, role_rows=result.rows, adoptable_as=["coverage_cut"])
    return result, {p.role for p in plate_data}


def _components(mask, minimum, cap):
    img, n = ndimage.label(mask, ndimage.generate_binary_structure(2, 1))
    if n == 0:
        return []
    sizes = np.bincount(img.ravel())
    objects = ndimage.find_objects(img)
    viable = np.flatnonzero(sizes[1:] >= minimum) + 1
    areas = []
    for idx in sorted(viable, key=lambda n: (-int(sizes[n]), int(n)))[:cap]:
        s = objects[idx - 1]
        member = img[s] == idx
        cy, cx = np.mean(np.argwhere(member), axis=0)
        box = Box(s[1].start, s[0].start, s[1].stop - s[1].start, s[0].stop - s[0].start)
        areas.append((int(sizes[idx]), box, Point(cx + box.x, cy + box.y)))
    return areas


def overlap_reading(job, sources, setup, adopted, sampled_paper):
    opts = setup.options
    threshold = opts.number("plate_threshold", 0.45, 0.02, 0.98)
    required_layers = opts.integer("overlap_layers", 2, 2, 4)
    piece_area = opts.integer("overlap_piece", 18, 1, 10_000)
    plate_data = layers(job, sources, setup, adopted, sampled_paper=sampled_paper)
    if len(plate_data) < required_layers:
        raise BenchError("Attach enough separated color plates to supply the overlap count.")
    all_live = joint_support(plate_data, "common")
    require_support(all_live, 12, "The selected plates lack a common original-supported area.")
    footprints = footprint_map(plate_data, threshold)
    total_ink = np.sum(np.stack([p.coverage * p.strength for p in plate_data]), axis=0)
    thick = all_live & (footprints >= required_layers)
    heatmaps = opts.switch("mark_overlap_parts", True)
    result = Reading("overlap", "Overlap and ink load", setup.box)
    result.metric("Common support", int(np.count_nonzero(all_live)), "px²")
    result.metric("Confirmed overlap", int(np.count_nonzero(thick)), "px²")
    result.metric("Confirmed overlap area", setup.area_mm2(np.count_nonzero(thick)), "mm²")
    result.metric("Maximum stacked ink", scalar(np.max(total_ink[all_live]) * 100), "%")
    for u, v in combinations(plate_data, 2):
        support = u.support & v.support
        actual = u.hard(threshold) & v.hard(threshold) & support
        count = int(np.count_nonzero(actual))
        total = int(np.count_nonzero(support))
        result.rows.append({"Plate pair": f"{u.title} + {v.title}", "Common pixels": total,
                            "Pair solid overlap": count, "Pair overlap %": scalar(count * 100 / total) if total else None})
    if heatmaps:
        components = _components(thick, piece_area, 40)
        for k, (area, region, pt) in enumerate(components, start=1):
            native = region.translated(setup.box.x, setup.box.y)
            result.outline(native, str(k), "magenta")
            result.dot(pt.shove(setup.box.x, setup.box.y), f"{area}px", "magenta", 2)
        result.metric("Outlined overlap groups", len(components))
    result.value.update(threshold=threshold, required_layers=required_layers)
    result.notes.append("The total counts an overlap only where all included plates have original evidence. Pair rows use pairwise support.")
    return result, {p.role for p in plate_data}


def composite_reading(job, sources, setup, adopted, sampled_paper):
    image, valid, plate_data = composite(job, sources, setup, adopted, sampled_paper)
    threshold = setup.options.number("plate_threshold", 0.45, 0.02, 0.98)
    visible = image[..., :3] / 255
    luma = luminance(visible)
    result = Reading("overlay", "Color plate composite", setup.box)
    result.metric("Included inks", len(plate_data))
    result.metric("Supported preview", scalar(np.mean(valid) * 100, 2), "%")
    result.metric("Median preview luma", describe(luma[valid])["median"])
    result.metric("Full stack at solid threshold", int(np.count_nonzero((footprint_map(plate_data, threshold) == len(plate_data)) & valid)), "px²")
    result.rows.extend(_coverage_row(layer, threshold, setup) for layer in plate_data)
    result.value.update(preview="composite", preview_box=setup.box.dump(),
                        source_roles=[layer.role for layer in plate_data])
    result.notes.append("This preview mixes the chosen ink swatches using the supported RGB layers.")
    return result, set(result.value["source_roles"])


def plate_crop(job, sources, setup, adopted, sampled_paper):
    opts = setup.options
    available = tuple(ink.role for ink in job.inks if ink.role in sources)
    role = opts.choice("source_role", "reference", available)
    selected = layers(job, sources, setup, adopted, roles={role}, sampled_paper=sampled_paper)[0]
    threshold = opts.number("plate_threshold", 0.45, 0.02, 0.98)
    require_support(selected.support, 12, "The selected plate has too little original evidence in this crop.")
    output = opts.choice("plate_output", "binary", ("binary", "gray"))
    if output == "binary":
        grayscale = 1.0 - selected.hard(threshold).astype(np.float32)
    else:
        grayscale = 1.0 - selected.coverage
    return alpha_rgba(grayscale, selected.support), selected, threshold


def plate_reading(job, sources, setup, adopted, sampled_paper):
    cropped, selected, threshold = plate_crop(job, sources, setup, adopted, sampled_paper)
    result = Reading("plate", "Plate film preview", setup.box)
    main = _coverage_row(selected, threshold, setup)
    result.rows.append(main)
    result.metric("Source plate", selected.title)
    result.metric("Opaque output", scalar(np.mean(cropped[..., 3] == 255) * 100, 2), "%")
    result.metric("Solid coverage", main["Printed %"], "%")
    result.metric("Origin X", setup.box.x, "px")
    result.metric("Origin Y", setup.box.y, "px")
    result.outline(setup.box, "Film area", "cyan")
    result.value.update(preview="plate", role=selected.role, placement=selected.placement.dump())
    result.notes.append("The download retains original reference size. Unsupported pixels remain transparent in the film PNG.")
    return result, {"reference", selected.role}


def paint_probe(job, sources, setup, adopted, sampled_paper, pt):
    if not setup.box.contains(pt):
        raise BenchError("Choose an original position inside the composite work rectangle.")
    lx, ly = round(pt.x), round(pt.y)
    patch = Box(lx, ly, 1, 1)
    x, y = coordinate_grid(patch)
    options = setup.options
    colors = []
    placements = _plate_placements(job, options, adopted)
    for ink in job.inks:
        if ink.role not in sources:
            continue
        source = sources[ink.role]
        placement = placements[ink.role]
        inv = placement.inverse()
        u, v = inv.arrays(x, y)
        values, valid = sample(source, u, v)
        paper = _native_paper(source, options, ink.role, sampled_paper)
        dark = _plate_polarity(options, ink.role)
        strength = normalized_ink(values, paper, dark)[0, 0] if valid[0, 0] else None
        colors.append({"role": ink.role, "title": ink.title, "source_xy": [scalar(u[0, 0]), scalar(v[0, 0])],
                       "visible": bool(valid[0, 0]), "ink": scalar(strength)})
    return {"original_reference_xy": pt.dump(), "plates": colors}
