"""Physical sheet placement, plate controls and regional proof checks."""

from dataclasses import dataclass
from math import ceil, floor

import numpy as np

from .calibration import PhysicalFrame
from .model import BenchError, Point, Reading, describe, require_support, scalar
from .pixels import coordinate_grid, luminance, masked_mean, sample
from .separations import composite


@dataclass(frozen=True)
class Sheet:
    width: float
    height: float
    left: float
    top: float
    right: float
    bottom: float
    gutter_x: float
    gutter_y: float

    @classmethod
    def from_options(cls, opts):
        w = opts.number("sheet_width", 297, 40, 1600)
        h = opts.number("sheet_height", 210, 40, 1600)
        m = opts.bounded_numbers("sheet_margins", [8, 8, 8, 8], 4, 0, min(w, h) / 2 - 2)
        if m[0] + m[2] >= w - 3 or m[1] + m[3] >= h - 3:
            raise BenchError("The gripper and trim margins leave no usable sheet.")
        gx = opts.number("gutter_x", 4, 0, 100)
        gy = opts.number("gutter_y", 4, 0, 100)
        return cls(w, h, *m, gx, gy)

    def dump(self):
        return {"width_mm": self.width, "height_mm": self.height,
                "left_mm": self.left, "top_mm": self.top, "right_mm": self.right,
                "bottom_mm": self.bottom, "gutter_x_mm": self.gutter_x, "gutter_y_mm": self.gutter_y}

    @property
    def inside_width(self):
        return self.width - self.left - self.right

    @property
    def inside_height(self):
        return self.height - self.top - self.bottom


@dataclass(frozen=True)
class Piece:
    number: int
    x: float
    y: float
    width: float
    height: float
    turn: int

    def dump(self):
        return {"slot": self.number, "x": scalar(self.x, 6), "y": scalar(self.y, 6),
                "width": scalar(self.width, 6), "height": scalar(self.height, 6), "rotation": self.turn}


def sheet_grid(sheet, width, height, mode, requested):
    if min(width, height) < 0.5:
        raise BenchError("The prepared image has a physical side below half a millimeter.")
    if mode == "portrait":
        turn = 0
    elif mode == "landscape":
        width, height = height, width
        turn = 90
    else:
        rows = floor((sheet.inside_height + sheet.gutter_y + 1e-8) / (height + sheet.gutter_y))
        cols = floor((sheet.inside_width + sheet.gutter_x + 1e-8) / (width + sheet.gutter_x))
        other_rows = floor((sheet.inside_height + sheet.gutter_y + 1e-8) / (width + sheet.gutter_y))
        other_cols = floor((sheet.inside_width + sheet.gutter_x + 1e-8) / (height + sheet.gutter_x))
        turn = 90 if other_rows * other_cols > rows * cols else 0
        if turn:
            width, height = height, width
    cols = min(18, floor((sheet.inside_width + sheet.gutter_x + 1e-8) / (width + sheet.gutter_x)))
    rows = min(18, floor((sheet.inside_height + sheet.gutter_y + 1e-8) / (height + sheet.gutter_y)))
    if min(cols, rows) < 1:
        raise BenchError("The physical work crop does not fit this sheet with the requested margins.")
    places = []
    for i in range(min(cols * rows, requested)):
        x = sheet.left + (i % cols) * (width + sheet.gutter_x)
        y = sheet.top + (i // cols) * (height + sheet.gutter_y)
        places.append(Piece(i + 1, x, y, width, height, turn))
    return places, rows, cols


def _axis_lines(x, y, width, height, gap, arm):
    marks = []
    for u, hx in ((x, -1), (x + width, 1)):
        for v, hy in ((y, -1), (y + height, 1)):
            marks.append((u + hx * gap, v, u + hx * (gap + arm), v))
            marks.append((u, v + hy * gap, u, v + hy * (gap + arm)))
    return marks


def trim_lines(sheet, pieces, gap, arm):
    segments = []
    for copy in pieces:
        for x0, y0, x1, y1 in _axis_lines(copy.x, copy.y, copy.width, copy.height, gap, arm):
            if not (0 <= min(x0, x1) <= max(x0, x1) <= sheet.width
                    and 0 <= min(y0, y1) <= max(y0, y1) <= sheet.height):
                continue
            if any(p.number != copy.number and
                   max(x0, x1) > p.x and min(x0, x1) < p.x + p.width and
                   max(y0, y1) > p.y and min(y0, y1) < p.y + p.height for p in pieces):
                continue
            segments.append([scalar(v, 6) for v in (x0, y0, x1, y1)])
    return segments


def sheet_plan(sources, setup):
    opts = setup.options
    physical = PhysicalFrame.from_scale(setup.scale)
    sheet = Sheet.from_options(opts)
    requested = opts.integer("sheet_copies", 4, 1, 100)
    mode = opts.choice("sheet_orientation", "fit", ("fit", "portrait", "landscape"))
    copies, rows, columns = sheet_grid(sheet, setup.box.width * physical.scale,
                                     setup.box.height * physical.scale, mode, requested)
    gap = opts.number("trim_gap", 1.2, 0.2, 20)
    arm = opts.number("trim_arm", 2.5, 0.5, 16)
    marks = trim_lines(sheet, copies, gap, arm)
    result = Reading("sheet", "Sheet preview", setup.box)
    result.metric("Requested copies", requested)
    result.metric("Placed copies", len(copies))
    result.metric("Grid capacity", rows * columns)
    result.metric("Usable width", scalar(sheet.inside_width), "mm")
    result.metric("Usable height", scalar(sheet.inside_height), "mm")
    result.metric("Crop marks that fit", len(marks))
    result.metric("Area occupied", scalar(sum(p.width * p.height for p in copies) / (sheet.width * sheet.height) * 100, 2), "%")
    result.outline(setup.box, "Original production crop", "cyan")
    native = (setup.box.width * physical.scale, setup.box.height * physical.scale)
    result.rows.extend({"Copy": p.number, "X mm": scalar(p.x), "Y mm": scalar(p.y),
                        "Width mm": scalar(p.width), "Height mm": scalar(p.height), "Turn °": p.turn}
                       for p in copies)
    result.value.update(sheet=sheet.dump(), places=[p.dump() for p in copies], trim_segments=marks,
                        source_size_mm=[scalar(v, 6) for v in native], crop=setup.box.dump(),
                        adoption_origin=setup.scale.origin.dump(),
                        adoptable_as=["sheet"], preview="sheet")
    if len(copies) < requested:
        result.notes.append("Only the copies that fit at the selected original ruler scale are shown.")
    result.notes.append("The press sheet does not scale any piece. It can rotate every piece 90 degrees when that fits more copies.")
    return result, {"reference"}


def physical_limits(sources, setup):
    source = sources["reference"]
    frame = PhysicalFrame.from_scale(setup.scale)
    opts = setup.options
    bounding = opts.bounded_numbers("physical_limits", [0, 0, 180, 110], 4, -2000, 2000)
    left, top, right, bottom = bounding
    if right <= left or bottom <= top:
        raise BenchError("Physical limits need a positive width and height.")
    cut = opts.number("border_warning_mm", 3.5, 0, min(right - left, bottom - top) / 2)
    load = opts.number("trim_luma", 0.45, 0.01, 0.95)
    x, y = coordinate_grid(setup.box)
    u = ((x - frame.ox) * frame.ux + (y - frame.oy) * frame.uy) * frame.scale
    v = ((x - frame.ox) * frame.vx + (y - frame.oy) * frame.vy) * frame.scale
    opaque = source.valid[setup.box.slices]
    gray = source.gray[setup.box.slices]
    active = opaque & (gray <= load)
    require_support(opaque, 20, "The physical check needs original-supported points.")
    sd = np.minimum.reduce([u - left, v - top, right - u, bottom - v])
    inside = sd >= 0
    near = inside & (sd <= cut)
    outside = ~inside
    limit_points = [frame.original(a, b) for a, b in ((left, top), (right, top), (right, bottom), (left, bottom))]
    inner_points = [frame.original(a, b) for a, b in (
        (left + cut, top + cut), (right - cut, top + cut),
        (right - cut, bottom - cut), (left + cut, bottom - cut))]
    result = Reading("limit", "Physical trim guard", setup.box)
    result.segment(limit_points, "Trim boundary", "cyan", True)
    if cut > 0:
        result.segment(inner_points, "Warning boundary", "magenta", True)
    result.metric("Ink outside trim", int(np.count_nonzero(active & outside)), "px²")
    result.metric("Ink near trim inside sheet", int(np.count_nonzero(active & near)), "px²")
    result.metric("Unsupported region inside trim", int(np.count_nonzero(~opaque & inside)), "px²")
    for label, region in (("Inside with margin", inside & ~near), ("Warning band", near), ("Outside", outside)):
        support = region & opaque
        present = int(np.count_nonzero(support))
        ris = int(np.count_nonzero(active & region))
        result.rows.append({"Zone": label, "Opaque": present, "Ink": ris,
                            "Ink area mm²": setup.area_mm2(ris), "Unknown": int(np.count_nonzero(region & ~opaque))})
    result.notes.append("The trim guard places physical guides in the original using the marked ruler direction.")
    result.value.update(bounds_mm=bounding, warning_mm=cut)
    return result, {"reference"}


def _proof_comparison(job, sources, setup, adopted, paper):
    if "proof" not in sources:
        raise BenchError("Attach a real proof image to check it against the plates.")
    opts = setup.options
    output, valid, plate = composite(job, sources, setup, adopted, paper)
    proof = sources["proof"]
    where = opts.values.get("proof_placement", adopted.get("proof"))
    from .model import Affine

    placement = Affine.parse(where)
    x, y = coordinate_grid(setup.box)
    x, y = placement.inverse().arrays(x, y)
    actual, present = sample(proof, x, y, rgb=True)
    preview = output[..., :3].astype(np.float32) / 255
    joined = valid & present
    require_support(joined, 25, "The preview and the actual proof have insufficient common original evidence.")
    return preview, actual, joined, {p.role for p in plate} | {"proof"}


def proof_difference(job, sources, setup, adopted, paper):
    preview, actual, joined, roles = _proof_comparison(job, sources, setup, adopted, paper)
    opts = setup.options
    span = opts.number("proof_tolerance", 0.12, 0.01, 0.85)
    x_cells = opts.integer("proof_columns", 6, 2, 18)
    y_cells = opts.integer("proof_rows", 5, 2, 18)
    require_percent = opts.number("proof_min_coverage", 0.6, 0.15, 1)
    distances = np.sqrt(np.mean((actual - preview) ** 2, axis=2))
    bright = luminance(actual) - luminance(preview)
    report = Reading("proofdiff", "Actual proof deviation", setup.box)
    report.metric("Common evidence", int(np.count_nonzero(joined)), "px²")
    report.metric("Color difference median", describe(distances[joined])["median"])
    report.metric("Common above tolerance", scalar(100 * np.mean(distances[joined] > span), 2), "%")
    from .paper import grid_boxes

    tested = 0
    for row, col, box in grid_boxes(setup.box, x_cells, y_cells):
        rel = box.translated(-setup.box.x, -setup.box.y)
        support = joined[rel.slices]
        count = int(np.count_nonzero(support))
        rate = count / box.area
        if count < 8 or rate < require_percent:
            report.rows.append({"Row": row + 1, "Column": col + 1, "Support %": scalar(rate * 100, 2),
                                "Median difference": None, "Signed luma shift": None})
            continue
        tested += 1
        magnitude = describe(distances[rel.slices][support])
        shift = describe(bright[rel.slices][support])
        if magnitude["median"] > span:
            report.outline(box, "", "magenta")
        report.rows.append({"Row": row + 1, "Column": col + 1, "Support %": scalar(rate * 100, 2),
                            "Median difference": magnitude["median"], "Difference p90": magnitude["p90"],
                            "Signed luma shift": shift["median"]})
    report.metric("Measured cells", tested)
    report.value.update(gate=span, source_roles=list(sorted(roles)))
    report.notes.append("Difference is relative to the current RGB preview. It does not measure a color-managed or spectrometric tolerance.")
    return report, roles


def proof_traverse(job, sources, setup, adopted, paper):
    preview, actual, mask, roles = _proof_comparison(job, sources, setup, adopted, paper)
    box = setup.box
    from .pixels import line_grid, sample_channel

    half = setup.options.integer("proof_line_width", 4, 0, 22)
    t, px, py = line_grid(*setup.line, half)
    x, y = px - box.x, py - box.y
    live = sample_channel(mask.astype(np.float32), x, y) >= 0.98
    require_support(live, 6, "The line crosses too little original evidence shared by the actual and the digital proof.")
    v = sample_channel(luminance(preview), x, y)
    u = sample_channel(luminance(actual), x, y)
    model, nn = masked_mean(v, live)
    obs, oo = masked_mean(u, live)
    diff = obs - model
    report = Reading("proofline", "Actual versus plate line", box)
    report.metric("Line length", scalar(t[-1]), "px")
    report.metric("Stations with both originals", int(np.count_nonzero(nn)))
    report.metric("Median luma difference", describe(diff)["median"])
    report.metric("Luma RMS error", scalar(np.sqrt(np.nanmean(diff**2))))
    report.curve("Predicted luma", t, model, "luma")
    report.curve("Actual proof luma", t, obs, "luma")
    report.curve("Signed difference", t, diff, "luma")
    report.segment(setup.line, "Actual proof line", "cyan")
    stride = max(1, ceil(len(t) / 145))
    for i in range(0, len(t), stride):
        report.rows.append({"Along px": scalar(t[i]), "Along mm": setup.mm(t[i]),
                            "Original X": scalar(px[half, i]), "Original Y": scalar(py[half, i]),
                            "Footprint samples": int(oo[i]), "Expected": scalar(model[i]),
                            "Observed": scalar(obs[i]), "Residual": scalar(diff[i])})
    report.value.update(source_roles=list(sorted(roles)), probe_half_width=half)
    report.notes.append("Both profiles average the same set of original-supported samples.")
    return report, roles
