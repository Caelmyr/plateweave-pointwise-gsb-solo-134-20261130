"""Two-wheel flattening carriage ticket on the Plate transfer line, and first-piece verification."""

import numpy as np

from .filmqc import transfer_options, transfer_profile
from .model import BenchError, Point, Reading, Setup, scalar, timestamp
from .pixels import line_grid, sample

# Workshop-locked carriage settings: (left wheel center from guide start mm, wheel center span mm).
LOCKED_SETTINGS = (("A", 16.0, 48.0), ("B", 8.0, 60.0), ("C", 19.0, 70.0))
WHEEL_HALF_MM = 1.0       # each wheel claims 1 mm on either side of its center along the guide
CARRIAGE_TRAVEL_MM = 4.0  # the carriage walks continuously from nominal-4 to nominal+4 mm
REQUIRED_CLEARANCE_MM = 1.0
VERIFY_TOLERANCE_MM = 1.0
SWEEP_MM = CARRIAGE_TRAVEL_MM + WHEEL_HALF_MM


def guide_frame(setup):
    """Measure millimetres along the guide starting from its left end."""
    if setup.scale is None:
        raise BenchError("Mark a known ruler on the original before opening a wheel ticket.")
    start, end = setup.line
    if (end.x, end.y) < (start.x, start.y):
        start, end = end, start
    length_px = start.distance(end)
    ux = (end.x - start.x) / length_px
    uy = (end.y - start.y) / length_px
    return start, ux, uy, length_px * setup.scale.mm_per_pixel


def along_mm(point, origin, ux, uy, mm_per_px):
    return ((point.x - origin.x) * ux + (point.y - origin.y) * uy) * mm_per_px


def guide_point(origin, ux, uy, mm_per_px, at_mm):
    px = at_mm / mm_per_px
    return Point(origin.x + ux * px, origin.y + uy * px)


def _runs_mm(axis, x, y, half, runs, origin, ux, uy, mm_per_px):
    spans = []
    for a, b in runs:
        first = Point(float(x[half, a]), float(y[half, a]))
        last = Point(float(x[half, b - 1]), float(y[half, b - 1]))
        d0 = along_mm(first, origin, ux, uy, mm_per_px)
        d1 = along_mm(last, origin, ux, uy, mm_per_px)
        spans.append((min(d0, d1), max(d0, d1)))
    return sorted(spans)


def evaluate_settings(guide_mm, runs_mm):
    """Clearance of every locked setting; sign at most one, never a dominated one."""
    table = []
    for name, left_center, span in LOCKED_SETTINGS:
        right_center = left_center + span
        narrowest, limit = None, ""
        for label, center in (("Left wheel", left_center), ("Right wheel", right_center)):
            lo, hi = center - SWEEP_MM, center + SWEEP_MM
            gaps = [(lo, f"{label} sweep to guide start"),
                    (guide_mm - hi, f"{label} sweep to guide end")]
            for a, b in runs_mm:
                gaps.append((max(a - hi, lo - b), f"{label} sweep to ink {a:.2f}–{b:.2f} mm"))
            for gap, cause in gaps:
                if narrowest is None or gap < narrowest:
                    narrowest, limit = gap, cause
        table.append({"setting": name, "left_center_mm": left_center, "span_mm": span,
                      "right_center_mm": right_center, "sweep_mm": [left_center - SWEEP_MM, right_center + SWEEP_MM],
                      "narrowest_mm": narrowest, "limited_by": limit,
                      "qualified": narrowest >= REQUIRED_CLEARANCE_MM, "signed": False})
    qualified = [row for row in table if row["qualified"]]
    signed = None
    if qualified:
        # A wider span flattens a larger area; a larger clearance leaves fewer marks.
        # Signing the span-first best never signs a setting another qualified setting dominates.
        signed = max(qualified, key=lambda row: (row["span_mm"], row["narrowest_mm"]))
        signed["signed"] = True
    return table, signed


def wheel_ticket(sources, setup, references):
    source = sources["reference"]
    opts = setup.options
    half, gate, min_support, choose = transfer_options(opts)
    paper = references.get("reference", opts.number("paper_white", 0.96, .15, 1))
    origin, ux, uy, guide_mm = guide_frame(setup)
    axis, x, y, known, good, opt, runs = transfer_profile(
        source, setup.line, setup.box, half, gate, min_support, paper, choose)
    if not np.all(good):
        raise BenchError("This guide has stations without full source evidence, "
                         "so no wheel ticket can be issued for it.")
    mm_per_px = setup.scale.mm_per_pixel
    runs_mm = _runs_mm(axis, x, y, half, runs, origin, ux, uy, mm_per_px)
    table, signed = evaluate_settings(guide_mm, runs_mm)
    reading = Reading("wheel", "Pressure wheel ticket", setup.box)
    reading.segment(setup.line, "Ticket guide", "blue")
    for a, b in runs_mm:
        reading.segment([guide_point(origin, ux, uy, mm_per_px, a),
                         guide_point(origin, ux, uy, mm_per_px, b)], "", "cyan")
    if signed:
        for center, tag in ((signed["left_center_mm"], "L"), (signed["right_center_mm"], "R")):
            reading.segment([guide_point(origin, ux, uy, mm_per_px, center - SWEEP_MM),
                             guide_point(origin, ux, uy, mm_per_px, center + SWEEP_MM)],
                            f"Wheel {tag} swept band", "magenta")
            reading.dot(guide_point(origin, ux, uy, mm_per_px, center), f"{tag} nominal", "magenta", 4)
    reading.metric("Guide length", scalar(guide_mm, 3), "mm")
    reading.metric("Forbidden ink runs", len(runs_mm))
    reading.metric("Qualified locked settings", sum(1 for row in table if row["qualified"]))
    if signed:
        reading.metric("Signed setting", signed["setting"])
        reading.metric("Wheel span", scalar(signed["span_mm"]), "mm")
        reading.metric("Narrowest clearance in travel", scalar(signed["narrowest_mm"], 3), "mm")
        reading.metric("Right wheel center at nominal", scalar(signed["right_center_mm"]), "mm")
        reading.metric("Left wheel center at nominal", scalar(signed["left_center_mm"]), "mm")
    for i, (a, b) in enumerate(runs_mm, start=1):
        reading.rows.append({"Kind": "Forbidden ink", "Run": i, "Start mm": scalar(a, 3),
                             "End mm": scalar(b, 3), "Length mm": scalar(b - a, 3)})
    for row in table:
        reading.rows.append({"Kind": "Carriage setting", "Setting": row["setting"],
                             "Left center mm": scalar(row["left_center_mm"]),
                             "Span mm": scalar(row["span_mm"]),
                             "Right center mm": scalar(row["right_center_mm"]),
                             "Narrowest clearance mm": scalar(row["narrowest_mm"], 3),
                             "Tightest at": row["limited_by"],
                             "Qualified": bool(row["qualified"]), "Signed": bool(row["signed"])})
    reading.value.update(
        source_role="reference", qualified=bool(signed),
        signed_setting=signed["setting"] if signed else None,
        span_mm=scalar(signed["span_mm"]) if signed else None,
        narrowest_clearance_mm=scalar(signed["narrowest_mm"], 3) if signed else None,
        right_wheel_center_mm=scalar(signed["right_center_mm"]) if signed else None,
        left_wheel_center_mm=scalar(signed["left_center_mm"]) if signed else None,
        guide_length_mm=scalar(guide_mm, 3),
        ink_runs_mm=[[scalar(a, 3), scalar(b, 3)] for a, b in runs_mm],
        carriage_travel_mm=CARRIAGE_TRAVEL_MM, wheel_half_mm=WHEEL_HALF_MM,
        required_clearance_mm=REQUIRED_CLEARANCE_MM, verify_tolerance_mm=VERIFY_TOLERANCE_MM,
        locked_settings=[{key: (scalar(value, 3) if isinstance(value, float) else value)
                          for key, value in row.items()} for row in table])
    reading.notes.append("Millimetres are read from the left end of the ticket guide with the marked ruler. "
                         "Every solid run of the Plate transfer line is a no-roll zone, even a single-station run.")
    reading.notes.append(f"Each wheel claims {WHEEL_HALF_MM:g} mm either side of its center and the carriage walks "
                         f"{CARRIAGE_TRAVEL_MM:g} mm either side of nominal; the swept band must keep "
                         f"{REQUIRED_CLEARANCE_MM:g} mm clear of every ink run and both guide ends.")
    if signed:
        reading.notes.append(f"Setting {signed['setting']} is signed: among the qualified locked settings it has the "
                             "widest wheel span, ties going to the larger minimum clearance. A setting another "
                             "qualified setting matches or beats on both counts is never signed.")
    else:
        detail = "; ".join(f"{row['setting']} reaches only {row['narrowest_mm']:.2f} mm at "
                           f"{row['limited_by'].lower()}" for row in table)
        reading.notes.append("No locked carriage setting keeps the required clearance for the whole travel, "
                             f"so no setting is signed ({detail}). Move the guide or release the film unrolled.")
    return reading, {"reference"}


def _proof_blank(proof, setup, half):
    """Blank level of the returned white pressure strip, from the photo's own guide samples."""
    axis, x, y = line_grid(*setup.line, half)
    values, valid = sample(proof, x, y)
    box = setup.box
    valid &= (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
    pool = values[valid]
    if pool.size < 40:
        raise BenchError("The returned photo has too little guide evidence to verify this ticket.")
    blank = float(np.median(pool))
    if blank < 0.2:
        raise BenchError("The returned photo guide is too dark to be the white pressure strip.")
    return blank


def verify_ticket(job, entry, proof):
    value = entry["data"].get("value", {})
    if not value.get("qualified") or value.get("signed_setting") is None:
        raise BenchError("This wheel ticket signed no carriage setting, so it cannot be accepted.")
    method = entry["method"]
    payload = dict(method)
    if isinstance(method.get("options"), dict):
        payload.update(method["options"])
    setup = Setup.parse(proof.width, proof.height, payload)
    if setup.scale is None:
        raise BenchError("The saved ticket has no ruler to verify against.")
    half, gate, min_support, choose = transfer_options(setup.options)
    blank = _proof_blank(proof, setup, half)
    axis, x, y, known, good, opt, runs = transfer_profile(
        proof, setup.line, setup.box, half, gate, min_support, blank, choose)
    origin, ux, uy, _ = guide_frame(setup)
    mm_per_px = setup.scale.mm_per_pixel
    stations = len(axis)
    marks = []
    for a, b in runs:
        first = Point(float(x[half, a]), float(y[half, a]))
        last = Point(float(x[half, b - 1]), float(y[half, b - 1]))
        d0 = along_mm(first, origin, ux, uy, mm_per_px)
        d1 = along_mm(last, origin, ux, uy, mm_per_px)
        lo, hi = min(d0, d1), max(d0, d1)
        complete = bool(a and good[a - 1]) and bool(b < stations and good[b])
        marks.append({"start_mm": lo, "end_mm": hi, "mid_mm": (lo + hi) / 2, "complete": complete})
    marks.sort(key=lambda mark: mark["start_mm"])
    complete_marks = [mark for mark in marks if mark["complete"]]
    if len(complete_marks) < 2:
        raise BenchError("The returned photo does not show two complete wheel marks along the ticket "
                         "guide, so it cannot be accepted.")
    second = complete_marks[1]
    right_center = float(value["right_wheel_center_mm"])
    tolerance = float(value.get("verify_tolerance_mm") or VERIFY_TOLERANCE_MM)
    difference = second["mid_mm"] - right_center
    accepted = abs(difference) <= tolerance
    table = []
    for i, mark in enumerate(marks, start=1):
        table.append({"Mark": i, "Start mm": scalar(mark["start_mm"], 3), "End mm": scalar(mark["end_mm"], 3),
                      "Midpoint mm": scalar(mark["mid_mm"], 3), "Complete": bool(mark["complete"]),
                      "Checked": mark is second})
    message = (f"Second complete mark midpoint reads {second['mid_mm']:.3f} mm from the guide start, "
               f"{difference:+.3f} mm against the signed right wheel center "
               f"({right_center:g} mm); tolerance {tolerance:g} mm. ")
    message += "Accepted." if accepted else "Out of tolerance, so the piece cannot be accepted."
    return {"reading": entry["key"], "tool": entry["tool"], "proof_asset": job.assets["proof"],
            "verified_at": timestamp(), "signed_setting": value["signed_setting"],
            "right_wheel_center_mm": scalar(right_center),
            "observed_second_mark_mid_mm": scalar(second["mid_mm"], 3),
            "difference_mm": scalar(difference, 3), "tolerance_mm": scalar(tolerance),
            "accepted": accepted, "complete_marks": len(complete_marks), "marks": table,
            "strip_blank": scalar(blank), "message": message}
