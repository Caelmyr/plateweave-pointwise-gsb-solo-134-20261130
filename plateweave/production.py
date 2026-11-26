"""Production geometry and source-fingerprinted plate set bundles."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from math import hypot
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .calibration import PhysicalFrame
from .export import data_csv, sheet_pdf, sheet_preview
from .model import BenchError, Point, Reading, describe, require_support, scalar
from .paper import grid_boxes
from .pixels import alpha_rgba, png_bytes
from .press import Sheet, sheet_grid, trim_lines
from .separations import composite, joint_support, layers
from .store import json_bytes


@dataclass(frozen=True)
class PrintFilm:
    role: str
    crop: np.ndarray
    extent: int
    ink: int
    opaque: np.ndarray
    placement: list

    @property
    def percent(self):
        return self.extent * 100 / self.opaque.size

    def report(self, setup):
        return {"Role": self.role, "Opaque px²": self.extent, "Film solid px²": self.ink,
                "Solid area mm²": setup.area_mm2(self.ink), "Missing px²": self.opaque.size - self.extent,
                "Original evidence %": scalar(self.percent, 2), "Original placement": self.placement}


def plate_set_layout(job, sources, setup, adopted, paper):
    opts = setup.options
    frame = PhysicalFrame.from_scale(setup.scale)
    sheet = Sheet.from_options(opts)
    requested = opts.integer("set_copies", 2, 1, 48)
    rotation = opts.choice("sheet_orientation", "fit", ("fit", "portrait", "landscape"))
    width = setup.box.width * frame.scale
    height = setup.box.height * frame.scale
    grid, y, x = sheet_grid(sheet, width, height, rotation, requested)
    marks = trim_lines(sheet, grid, opts.number("trim_gap", 1.3, 0.2, 20), opts.number("trim_arm", 2.3, 0.5, 16))
    floor = opts.number("set_min_support", 0.85, 0.35, 1)
    threshold = opts.number("plate_threshold", .45, .02, .98)
    polarity = opts.choice("set_film_tone", "positive", ("positive", "negative"))
    actual = layers(job, sources, setup, adopted, sampled_paper=paper)
    common = joint_support(actual, "common")
    presence = np.mean(common)
    if presence + 1e-8 < floor:
        raise BenchError("The shared source area has less evidence than the plate-set requirement.")
    common_only = opts.switch("set_common_only", True)
    films = []
    for plate in actual:
        opaque = common if common_only else plate.support
        active = opaque & (plate.coverage >= threshold)
        raw = (~active if polarity == "positive" else active).astype(np.float32)
        films.append(PrintFilm(plate.role, alpha_rgba(raw, opaque), int(np.count_nonzero(opaque)),
                               int(np.count_nonzero(active)), opaque, plate.placement.dump()))
    value = {"sheet": sheet.dump(), "places": [slot.dump() for slot in grid], "trim_segments": marks,
             "scale_mm_per_px": scalar(frame.scale, 10), "source_size_mm": [scalar(width, 7), scalar(height, 7)]}
    return grid, value, films, presence, (x, y), threshold, polarity


def film_set(job, sources, setup, adopted, paper):
    copies, value, films, fraction, (x, y), threshold, polarity = plate_set_layout(job, sources, setup, adopted, paper)
    reading = Reading("filmset", "Matched film set", setup.box)
    reading.metric("Film sheets", len(films))
    reading.metric("Physical duplicates per film", len(copies))
    reading.metric("Sheet capacity", x * y)
    reading.metric("Common original evidence", scalar(fraction * 100, 2), "%")
    reading.metric("Plate polarity", polarity.capitalize())
    reading.metric("Shared trim lines", len(value["trim_segments"]))
    reading.outline(setup.box, "Physical film source", "cyan")
    reading.rows.extend(film.report(setup) for film in films)
    reading.value.update(film_layout=value, placement_by_role={film.role: film.placement for film in films}, preview="filmset",
                         source_roles=[film.role for film in films], threshold=threshold, polarity=polarity)
    reading.notes.append("Every film uses the same paper size, native crop origin and trim layout. Unsupported PDF areas become paper white; source PNGs retain alpha.")
    return reading, {film.role for film in films}


def film_set_preview(job, sources, setup, adopted, paper):
    _, layout, films, _, _, _, _ = plate_set_layout(job, sources, setup, adopted, paper)
    role = setup.options.choice("set_preview_role", films[0].role, tuple(film.role for film in films))
    image = next(film.crop for film in films if film.role == role)
    return sheet_preview(image, layout)


def _add(zipper, files, path, contents, category):
    zipper.writestr(path, contents)
    files.append({"filename": path, "sha256": sha256(contents).hexdigest(), "size": len(contents),
                  "object": category})


def film_set_archive(job, sources, setup, adopted, paper, reading):
    _, layout, films, fraction, _, threshold, polarity = plate_set_layout(job, sources, setup, adopted, paper)
    if set(reading["input_sources"]) != {f.role for f in films}:
        raise BenchError("The stored reading and current film sources do not match.")
    buffer = BytesIO()
    files = []
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for film in films:
            title = f"{job.title} / {film.role}"
            _add(archive, files, f"{film.role}/layout.pdf", sheet_pdf(film.crop, layout, title), "physical_film")
            _add(archive, files, f"{film.role}/registered-native.png", png_bytes(film.crop), "native_film")
        _add(archive, files, "film-setup.json", json_bytes(layout), "physical_layout")
        _add(archive, files, "film-readings.csv", data_csv([film.report(setup) for film in films]), "measurements")
        manifest = {"schema": "plateweave.film-set.v1", "sources": reading["input_sources"],
                    "role_placements": {film.role: film.placement for film in films}, "source_box": setup.box.dump(),
                    "physical_scale_mm_per_pixel": layout["scale_mm_per_px"], "shared_source_support": scalar(fraction, 8),
                    "plate_threshold": threshold, "polarity": polarity, "files": files}
        archive.writestr("manifest.json", json_bytes(manifest))
    return buffer.getvalue()


def plate_balance(job, sources, setup, adopted, paper):
    opts = setup.options
    actual = layers(job, sources, setup, adopted, sampled_paper=paper)
    if len(actual) < 2:
        raise BenchError("Balance needs at least two ink plates with active source images.")
    columns = opts.integer("ink_balance_columns", 5, 2, 16)
    rows = opts.integer("ink_balance_rows", 4, 2, 16)
    threshold = opts.number("plate_threshold", .41, .02, .98)
    base = opts.number("ink_balance_minimum_support", .65, .15, 1)
    warning = opts.number("ink_balance_difference", .25, .01, .95)
    noise_floor = opts.number("ink_balance_minimum_ink", .03, 0, .60)
    result = Reading("balance", "Plate balance stations", setup.box)
    joint = joint_support(actual, "common")
    rat = []
    contrast = 0
    for i, j, area in grid_boxes(setup.box, columns, rows):
        native = area.translated(-setup.box.x, -setup.box.y)
        mask = joint[native.slices]
        count = int(np.count_nonzero(mask))
        stats = {"Row": i + 1, "Column": j + 1, "Common support %": scalar(count / area.area * 100, 2)}
        if count < 10 or count / area.area < base:
            stats["State"] = "unresolved footprint"
            result.rows.append(stats)
            continue
        shares = {}
        for plate in actual:
            wall = plate.coverage[native.slices]
            shares[plate.role] = float(np.count_nonzero((wall >= threshold) & mask) / count)
            stats["Plate " + plate.role + " %"] = scalar(shares[plate.role] * 100, 1)
        best, least = max(shares, key=shares.get), min(shares, key=shares.get)
        maximum, minimum = shares[best], shares[least]
        shift = maximum - minimum
        rat.append(shift)
        stats.update({"Leading ink": best, "Lowest ink": least, "Difference pp": scalar(shift * 100, 2)})
        if maximum < noise_floor:
            stats["State"] = "blank area"
        elif shift >= warning:
            stats["State"] = "large imbalance"
            result.outline(area, best, "magenta")
            contrast += 1
        else:
            stats["State"] = "supported balance"
        result.rows.append(stats)
    result.metric("Compared stations", len(rat))
    result.metric("Insufficient support", rows * columns - len(rat))
    result.metric("Stations with large imbalance", contrast)
    med = describe(rat)["median"]
    result.metric("Median difference", scalar(med * 100, 1) if med is not None else None, "pp")
    result.value.update(source_roles=[plate.role for plate in actual], support_floor=base, warning_ratio=warning)
    result.notes.append("Balance compares ink shares on the exact common source footprint in each station.")
    return result, {plate.role for plate in actual}


def color_plate_occupancy(job, sources, setup, adopted, paper):
    opts = setup.options
    plate_data = layers(job, sources, setup, adopted, sampled_paper=paper)
    threshold = opts.number("plate_threshold", .45, .02, .98)
    support_mode = opts.choice("support_mode", "common", ("common", "reference", "any"))
    sample = joint_support(plate_data, support_mode)
    n = require_support(sample, 12, "The occupancy map needs enough supported film.")
    membership = np.zeros(sample.shape, dtype=np.uint8)
    support_code = np.zeros(sample.shape, dtype=np.uint8)
    for index, layer in enumerate(plate_data):
        membership |= layer.hard(threshold).astype(np.uint8) << index
        support_code |= layer.support.astype(np.uint8) << index
    full = (1 << len(plate_data)) - 1
    known = sample & (support_code == full)
    positions = membership[known]
    coverage = np.bincount(positions, minlength=full + 1)
    result = Reading("footprint", "Color plate footprints", setup.box)
    result.metric("Positions with all film sources", int(np.count_nonzero(known)), "px²")
    result.metric("Unresolved because of source support", int(np.count_nonzero(sample & ~known)), "px²")
    result.metric("Active combinations above threshold", int(np.count_nonzero(coverage[1:])))
    for i, size in enumerate(coverage):
        if not size:
            continue
        members = [layer.title for j, layer in enumerate(plate_data) if i & (1 << j)]
        station = membership == i
        coords = np.argwhere(station & known)
        yy, xx = coords.mean(axis=0)
        label = " + ".join(members) if members else "No ink"
        result.rows.append({"Footprint set": label, "Count": int(size),
                            "Share of common %": scalar(size * 100 / len(positions), 2),
                            "Area mm²": setup.area_mm2(size),
                            "Centroid in reference": Point(setup.box.x + xx, setup.box.y + yy).dump()})
        if members:
            result.dot(Point(setup.box.x + xx, setup.box.y + yy), str(len(members)), "cyan", 3)
    result.notes.append("Each recorded combination excludes any position where a source plate could not be measured.")
    result.value.update(source_roles=[plate.role for plate in plate_data], gate=threshold, mask_policy=support_mode)
    return result, {plate.role for plate in plate_data}


def stock_clearance(sources, setup):
    frame = PhysicalFrame.from_scale(setup.scale)
    reference = sources["reference"]
    opts = setup.options
    work = setup.box
    plate_limit = opts.bounded_numbers("stock_edges", [-20, -65, 140, 25], 4, -500, 800)
    left, top, right, bottom = plate_limit
    if right <= left or bottom <= top:
        raise BenchError("Physical stock edges need positive width and height.")
    edge_warn = opts.number("stock_margin_mm", 2, .01, min(right - left, bottom - top) / 2)
    corners = [frame.original(a, b) for a, b in ((left, top), (right, top), (right, bottom), (left, bottom))]
    pressure = Reading("stock", "Stock clearance stations", work)
    pressure.segment(corners, "Physical stock", "cyan", closed=True)
    within_support = 0
    values = []
    for i, j, box in grid_boxes(work, 6, 5):
        c = Point(box.x + box.width / 2, box.y + box.height / 2)
        u, v = frame.sheet(c)
        distance = min(u - left, right - u, v - top, bottom - v)
        guard = reference.valid[box.slices]
        known = int(np.count_nonzero(guard))
        common = known / box.area
        if common < .60:
            measure = None
            state = "native support too low"
        else:
            within_support += 1
            values.append(distance)
            measure = scalar(distance)
            state = "outside stock" if distance < 0 else "near stock edge" if distance < edge_warn else "clear"
            if distance < edge_warn:
                pressure.outline(box, "", "magenta")
        pressure.rows.append({"Row": i + 1, "Column": j + 1, "Evidence %": scalar(common * 100, 2),
                              "Sheet X mm": scalar(u), "Sheet Y mm": scalar(v), "Clearance mm": measure, "State": state})
    pressure.metric("Stations with original support", within_support)
    pressure.metric("Stations outside paper", sum(v < 0 for v in values))
    pressure.metric("Usually clear stations", sum(v >= edge_warn for v in values))
    pressure.metric("Minimum signed stock clearance", scalar(min(values, default=None)), "mm")
    pressure.value.update(physical_stock=plate_limit, margin_gate=edge_warn)
    pressure.notes.append("The grid reads stock limits at original station centers. Whole-crop printable placement is checked separately.")
    return pressure, {"reference"}
