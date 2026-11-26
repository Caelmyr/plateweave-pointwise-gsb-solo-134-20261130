"""Registration mark inspection, explicitly paired fits and source readback."""

from dataclasses import dataclass
from math import atan2, degrees, hypot

import numpy as np
from scipy import ndimage

from .model import Affine, BenchError, Box, Point, Reading, describe, require_support, scalar
from .pixels import coordinate_grid, local_maxima, sample, sample_channel


def registration_role(sources, setup):
    valid = tuple(role for role in ("cyan", "magenta", "yellow", "proof") if role in sources)
    if not valid:
        raise BenchError("Attach at least one moving plate or actual proof source.")
    return setup.options.choice("moving_role", valid[0], valid)


@dataclass(frozen=True)
class Mark:
    center: Point
    score: float
    arms: tuple[float, float, float, float]
    support: float

    def dump(self):
        return {"center": self.center.dump(), "score": scalar(self.score),
                "arm_contrasts": [scalar(v) for v in self.arms], "support": scalar(self.support)}


def cross_kernel(radius, line):
    size = 2 * radius + 1
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    mask = (abs(x) <= line) | (abs(y) <= line)
    center = (abs(x) <= line + 1) & (abs(y) <= line + 1)
    arms = (
        (x < 0) & mask & ~center,
        (x > 0) & mask & ~center,
        (y < 0) & mask & ~center,
        (y > 0) & mask & ~center,
    )
    arms = (
        arms[0] & (abs(y) <= line),
        arms[1] & (abs(y) <= line),
        arms[2] & (abs(x) <= line),
        arms[3] & (abs(x) <= line),
    )
    corners = (~mask) & (abs(x) >= line + 2) & (abs(y) >= line + 2)
    return tuple(arm.reshape(size, size) for arm in arms), corners


def masked_local_value(values, opaque, region):
    weights = region.astype(np.float32)
    count = float(np.count_nonzero(region))
    support = ndimage.correlate(opaque.astype(np.float32), weights, mode="constant", cval=0)
    sums = ndimage.correlate(np.where(opaque, values, 0), weights, mode="constant", cval=0)
    mean = np.empty_like(sums)
    mean.fill(np.nan)
    np.divide(sums, support, out=mean, where=support >= count * 0.76)
    return mean, support / count


def mark_field(gray, valid, radius, line, dark):
    arms, corners = cross_kernel(radius, line)
    reference, outside_support = masked_local_value(gray, valid, corners)
    fields, coverage = [], [outside_support]
    for arm in arms:
        inside, supported = masked_local_value(gray, valid, arm)
        fields.append(reference - inside if dark else inside - reference)
        coverage.append(supported)
    stack = np.stack(fields)
    good = np.all(np.isfinite(stack), axis=0)
    value = np.min(np.where(np.isfinite(stack), stack, -1), axis=0)
    return value, good, stack, np.min(coverage, axis=0)


def _subpixel(score, valid, x, y):
    region = score[y - 1:y + 2, x - 1:x + 2]
    supports = valid[y - 1:y + 2, x - 1:x + 2]
    if region.shape != (3, 3) or not np.all(supports):
        return x, y
    xx, yy = np.meshgrid(np.arange(-1, 2), np.arange(-1, 2))
    weights = np.maximum(0, region - np.min(region))
    s = np.sum(weights)
    if s < 1e-6:
        return x, y
    return x + np.sum(xx * weights) / s, y + np.sum(yy * weights) / s


def find_marks(source, box, radius, line, dark, limit, minimum):
    if box.area > 600_000:
        raise BenchError("Narrow the mark search region to no more than 600,000 pixels.")
    gray = source.gray[box.slices]
    native = source.valid[box.slices]
    require_support(native, 30, "The mark search region needs opaque image evidence.")
    scores, good, arm_scores, ratios = mark_field(gray, native, radius, line, dark)
    maxima = local_maxima(scores, good, minimum, radius)
    marks = []
    for x, y, score in maxima[:limit]:
        p, q = _subpixel(scores, good, x, y)
        marks.append(Mark(Point(box.x + p, box.y + q), score,
                          tuple(float(v) for v in arm_scores[:, y, x]), float(ratios[y, x])))
    return marks, float(np.mean(good))


def search_marks(sources, setup):
    keys = tuple(sources)
    role = setup.options.choice("source_role", "reference", keys)
    source = sources[role]
    st = setup.options
    box = setup.box if role == "reference" else Box.parse(st.values.get("moving_box"), source.width, source.height)
    radius = st.integer("arm_radius", 7, 4, 14)
    line = st.integer("mark_half_width", 1, 1, max(1, radius - 3))
    threshold = st.number("mark_strength", 0.28, 0.04, 0.95)
    cap = st.integer("max_marks", 24, 1, 60)
    marks, fraction = find_marks(source, box, radius, line,
                                 st.choice("polarity", "dark", ("dark", "light")) == "dark",
                                 cap, threshold)
    reading = Reading("marks", "Registration marks", box)
    reading.metric("Likely crosses", len(marks))
    reading.metric("Windows with all four arms", scalar(fraction * 100, 2), "%")
    reading.metric("Original role", role)
    for i, item in enumerate(marks, start=1):
        label = f"M{i:02d}"
        reading.dot(item.center, label, "cyan", 6)
        reading.rows.append({"Mark": label, "Original X": scalar(item.center.x), "Original Y": scalar(item.center.y),
                             "Weakest arm": scalar(item.score), "Support": scalar(item.support),
                             "Left": scalar(item.arms[0]), "Right": scalar(item.arms[1]),
                             "Up": scalar(item.arms[2]), "Down": scalar(item.arms[3])})
    reading.notes.append("An independent mark search measures four arms against nearby paper. Pair the real marks before fitting.")
    reading.value.update(source_role=role, marks=[item.dump() for item in marks])
    return reading, {role}


def _points_arrays(pairs):
    targets = np.array([[pair.base.x, pair.base.y] for pair in pairs], dtype=float)
    sources = np.array([[pair.moving.x, pair.moving.y] for pair in pairs], dtype=float)
    return sources, targets


def fit_translation(pairs):
    source, target = _points_arrays(pairs)
    x, y = np.median(target - source, axis=0)
    return Affine.translation(x, y)


def fit_similarity(pairs):
    source, target = _points_arrays(pairs)
    ox, oy = source.mean(axis=0)
    tx, ty = target.mean(axis=0)
    u, v = (source - [ox, oy]).T
    q, r = (target - [tx, ty]).T
    denom = np.dot(u, u) + np.dot(v, v)
    if denom < 16:
        raise BenchError("Use separated source marks to estimate turn and scale.")
    a = (np.dot(q, u) + np.dot(r, v)) / denom
    c = (np.dot(r, u) - np.dot(q, v)) / denom
    if not 0.35 <= hypot(a, c) <= 3:
        raise BenchError("The paired marks do not form a usable similarity placement.")
    return Affine(a, -c, c, a, tx - a * ox + c * oy, ty - c * ox - a * oy)


def fit_affine(pairs):
    source, target = _points_arrays(pairs)
    centered = source - source.mean(axis=0)
    design = np.c_[centered, np.ones(len(source))]
    matrix, _, rank, singular = np.linalg.lstsq(design, target, rcond=None)
    if rank < 3 or singular[0] / singular[-1] > 3500:
        raise BenchError("Use three or more distributed, non-collinear marks for an affine fit.")
    a, c = matrix[0]
    b, d = matrix[1]
    ox, oy = source.mean(axis=0)
    tx, ty = matrix[2] - matrix[0] * ox - matrix[1] * oy
    placement = Affine(a, b, c, d, tx, ty)
    if placement.determinant <= 0.07:
        raise BenchError("The paired marks imply a collapse or a mirror. Check side and labels.")
    return Affine.parse(placement.dump())


def estimate(pairs, kind):
    constraints = {"translation": (1, fit_translation), "similarity": (2, fit_similarity), "affine": (3, fit_affine)}
    minimum, algorithm = constraints[kind]
    if len(pairs) < minimum:
        raise BenchError(f"Choose at least {minimum} explicit reference and moving mark pairs.")
    p = algorithm(pairs)
    largest = max(abs(p.x), abs(p.y))
    if largest > 12_000:
        raise BenchError("The calculated placement lies too far from this original.")
    return p


def fit_register(sources, setup):
    role = registration_role(sources, setup)
    moving, base = sources[role], sources["reference"]
    kind = setup.options.choice("fit_model", "translation", ("translation", "similarity", "affine"))
    gate = setup.options.number("fit_gate", 1.5, 0.1, 40)
    if len({(pair.base.x, pair.base.y) for pair in setup.pairs}) != len(setup.pairs):
        raise BenchError("A real reference mark cannot be assigned to two pairs.")
    if len({(pair.moving.x, pair.moving.y) for pair in setup.pairs}) != len(setup.pairs):
        raise BenchError("A real moving mark cannot be assigned to two pairs.")
    present = []
    for pair in setup.pairs:
        if (pair.base.visible(base.width, base.height) and pair.moving.visible(moving.width, moving.height)
                and base.raw_pixel(pair.base)["valid"] and moving.raw_pixel(pair.moving)["valid"]):
            present.append(pair)
    fit = estimate(present, kind)
    errors = []
    reading = Reading("register", "Paired registration fit", setup.box)
    for pair in setup.pairs:
        if pair not in present:
            reading.rows.append({"Mark": pair.label, "State": "missing original support", "Error px": None})
            continue
        moved = fit.point(pair.moving)
        err = moved.distance(pair.base)
        errors.append(err)
        reading.dot(pair.base, pair.label, "cyan", 5)
        reading.segment([pair.base, moved], "Residual", "magenta" if err > gate else "cyan")
        reading.rows.append({"Mark": pair.label, "Reference X": pair.base.x, "Reference Y": pair.base.y,
                             "Moving X": pair.moving.x, "Moving Y": pair.moving.y,
                             "Placed X": scalar(moved.x), "Placed Y": scalar(moved.y), "Error px": scalar(err),
                             "Error mm": setup.mm(err), "State": "in tolerance" if err <= gate else "outside tolerance"})
    errors = np.array(errors, dtype=float)
    reading.metric("Pairs with source support", len(present))
    reading.metric("Pairs above fit gate", int(np.count_nonzero(errors > gate)))
    reading.metric("RMS error", scalar(np.sqrt(np.mean(errors ** 2))), "px")
    reading.metric("Turn", scalar(degrees(atan2(fit.c, fit.a))), "°")
    reading.metric("Area factor", scalar(fit.determinant))
    reading.metric("Horizontal offset", scalar(fit.x), "px")
    reading.metric("Vertical offset", scalar(fit.y), "px")
    reading.value.update(placement=fit.dump(), role=role, model=kind,
                         supporting_pairs=[item.dump() for item in present],
                         adoptable_as=["placement_" + role])
    reading.notes.append("This fit uses the supplied labels. Assess the residuals before using the placement on a full plate.")
    return reading, {"reference", role}


def _normalized_pair(base, received, valid):
    if np.count_nonzero(valid) < 35:
        return None
    a, b = base[valid].astype(float), received[valid].astype(float)
    a -= a.mean()
    b -= b.mean()
    energy = np.linalg.norm(a) * np.linalg.norm(b)
    if energy < 0.025:
        return None
    return float(np.dot(a, b) / energy)


def patch_drift(sources, setup):
    role = registration_role(sources, setup)
    base, moving = sources["reference"], sources[role]
    opts = setup.options
    box = setup.box
    if box.area > 240_000:
        raise BenchError("Limit the comparison patch region to 240,000 pixels.")
    side = opts.integer("station_side", 24, 12, 72)
    spread = opts.integer("search_radius", 3, 1, 8)
    limit = opts.number("patch_correlation", 0.55, -0.1, 0.999)
    step = max(side + 1, int(np.sqrt(box.area / 33)))
    half = side // 2
    reading = Reading("drift", "Local press drift", box)
    drift, missing = [], 0
    native_gray, native_valid = base.gray, base.valid
    movable_alpha = moving.rgba[..., 3].astype(np.float32) / 255
    movable_luma = moving.gray * movable_alpha
    inverse = setup.placement.inverse()
    for y in range(box.y + half, box.bottom - half, step):
        for x in range(box.x + half, box.right - half, step):
            region = Box(x - half, y - half, side, side)
            a = native_gray[region.slices]
            have = native_valid[region.slices]
            tx, ty = coordinate_grid(region)
            image_x, image_y = inverse.arrays(tx, ty)
            candidates = []
            for dy in range(-spread, spread + 1):
                for dx in range(-spread, spread + 1):
                    sx = image_x - inverse.a * dx - inverse.b * dy
                    sy = image_y - inverse.c * dx - inverse.d * dy
                    alpha = sample_channel(movable_alpha, sx, sy)
                    live = alpha >= .98
                    b = sample_channel(movable_luma, sx, sy)
                    np.divide(b, alpha, out=b, where=live)
                    n = _normalized_pair(a, b, have & live)
                    if n is not None:
                        candidates.append((n, dx, dy))
            candidates.sort(key=lambda item: (-item[0], hypot(item[1], item[2])))
            if not candidates or candidates[0][0] < limit:
                missing += 1
                reading.rows.append({"X": x, "Y": y, "Support": "unresolved"})
                continue
            n, dx, dy = candidates[0]
            alternate = next((value for value, u, v in candidates[1:] if hypot(dx - u, dy - v) >= 2), None)
            length = hypot(dx, dy)
            drift.append(length)
            if dx or dy:
                reading.segment([Point(x, y), Point(x + dx * 4, y + dy * 4)], "", "magenta")
            else:
                reading.dot(Point(x, y), "", "cyan", 2)
            reading.rows.append({"X": x, "Y": y, "Offset X": dx, "Offset Y": dy,
                                 "Distance px": scalar(length), "Distance mm": setup.mm(length),
                                 "Correlation": scalar(n), "Peak margin": scalar(n - alternate) if alternate is not None else None})
    if not drift:
        raise BenchError("No station has enough comparable texture under the current fit.")
    reading.metric("Tracked stations", len(drift))
    reading.metric("Missing or unresolved", missing)
    reading.metric("Median local offset", describe(drift)["median"], "px")
    reading.notes.append("Arrows are enlarged fourfold. Low-texture stations cannot establish independent offsets.")
    return reading, {"reference", role}


def placed_readback(sources, role, placement, point):
    if role not in sources:
        raise BenchError("That source role is not present in this job.")
    original = placement.inverse().point(point)
    image = sources[role]
    values, support = sample(image, np.array([original.x]), np.array([original.y]), rgb=True)
    found = bool(support[0])
    return {"reference_xy": point.dump(), "original_xy": original.dump(), "role": role,
            "supported": found, "rgba_nearest": image.raw_pixel(original)["rgba"],
            "interpolated_rgb": [scalar(channel) for channel in values[0]] if found else None}
