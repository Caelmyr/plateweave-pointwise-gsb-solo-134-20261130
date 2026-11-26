"""Signed source edge profiles, dot spacing and screen texture diagnostics."""

from dataclasses import dataclass
from math import ceil, hypot

import numpy as np
from scipy import ndimage

from .model import BenchError, Box, Point, Reading, describe, require_support, scalar
from .pixels import gaussian_supported, line_grid, local_maxima, masked_mean, sample


def _median_regions(data, valid, start, stop, count_min):
    evidence = valid[start:stop]
    used = np.count_nonzero(evidence)
    if used < count_min:
        return None
    return float(np.median(data[start:stop][evidence]))


def _crossing(step_x, data, valid, threshold, peak, rising):
    for i in sorted(range(len(data) - 1), key=lambda index: abs(index + 0.5 - peak)):
        if not (valid[i] and valid[i + 1]):
            continue
        a, b = data[i], data[i + 1]
        if rising:
            compare = a <= threshold < b
        else:
            compare = b <= threshold < a
        if compare:
            offset = (threshold - a) / (b - a)
            return float((1 - offset) * step_x[i] + offset * step_x[i + 1])
    return None


@dataclass(frozen=True)
class Transition:
    at: float | None
    width: float | None
    contrast: float | None
    slope: float | None
    reason: str


def transition_profile(offsets, intensity, live, noise, rising):
    if len(offsets) < 9:
        return Transition(None, None, None, None, "too short")
    count = max(3, len(offsets) // 5)
    left = _median_regions(intensity, live, 0, count, 3)
    right = _median_regions(intensity, live, len(offsets) - count, len(offsets), 3)
    if left is None or right is None:
        return Transition(None, None, None, None, "blank side not evidenced")
    amplitude = (right - left) if rising else (left - right)
    if amplitude < noise:
        return Transition(None, None, amplitude, None, "low signed contrast")
    corrected, supported = gaussian_supported(intensity, live, 0.8, 0.65)
    # Derived evidence at a missing station must stay unknown even if neighbors exist.
    supported &= live
    slope = np.diff(corrected) / np.diff(offsets)
    eligible = supported[:-1] & supported[1:]
    direction = 1 if rising else -1
    slope = np.where(eligible, slope * direction, -np.inf)
    if not np.any(np.isfinite(slope)):
        return Transition(None, None, amplitude, None, "interrupted profile")
    peak = int(np.argmax(slope))
    inner = left + (right - left) * np.array([0.10, 0.50, 0.90])
    low, center, high = [_crossing(offsets, corrected, supported, level, peak, rising) for level in inner]
    if low is None or center is None or high is None or not low <= center <= high:
        return Transition(center, None, amplitude, float(slope[peak]), "incomplete transition")
    first, last = np.searchsorted(offsets, [low, high])
    if not np.all(live[max(0, first - 1):min(len(live), last + 1)]):
        return Transition(center, None, amplitude, float(slope[peak]), "source gap along edge")
    return Transition(center, high - low, amplitude, float(slope[peak]), "measured")


def edge_spread(sources, setup):
    src = sources["reference"]
    opts = setup.options
    width = opts.integer("edge_half_width", 11, 4, 50)
    kernel = opts.integer("edge_stations", 19, 3, 100)
    noise = opts.number("edge_contrast", 0.20, 0.01, 0.8)
    gate = opts.number("edge_warning", 3.0, 0.2, 40)
    rising = opts.choice("edge_direction", "rising", ("rising", "falling")) == "rising"
    steps, x, y = line_grid(*setup.line, width, steps=kernel)
    values, support = sample(src, x, y)
    box = setup.box
    support &= (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
    offsets = np.arange(-width, width + 1, dtype=float)
    profiles = []
    result = Reading("edge", "Ink edge spread", box)
    widths = np.full(len(steps), np.nan)
    for i, t in enumerate(steps):
        resp = transition_profile(offsets, values[:, i], support[:, i], noise, rising)
        values_i = np.where(support[:, i], values[:, i], np.nan)
        if resp.width is not None:
            widths[i] = resp.width
        if resp.at is not None:
            px = float(np.interp(resp.at, offsets, x[:, i]))
            py = float(np.interp(resp.at, offsets, y[:, i]))
            result.dot(Point(px, py), str(i + 1), "magenta" if resp.width is not None and resp.width > gate else "cyan", 3)
        else:
            px, py = None, None
        if i in (0, len(steps) // 2, len(steps) - 1):
            profiles.append((f"Source normal at station {i + 1}", values_i))
        result.rows.append({"Station": i + 1, "Along guide px": scalar(t), "Original edge X": scalar(px),
                            "Original edge Y": scalar(py), "Spread px": scalar(resp.width),
                            "Spread mm": setup.mm(resp.width), "Signed contrast": scalar(resp.contrast),
                            "Max slope": scalar(resp.slope), "State": resp.reason})
    measured = widths[np.isfinite(widths)]
    result.metric("Supported transition stations", len(measured))
    result.metric("Median 10–90% spread", describe(measured)["median"], "px")
    result.metric("Above spread limit", int(np.count_nonzero(measured > gate)))
    result.metric("Warning limit", scalar(gate), "px")
    result.segment(setup.line, "Position guide", "blue")
    result.curve("Measured spread", steps, widths, "px")
    for name, values in profiles:
        result.curve(name, offsets, values, "luma")
    result.value.update(edge_direction="rising" if rising else "falling", selected_gate=gate)
    result.notes.append("The guide runs along the ink edge. Each station reads one signed transverse transition from real source pixels.")
    return result, {"reference"}


def _screen_fft(values, live, spatial_range):
    h, w = values.shape
    ys = np.hanning(h)
    xs = np.hanning(w)
    weighted = np.outer(ys, xs) * live
    denominator = weighted.sum()
    if denominator < max(15, h * w * 0.08):
        return None
    center = np.sum(weighted * values) / denominator
    signal = (values - center) * weighted
    spec = np.abs(np.fft.rfft2(signal)) ** 2
    ff = np.fft.rfftfreq(w)
    gg = np.fft.fftfreq(h)
    fx, fy = np.meshgrid(ff, gg)
    radius = np.sqrt(fx ** 2 + fy ** 2)
    minimum, maximum = spatial_range
    search = (radius >= 1 / maximum) & (radius <= 1 / minimum)
    if not np.any(search):
        return None
    masked = np.where(search, spec, -1)
    i, j = np.unravel_index(int(np.argmax(masked)), spec.shape)
    amplitude = float(spec[i, j])
    if amplitude <= 1e-8:
        return None
    background = float(np.median(spec[search]))
    a = np.degrees(np.arctan2(gg[i], ff[j])) % 180
    return dict(angle=float(a), period=float(1 / radius[i, j]), peak=amplitude,
                ratio=float(amplitude / max(background, 1e-8)), spectrum=spec, search=search,
                frequencies=radius)


def _screen_source(sources, setup):
    role = setup.options.choice("source_role", "reference", tuple(sources))
    src = sources[role]
    box = setup.box if role == "reference" else Box.parse(setup.options.values.get("moving_box"), src.width, src.height)
    if min(box.width, box.height) < 16 or box.area > 510_000:
        raise BenchError("Choose a screen sample between 16×16 and 510,000 original pixels.")
    valid = src.valid[box.slices]
    frac = np.mean(valid)
    if frac < 0.65:
        raise BenchError("The screen sample needs at least 65% visible original evidence.")
    return src, box, role, valid, float(frac)


def screen_pitch(sources, setup):
    src, box, role, valid, frac = _screen_source(sources, setup)
    opts = setup.options
    a = opts.number("screen_period_min", 3, 2, 45)
    b = opts.number("screen_period_max", 25, a + 0.5, 160)
    values = src.gray[box.slices]
    data = _screen_fft(values, valid, (a, b))
    if data is None:
        raise BenchError("No recurring structure is measurable in the allowed screen period range.")
    result = Reading("screen", "Fabric screen pitch", box)
    result.metric("Dominant repeat period", scalar(data["period"]), "px")
    result.metric("Dominant repeat period", setup.mm(data["period"]), "mm")
    result.metric("Peak frequency direction", scalar(data["angle"], 2), "°")
    result.metric("Spectral peak over floor", scalar(data["ratio"], 2))
    result.metric("Opaque original fraction", scalar(frac * 100, 2), "%")
    rad = data["frequencies"]
    spec = data["spectrum"]
    scan = np.linspace(1 / b, 1 / a, 34)
    centers, values = [], []
    for left, right in zip(scan[:-1], scan[1:]):
        supported = (rad >= left) & (rad < right)
        centers.append(1 / ((left + right) / 2))
        values.append(float(np.max(spec[supported]) / data["peak"]) if np.any(supported) else np.nan)
    result.curve("Strongest spatial repeat", centers[::-1], values[::-1], "relative")
    mid = Point(box.x + (box.width - 1) / 2, box.y + (box.height - 1) / 2)
    radius = min(box.width, box.height) / 3
    rad = np.radians(data["angle"])
    dx, dy = float(np.cos(rad) * radius), float(np.sin(rad) * radius)
    result.segment([mid.shove(-dx, -dy), mid.shove(dx, dy)], "Repeat direction", "cyan")
    result.outline(box, "Native screen patch", "blue")
    result.value.update(source_role=role, period_px=scalar(data["period"]), angle=scalar(data["angle"]),
                        frequency_strength=scalar(data["ratio"]))
    result.notes.append("Periodicity is measured from a local window. A strong edge or repeated lettering can also produce a peak.")
    return result, {role}


def dot_spacing(sources, setup):
    src, box, role, valid, _ = _screen_source(sources, setup)
    opts = setup.options
    sigma = opts.number("dot_blur", 1.35, 0.5, 5)
    radius = opts.integer("dot_exclusion", 4, 2, 20)
    minimum = opts.number("dot_luma_contrast", 0.17, 0.04, 0.8)
    window = src.gray[box.slices]
    smooth, live = gaussian_supported(window, valid, sigma, 0.65)
    background, base = gaussian_supported(window, valid, sigma * 3, 0.55)
    contrast = background - smooth
    evidence = base & live & valid
    peaks = local_maxima(contrast, evidence, minimum, radius)
    if len(peaks) < 3:
        raise BenchError("The image contains fewer than three evidenced dark-dot centers.")
    if len(peaks) > 300:
        peaks = peaks[:300]
    xy = np.array([[x, y] for x, y, _ in peaks])
    delta = xy[:, None, :] - xy[None, :, :]
    distance = np.sqrt(np.sum(delta ** 2, axis=2))
    np.fill_diagonal(distance, np.inf)
    near = np.argmin(distance, axis=1)
    measures = distance[np.arange(len(near)), near]
    result = Reading("dots", "Observed dot spacing", box)
    result.metric("Measured dark dot centers", len(peaks))
    m = describe(measures)
    result.metric("Median nearest dot", m["median"], "px")
    result.metric("Median nearest dot", setup.mm(m["median"]), "mm")
    result.metric("Largest observed nearest gap", scalar(np.max(measures)), "px")
    for i, (x, y, score) in enumerate(peaks[:180]):
        native = Point(box.x + x, box.y + y)
        dest = Point(box.x + xy[near[i], 0], box.y + xy[near[i], 1])
        if i < near[i] and (distance[i, near[i]] < m["p90"] * 1.4):
            result.segment([native, dest], "", "blue")
        result.dot(native, "", "cyan", 2)
        result.rows.append({"Original X": x + box.x, "Original Y": y + box.y, "Strength": scalar(score),
                            "Nearest dot x": dest.x, "Nearest dot y": dest.y,
                            "Gap px": scalar(measures[i]), "Gap mm": setup.mm(measures[i])})
    result.notes.append("Centers are supported source contrast peaks. Spacing is measured between observed centers, never inferred dots.")
    result.value.update(role=role, dark_profile_threshold=minimum)
    return result, {role}


def relief_texture(sources, setup):
    src, box, role, valid, _ = _screen_source(sources, setup)
    opts = setup.options
    coarse = opts.number("texture_blur", 2.3, 0.6, 12)
    point = opts.number("texture_edge_gate", 0.045, 0.005, 0.35)
    base = src.gray[box.slices]
    smoothed, usable = gaussian_supported(base, valid, coarse, 0.65)
    detail = base - smoothed
    use = valid & usable
    require_support(use, 20, "The patch cannot support a texture comparison.")
    left = np.abs(detail[use])
    result = Reading("texture", "Paper and ink texture", box)
    stats = describe(left)
    result.metric("Median high-frequency contrast", stats["median"])
    result.metric("High-frequency contrast p90", stats["p90"])
    result.metric("Supported pixels", stats["count"], "px²")
    result.metric("Above texture threshold", scalar(np.mean(left >= point) * 100, 2), "%")
    hist, edge = np.histogram(np.clip(left, 0, 0.2), bins=30, range=(0, 0.2))
    result.curve("Texture contrast distribution", (edge[1:] + edge[:-1]) / 2, hist, "px")
    from .paper import grid_boxes

    for y, x, b in grid_boxes(box, 6, 5):
        subset = b.translated(-box.x, -box.y)
        mask = use[subset.slices]
        local = np.abs(detail[subset.slices])[mask]
        p = float(np.percentile(local, 90)) if len(local) >= 5 else None
        if p is not None and p > point:
            result.outline(b, "", "magenta")
        result.rows.append({"Row": y + 1, "Column": x + 1, "Visible %": scalar(np.mean(mask) * 100, 1),
                            "Contrast p90": scalar(p), "Original box": str(b.dump())})
    result.notes.append("A blank-paper texture crop and an ink texture crop can be retained as separate actual readings.")
    result.value.update(role=role, blur_radius=coarse)
    return result, {role}
