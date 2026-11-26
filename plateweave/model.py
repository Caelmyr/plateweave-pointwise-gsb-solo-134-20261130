"""Typed objects shared by the press bench, image analyses and stored readings."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import atan2, ceil, degrees, floor, hypot, isfinite
from typing import Any

import numpy as np


class BenchError(ValueError):
    """An invalid operation or a measurement without enough evidence."""


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def finite(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BenchError(f"{name} must be a number.") from exc
    if not isfinite(number) or isinstance(value, bool):
        raise BenchError(f"{name} must be a finite number.")
    return number


def scalar(value, digits=4):
    if value is None:
        return None
    value = float(value)
    if not isfinite(value):
        return None
    return round(value, digits)


def text(value, name, limit=96):
    if not isinstance(value, str):
        raise BenchError(f"{name} must be text.")
    clean = " ".join(value.strip().split())
    if not clean or len(clean) > limit:
        raise BenchError(f"{name} must contain 1 to {limit} characters.")
    return clean


@dataclass(frozen=True)
class Options:
    values: dict[str, Any]

    @classmethod
    def parse(cls, values):
        if not isinstance(values, dict):
            raise BenchError("Settings must be an object.")
        return cls(values)

    def number(self, key, default, lo, hi):
        val = finite(self.values.get(key, default), key.replace("_", " ").capitalize())
        if not lo <= val <= hi:
            raise BenchError(f"{key.replace('_', ' ').capitalize()} must be between {lo} and {hi}.")
        return val

    def integer(self, key, default, lo, hi):
        val = self.number(key, default, lo, hi)
        if val != int(val):
            raise BenchError(f"{key.replace('_', ' ').capitalize()} must be a whole number.")
        return int(val)

    def choice(self, key, default, values):
        val = self.values.get(key, default)
        if val not in values:
            raise BenchError(f"Unknown {key.replace('_', ' ')} setting.")
        return val

    def switch(self, key, default=False):
        val = self.values.get(key, default)
        if not isinstance(val, bool):
            raise BenchError(f"{key.replace('_', ' ').capitalize()} must be on or off.")
        return val

    def point(self, key, default=None):
        return Point.parse(self.values.get(key, default), key.replace("_", " "))

    def points(self, key, minimum, maximum):
        pts = self.values.get(key, [])
        if not isinstance(pts, list) or not minimum <= len(pts) <= maximum:
            raise BenchError(f"Choose between {minimum} and {maximum} {key.replace('_', ' ')}.")
        return [Point.parse(p, key) for p in pts]

    def bounded_numbers(self, key, default, count, lo, hi):
        values = self.values.get(key, default)
        if not isinstance(values, (list, tuple)) or len(values) != count:
            raise BenchError(f"{key.replace('_',' ').capitalize()} needs {count} values.")
        result = [finite(value, key) for value in values]
        if any(value < lo or value > hi for value in result):
            raise BenchError(f"{key.replace('_',' ').capitalize()} values must be between {lo} and {hi}.")
        return result


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    @classmethod
    def parse(cls, value, name="point"):
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            value = [value.get("x"), value.get("y")]
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise BenchError(f"Choose an x and y position for {name}.")
        return cls(finite(value[0], name), finite(value[1], name))

    def shove(self, dx=0.0, dy=0.0):
        return Point(self.x + dx, self.y + dy)

    def distance(self, other):
        return hypot(other.x - self.x, other.y - self.y)

    def direction_to(self, other):
        return degrees(atan2(other.y - self.y, other.x - self.x))

    def visible(self, width, height):
        return 0 <= self.x <= width - 1 and 0 <= self.y <= height - 1

    def dump(self):
        return [scalar(self.x, 5), scalar(self.y, 5)]


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int

    @classmethod
    def parse(cls, value, width, height, minimum=2):
        if value is None:
            return cls(0, 0, width, height)
        if isinstance(value, cls):
            value = value.dump()
        if not isinstance(value, dict):
            raise BenchError("Choose a rectangle on the source image.")
        x0 = floor(finite(value.get("x"), "rectangle x"))
        y0 = floor(finite(value.get("y"), "rectangle y"))
        w = finite(value.get("width"), "rectangle width")
        h = finite(value.get("height"), "rectangle height")
        x1 = min(width, ceil(x0 + w))
        y1 = min(height, ceil(y0 + h))
        x0 = max(0, x0)
        y0 = max(0, y0)
        if x1 - x0 < minimum or y1 - y0 < minimum:
            raise BenchError(f"The rectangle needs at least {minimum} × {minimum} original pixels.")
        return cls(x0, y0, x1 - x0, y1 - y0)

    @property
    def right(self):
        return self.x + self.width

    @property
    def bottom(self):
        return self.y + self.height

    @property
    def area(self):
        return self.width * self.height

    @property
    def slices(self):
        return slice(self.y, self.bottom), slice(self.x, self.right)

    @property
    def corners(self):
        return [
            Point(self.x, self.y),
            Point(self.right - 1, self.y),
            Point(self.right - 1, self.bottom - 1),
            Point(self.x, self.bottom - 1),
        ]

    def contains(self, pt):
        return self.x <= pt.x < self.right and self.y <= pt.y < self.bottom

    def translated(self, dx, dy):
        return Box(self.x + dx, self.y + dy, self.width, self.height)

    def intersect(self, other):
        x0 = max(self.x, other.x)
        y0 = max(self.y, other.y)
        x1 = min(self.right, other.right)
        y1 = min(self.bottom, other.bottom)
        if x1 <= x0 or y1 <= y0:
            return None
        return Box(x0, y0, x1 - x0, y1 - y0)

    def dump(self):
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


@dataclass(frozen=True)
class Pair:
    base: Point
    moving: Point
    label: str

    @classmethod
    def parse_many(cls, payload, maximum=24):
        if not isinstance(payload, list) or len(payload) > maximum:
            raise BenchError(f"Use at most {maximum} printed mark pairs.")
        output = []
        labels = set()
        for item in payload:
            if not isinstance(item, dict):
                raise BenchError("Each reference correspondence needs two marked positions.")
            label = text(item.get("label", f"M{len(output) + 1}"), "Mark label", 28)
            if label in labels:
                raise BenchError("Each reference correspondence needs a different label.")
            labels.add(label)
            output.append(cls(Point.parse(item.get("base"), "reference mark"),
                              Point.parse(item.get("moving"), "moving mark"), label))
        return output

    def dump(self):
        return {"base": self.base.dump(), "moving": self.moving.dump(), "label": self.label}


@dataclass(frozen=True)
class Affine:
    """Maps a moving plate into original reference pixel coordinates."""

    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 1.0
    x: float = 0.0
    y: float = 0.0

    @classmethod
    def translation(cls, x=0.0, y=0.0):
        return cls(x=x, y=y)

    @classmethod
    def parse(cls, values):
        if values is None:
            return cls()
        if isinstance(values, cls):
            return values
        if not isinstance(values, list) or len(values) != 6:
            raise BenchError("The stored geometric placement is invalid.")
        out = cls(*(finite(v, "placement") for v in values))
        if abs(out.determinant) < 1e-8:
            raise BenchError("The geometric placement cannot be inverted.")
        if max(abs(out.a), abs(out.b), abs(out.c), abs(out.d)) > 20:
            raise BenchError("The geometric placement is too large to sample safely.")
        return out

    @property
    def determinant(self):
        return self.a * self.d - self.b * self.c

    def point(self, pt):
        return Point(self.a * pt.x + self.b * pt.y + self.x, self.c * pt.x + self.d * pt.y + self.y)

    def arrays(self, x, y):
        return self.a * x + self.b * y + self.x, self.c * x + self.d * y + self.y

    def inverse(self):
        denom = self.determinant
        if abs(denom) < 1e-8:
            raise BenchError("The geometric placement cannot be inverted.")
        a, b, c, d = self.d / denom, -self.b / denom, -self.c / denom, self.a / denom
        return Affine(a, b, c, d, -(a * self.x + b * self.y), -(c * self.x + d * self.y))

    def dump(self):
        return [scalar(v, 9) for v in (self.a, self.b, self.c, self.d, self.x, self.y)]


@dataclass(frozen=True)
class Scale:
    origin: Point
    end: Point
    length_mm: float

    @classmethod
    def parse(cls, value, width, height):
        if value is None:
            return None
        opts = Options.parse(value)
        origin = opts.point("origin")
        end = opts.point("end")
        length = opts.number("length_mm", 0, 0.01, 5000)
        if not origin.visible(width, height) or not end.visible(width, height):
            raise BenchError("Scale endpoints must lie on the reference original.")
        if origin.distance(end) < 2:
            raise BenchError("The scale endpoints need two or more original pixels of separation.")
        return cls(origin, end, length)

    @property
    def mm_per_pixel(self):
        return self.length_mm / self.origin.distance(self.end)

    def mm(self, pixels):
        return None if pixels is None else scalar(pixels * self.mm_per_pixel)

    def area(self, pixels):
        return None if pixels is None else scalar(pixels * self.mm_per_pixel ** 2)

    def dump(self):
        return {"origin": self.origin.dump(), "end": self.end.dump(), "length_mm": self.length_mm,
                "mm_per_pixel": scalar(self.mm_per_pixel, 8)}


@dataclass(frozen=True)
class Asset:
    key: str
    filename: str
    image_format: str
    width: int
    height: int
    content_sha256: str
    byte_size: int
    imported_at: str
    synthetic: bool

    @classmethod
    def stored(cls, data):
        return cls(**data)

    def dump(self):
        return vars(self).copy()


@dataclass(frozen=True)
class Ink:
    role: str
    title: str
    color: tuple[int, int, int]
    strength: float

    @classmethod
    def parse(cls, role, payload):
        opts = Options.parse(payload)
        values = opts.bounded_numbers("color", [14, 28, 44], 3, 0, 255)
        if any(int(c) != c for c in values):
            raise BenchError("Ink RGB channels must use whole values.")
        return cls(role, text(payload.get("title", role.capitalize()), "Ink label", 48),
                   tuple(int(c) for c in values), opts.number("strength", 0.88, 0, 1))

    def dump(self):
        return {"title": self.title, "role": self.role, "color": list(self.color), "strength": self.strength}


@dataclass(frozen=True)
class Job:
    key: str
    title: str
    assets: dict[str, str]
    inks: tuple[Ink, ...]
    created_at: str
    updated_at: str
    revision: int
    settings: dict
    adopted: dict[str, str]

    def dump(self):
        return {"key": self.key, "title": self.title, "assets": self.assets,
                "inks": [ink.dump() for ink in self.inks], "created_at": self.created_at,
                "updated_at": self.updated_at, "revision": self.revision,
                "settings": self.settings, "adopted": self.adopted}


@dataclass(frozen=True)
class Setup:
    box: Box
    line: tuple[Point, Point]
    scale: Scale | None
    pairs: list[Pair]
    placement: Affine
    options: Options

    @classmethod
    def parse(cls, width, height, payload, saved_scale=None):
        opts = Options.parse(payload)
        box = Box.parse(payload.get("box"), width, height)
        left = opts.point("line_start", [box.x + 1, box.y + (box.height - 1) / 2])
        right = opts.point("line_end", [box.right - 1, box.y + (box.height - 1) / 2])
        if not left.visible(width, height) or not right.visible(width, height):
            raise BenchError("Both line points must lie on the reference original.")
        scale = Scale.parse(payload.get("scale", saved_scale), width, height)
        pairs = Pair.parse_many(payload.get("pairs", []))
        matrix = Affine.parse(payload.get("placement"))
        return cls(box, (left, right), scale, pairs, matrix, opts)

    def mm(self, pixels):
        return self.scale.mm(pixels) if self.scale else None

    def area_mm2(self, pixels):
        return self.scale.area(pixels) if self.scale else None

    def dump(self):
        return {"box": self.box.dump(), "line_start": self.line[0].dump(), "line_end": self.line[1].dump(),
                "scale": self.scale.dump() if self.scale else None,
                "pairs": [pair.dump() for pair in self.pairs], "placement": self.placement.dump(),
                "options": self.options.values}


def clean_result(value):
    if isinstance(value, np.generic):
        return clean_result(value.item())
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: clean_result(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_result(item) for item in value]
    return value


@dataclass
class Reading:
    tool: str
    title: str
    box: Box
    metrics: list[dict] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    marks: list[dict] = field(default_factory=list)
    profiles: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    value: dict = field(default_factory=dict)

    def metric(self, name, value, units=None):
        row = {"name": name, "value": value}
        if units:
            row["units"] = units
        self.metrics.append(row)

    def dot(self, pt, label="", color="blue", radius=4):
        self.marks.append({"kind": "dot", "xy": pt.dump(), "text": label, "color": color, "radius": radius})

    def segment(self, pts, label="", color="blue", closed=False):
        self.marks.append({"kind": "path", "xy": [pt.dump() for pt in pts],
                           "text": label, "color": color, "closed": closed})

    def outline(self, box, label="", color="blue"):
        self.segment(box.corners, label, color, closed=True)

    def curve(self, label, x_axis, values, units=None):
        if len(x_axis) != len(values):
            raise ValueError("Profile axes must have the same lengths")
        count = len(x_axis)
        stride = max(1, ceil(count / 1600))
        pairs = [[scalar(x_axis[i]), scalar(values[i])] for i in range(0, count, stride)]
        if count and (count - 1) % stride:
            pairs.append([scalar(x_axis[-1]), scalar(values[-1])])
        self.profiles.append({"label": label, "points": pairs, "units": units})

    def dump(self):
        return clean_result({"tool": self.tool, "title": self.title, "box": self.box.dump(), "metrics": self.metrics,
                "rows": self.rows, "marks": self.marks, "profiles": self.profiles,
                "notes": self.notes, "value": self.value})


def require_support(mask, minimum, message):
    count = int(np.count_nonzero(mask))
    if count < minimum:
        raise BenchError(message)
    return count


def describe(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None, "sd": None}
    return {"count": len(a), "mean": scalar(a.mean()), "median": scalar(np.median(a)),
            "p10": scalar(np.percentile(a, 10)), "p90": scalar(np.percentile(a, 90)),
            "sd": scalar(a.std())}
