"""Compare two saved inspections while preserving source and coordinate evidence."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .model import BenchError, Box, Reading, describe, scalar


MAX_TABLE = 250
MAX_PROFILE = 1800


def _number(q):
    return float(q) if type(q) in (int, float) and isfinite(q) else None


def _key(row, fields):
    if any(k not in row for k in fields):
        return None
    values = tuple(row[key] for key in fields)
    return values if all(type(value) in (int, str, float) for value in values) else None


def _indexed(rows, fields):
    output, repeated = {}, set()
    for item in rows:
        root = _key(item, fields)
        if root is None:
            continue
        if root in output:
            repeated.add(root)
        else:
            output[root] = item
    return {key: row for key, row in output.items() if key not in repeated}


def _metric_measures(old, new, comparability):
    old_index = {(k["name"], k.get("units")): k["value"] for k in old.get("metrics", [])}
    new_index = {(k["name"], k.get("units")): k["value"] for k in new.get("metrics", [])}
    data = []
    for key in sorted(old_index.keys() | new_index.keys(), key=lambda x: (x[0], x[1] or "")):
        name, units = key
        a, b = old_index.get(key), new_index.get(key)
        previous, current = _number(a), _number(b)
        eligible = comparability and previous is not None and current is not None
        data.append({"Measurement": name, "Units": units, "First value": a, "Second value": b,
                     "Change": scalar(current - previous) if eligible else None,
                     "Same evidence frame": comparability})
    return data


def _fits(old, new, roles, geometry):
    common = set(old["source_set"]) & set(new["source_set"])
    exact = {role for role in common if old["source_set"][role] == new["source_set"][role]}
    equal_sources = exact == set(old["source_set"]) == set(new["source_set"])
    same_geometry = geometry and (old["method"].get("box") == new["method"].get("box"))
    if old["tool"] != new["tool"]:
        return False, common, exact, equal_sources, same_geometry, "different inspection tools"
    if roles and not equal_sources:
        return False, common, exact, equal_sources, same_geometry, "source images changed"
    if not same_geometry:
        return False, common, exact, equal_sources, same_geometry, "original work rectangles changed"
    if old["method"].get("scale") != new["method"].get("scale"):
        return False, common, exact, equal_sources, same_geometry, "calibration scale changed"
    return equal_sources and same_geometry, common, exact, equal_sources, same_geometry, "same source and native frame"


def _line_geometry(old, new):
    a, b = old["method"], new["method"]
    return a.get("line_start") == b.get("line_start") and a.get("line_end") == b.get("line_end")


def _profile_index(profiles):
    return {(pr.get("label"), pr.get("units")): pr["points"] for pr in profiles if isinstance(pr.get("points"), list)}


def _profile_sample(points):
    raw = {}
    bad = set()
    for pair in points:
        if not isinstance(pair, list) or len(pair) != 2 or _number(pair[0]) is None:
            continue
        x, y = pair
        x = round(float(x), 4)
        if x in raw:
            bad.add(x)
        else:
            raw[x] = _number(y)
    for x in bad:
        raw.pop(x)
    return raw


def _profile_checks(stored_a, stored_b, reading, geometry):
    output = []
    if not geometry:
        return output, 0
    a = _profile_index(stored_a.get("profiles", []))
    b = _profile_index(stored_b.get("profiles", []))
    valid_curves = 0
    for k in sorted(a.keys() & b.keys(), key=lambda x: (x[0] or "", x[1] or "")):
        name, units = k
        old, new = _profile_sample(a[k]), _profile_sample(b[k])
        domain = sorted(old.keys() | new.keys())
        if len(domain) > MAX_PROFILE:
            domain = domain[::max(1, (len(domain) + MAX_PROFILE - 1) // MAX_PROFILE)]
        first_seen, second_seen = [], []
        delta = np.full(len(domain), np.nan)
        for i, x in enumerate(domain):
            first = old.get(x)
            last = new.get(x)
            first_seen.append(first if first is not None else np.nan)
            second_seen.append(last if last is not None else np.nan)
            if first is not None and last is not None:
                delta[i] = last - first
        stats = describe(delta)
        if stats["count"] < 3:
            continue
        valid_curves += 1
        reading.curve(name + " / first", domain, first_seen, units)
        reading.curve(name + " / second", domain, second_seen, units)
        reading.curve(name + " / change", domain, delta, units)
        output.append({"Profile": name, "Units": units, "Shared measured stations": stats["count"],
                       "Median change": stats["median"], "Departure p10": stats["p10"], "Departure p90": stats["p90"]})
    return output, valid_curves


def _context_rows(old, new):
    keys = sorted(old["source_set"].keys() | new["source_set"].keys())
    sources = []
    for role in keys:
        before = old["source_set"].get(role)
        after = new["source_set"].get(role)
        sources.append({"Source role": role, "First original": before, "Second original": after,
                        "Same original": before is not None and before == after})
    return sources


def _table_fields(a, b):
    common = set().union(*(row.keys() for row in a)).intersection(
        set().union(*(row.keys() for row in b)))
    for fields in (("Original X", "Original Y"), ("Reference X", "Reference Y"),
                   ("Row", "Column"), ("Station",), ("Mark",), ("Side",), ("Along px",)):
        if all(k in common for k in fields):
            return fields
    return ()


def _shared_rows(a, b, exact):
    if not exact or not a or not b:
        return [], []
    roles = _table_fields(a, b)
    if not roles:
        return [], []
    x, y = _indexed(a, roles), _indexed(b, roles)
    common = sorted(x.keys() & y.keys(), key=lambda values: tuple(str(v) for v in values))
    output = []
    for key in common[:MAX_TABLE]:
        row_a, row_b = x[key], y[key]
        numbers = []
        for field in (row_a.keys() & row_b.keys()) - set(roles):
            x0, x1 = _number(row_a[field]), _number(row_b[field])
            if x0 is not None and x1 is not None:
                numbers.append((field, x0, x1))
        for field, f, t in sorted(numbers)[:20]:
            readout = {name: value for name, value in zip(roles, key)}
            readout.update({"Field": field, "First": scalar(f), "Second": scalar(t), "Change": scalar(t - f)})
            output.append(readout)
            if len(output) >= MAX_TABLE:
                break
        if len(output) >= MAX_TABLE:
            break
    return list(roles), output


def _cover(source_a, source_b):
    a = Box(**source_a["box"])
    b = Box(**source_b["box"])
    overlap = a.intersect(b)
    union = a.area + b.area - (overlap.area if overlap else 0)
    percent = 100 * overlap.area / union if overlap and union else 0
    return a, b, overlap, percent


def compare_saved(store, job, before, after):
    if before == after:
        raise BenchError("Choose two different saved readings to compare.")
    old = store.reading(job.key, before)
    new = store.reading(job.key, after)
    source_a, source_b = old["data"], new["data"]
    a, b, overlap, part = _cover(source_a, source_b)
    state, common, exact, equal_sources, same_geometry, reason = _fits(old, new, True, True)
    reading = Reading("saved-compare", "Saved inspection comparison", b)
    reading.metric("Inspection tools agree", old["tool"] == new["tool"])
    reading.metric("Common unchanged originals", len(exact))
    reading.metric("Comparable measurement frame", state)
    reading.metric("Work frame intersection", scalar(part, 2), "%")
    if equal_sources and "reference" in exact:
        reading.outline(a, "First frame", "blue")
        reading.outline(b, "Second frame", "magenta")
        if overlap:
            reading.outline(overlap, "", "cyan")
    measures = _metric_measures(source_a, source_b, state)
    geometry = state and _line_geometry(old, new)
    domain_curves, measured = _profile_checks(source_a, source_b, reading, geometry)
    row_fields, point_rows = _shared_rows(source_a.get("rows", []), source_b.get("rows", []), geometry)
    reading.metric("Profiles with common stations", measured, "profiles")
    reading.metric("Matched data rows", len(point_rows), "rows")
    reading.rows.extend(measures)
    reading.value.update(compare_reason=reason, common_source_roles=sorted(common),
                         unchanged_roles=sorted(exact), same_line=geometry,
                         source_comparison=_context_rows(old, new), profile_results=domain_curves,
                         matched_row_fields=row_fields, matched_rows=point_rows,
                         reading_pair=[before, after])
    if state:
        reading.notes.append("Exact numeric changes use the saved source frame. Missing values stay blank.")
    else:
        reading.notes.append("The saved measurements have different evidence context. Numeric changes are unavailable.")
    return reading.dump()


def compare_summary(store, job, selected):
    if not isinstance(selected, list) or len(selected) != 2:
        raise BenchError("Select two saved readings for a side-by-side comparison.")
    report = compare_saved(store, job, *selected)
    labels = []
    for key in selected:
        result = store.reading(job.key, key)
        labels.append({"title": result["title"], "date": result["created_at"], "key": key, "tool": result["tool"]})
    report["value"]["saved_readings"] = labels
    return report
