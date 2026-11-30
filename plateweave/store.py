"""Persistent source originals, typed job settings and adoptable readings."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import sqlite3
import uuid

from .model import Asset, BenchError, Ink, Job, timestamp, text
from .pixels import Source, decode, display_name


ID = re.compile(r"[0-9a-f]{24}\Z")
ROLES = ("reference", "cyan", "magenta", "yellow", "proof")
MAX_JOBS = 96
MAX_READINGS_PER_JOB = 120
MAX_ASSETS = 220
MAX_SETTING_BYTES = 48_000
MAX_READING_BYTES = 1_100_000
DEFAULT_INKS = {
    "reference": {"title": "Key plate", "color": [31, 47, 66], "strength": 0.92},
    "cyan": {"title": "Baltic", "color": [18, 119, 139], "strength": 0.83},
    "magenta": {"title": "Mulberry", "color": [172, 35, 87], "strength": 0.86},
    "yellow": {"title": "Ochre", "color": [249, 187, 46], "strength": 0.78},
}
APP_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS asset (
    key TEXT PRIMARY KEY,
    sha TEXT NOT NULL UNIQUE,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS job (
    key TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    assets TEXT NOT NULL,
    inks TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK(revision > 0),
    settings TEXT NOT NULL,
    adopted TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_recent ON job(updated_at DESC);
CREATE TABLE IF NOT EXISTS reading (
    key TEXT PRIMARY KEY,
    job TEXT NOT NULL REFERENCES job(key) ON DELETE CASCADE,
    tool TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    source_set TEXT NOT NULL,
    method TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS readings_recent ON reading(job, updated_at DESC);
CREATE TABLE IF NOT EXISTS history (
    event INTEGER PRIMARY KEY AUTOINCREMENT,
    job TEXT NOT NULL REFERENCES job(key) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    details TEXT NOT NULL,
    moment TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS job_change_log ON history(job, event DESC);
"""


def json_bytes(value):
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                          separators=(",", ":")).encode()
    except (ValueError, TypeError) as exc:
        raise BenchError("Settings and results need stable JSON values.") from exc


def json_fit(value, limit, label):
    encoded = json_bytes(value)
    if len(encoded) > limit:
        raise BenchError(f"{label} is too large to keep.")
    return encoded.decode()


def key_value(value, label):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise BenchError(f"Unknown {label} identifier.")
    return value


def new_key():
    return uuid.uuid4().hex[:24]


class Store:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.originals = self.directory / "originals"
        self.normalized = self.directory / "oriented"
        self.db = self.directory / "plateweave.sqlite3"
        self.originals.mkdir(parents=True, exist_ok=True)
        self.normalized.mkdir(parents=True, exist_ok=True)
        with self.read() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, APP_VERSION):
                raise BenchError("This work library was created with another PlateWeave version.")
            connection.executescript(SCHEMA)
            connection.execute(f"PRAGMA user_version={APP_VERSION}")

    def connection(self):
        c = sqlite3.connect(self.db, timeout=10, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=10000")
        return c

    @contextmanager
    def read(self):
        c = self.connection()
        try:
            yield c
        finally:
            c.close()

    @contextmanager
    def edit(self):
        with self.read() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
            except Exception:
                c.rollback()
                raise
            else:
                c.commit()

    def _write_bytes(self, path, contents):
        draft = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            with draft.open("xb") as output:
                output.write(contents)
                output.flush()
                os.fsync(output.fileno())
            os.replace(draft, path)
        finally:
            draft.unlink(missing_ok=True)

    def import_asset(self, payload, filename, synthetic=False):
        decoded = decode(payload)
        with self.edit() as c:
            existing = c.execute("SELECT data FROM asset WHERE sha=?", (decoded.sha256,)).fetchone()
            if existing:
                return Asset.stored(json.loads(existing["data"]))
            if c.execute("SELECT count(*) FROM asset").fetchone()[0] >= MAX_ASSETS:
                raise BenchError("This library is at its limit of 220 imported originals.")
            asset = Asset(new_key(), display_name(filename), decoded.image_format,
                          decoded.width, decoded.height, decoded.sha256, decoded.size,
                          timestamp(), bool(synthetic))
            source, oriented = self.original_path(asset.key), self.oriented_path(asset.key)
            self._write_bytes(source, payload)
            try:
                self._write_bytes(oriented, decoded.png())
                c.execute("INSERT INTO asset(key,sha,data) VALUES(?,?,?)",
                          (asset.key, asset.content_sha256, json_bytes(asset.dump()).decode()))
            except Exception:
                source.unlink(missing_ok=True)
                oriented.unlink(missing_ok=True)
                raise
        return asset

    def original_path(self, key):
        return self.originals / (key_value(key, "image") + ".source")

    def oriented_path(self, key):
        return self.normalized / (key_value(key, "image") + ".png")

    def get_asset(self, key, c=None):
        key_value(key, "image")
        if c is None:
            with self.read() as reader:
                return self.get_asset(key, reader)
        row = c.execute("SELECT data FROM asset WHERE key=?", (key,)).fetchone()
        if row is None:
            raise BenchError("That original is no longer in the library.")
        return Asset.stored(json.loads(row["data"]))

    def source(self, key):
        self.get_asset(key)
        path = self.oriented_path(key)
        try:
            return Source.from_png(path)
        except FileNotFoundError as exc:
            raise BenchError("The oriented asset is missing from the library volume.") from exc

    def _as_job(self, row):
        if row is None:
            raise BenchError("The selected press job was not found.")
        inks_data = json.loads(row["inks"])
        inks = tuple(Ink.parse(role, inks_data[role]) for role in DEFAULT_INKS if role in inks_data)
        return Job(row["key"], row["title"], json.loads(row["assets"]), inks,
                   row["created_at"], row["updated_at"], row["revision"],
                   json.loads(row["settings"]), json.loads(row["adopted"]))

    def job(self, key, c=None):
        key_value(key, "job")
        if c is None:
            with self.read() as reader:
                return self.job(key, reader)
        return self._as_job(c.execute("SELECT * FROM job WHERE key=?", (key,)).fetchone())

    def jobs(self):
        with self.read() as c:
            return [self._as_job(row) for row in c.execute("SELECT * FROM job ORDER BY updated_at DESC,key LIMIT ?", (MAX_JOBS,))]

    def _assets_for_roles(self, assets, c):
        if not isinstance(assets, dict) or "reference" not in assets:
            raise BenchError("A press job needs a reference plate original.")
        for role, key in assets.items():
            if role not in ROLES:
                raise BenchError("The job contains an unknown plate role.")
            self.get_asset(key, c)
        return dict(assets)

    def _inks_for_roles(self, assets, inks):
        if not isinstance(inks, dict):
            raise BenchError("Ink assignments need named plate roles.")
        if set(inks) - set(DEFAULT_INKS):
            raise BenchError("Ink can only be assigned to color plates.")
        return {role: Ink.parse(role, inks.get(role, defaults)).dump()
                for role, defaults in DEFAULT_INKS.items() if role in assets}

    def new_job(self, title, assets, inks=None, settings=None):
        title = text(title, "Job name", 90)
        now = timestamp()
        key = new_key()
        with self.edit() as c:
            if c.execute("SELECT count(*) FROM job").fetchone()[0] >= MAX_JOBS:
                raise BenchError("This volume has reached 96 press jobs.")
            assets = self._assets_for_roles(assets, c)
            ink_data = self._inks_for_roles(assets, inks or {})
            defaults = json_fit(settings or {}, MAX_SETTING_BYTES, "Initial job settings")
            c.execute("INSERT INTO job VALUES(?,?,?,?,?,?,?,?,?)",
                      (key, title, json_bytes(assets), json_bytes(ink_data), now, now, 1, defaults, "{}"))
            self._event(c, key, "created", {"source_roles": list(assets)})
        return self.job(key)

    def revise(self, key, expected, title, settings, inks):
        title = text(title, "Job name", 90)
        if not isinstance(settings, dict):
            raise BenchError("Job settings need named values.")
        settings_text = json_fit(settings, MAX_SETTING_BYTES, "Job settings")
        with self.edit() as c:
            job = self.job(key, c)
            self._check_revision(job, expected)
            ink_data = self._inks_for_roles(job.assets, inks)
            c.execute("UPDATE job SET title=?,settings=?,inks=?,revision=revision+1,updated_at=? WHERE key=?",
                      (title, settings_text, json_bytes(ink_data), timestamp(), key))
            self._event(c, key, "updated", {"previous_revision": job.revision})
        return self.job(key)

    def change_asset(self, key, expected, role, asset_key):
        if role not in ROLES:
            raise BenchError("Unknown source role.")
        with self.edit() as c:
            job = self.job(key, c)
            self._check_revision(job, expected)
            assets = dict(job.assets)
            if asset_key is None:
                if role == "reference":
                    raise BenchError("A job cannot lose its reference original.")
                assets.pop(role, None)
            else:
                self.get_asset(asset_key, c)
                assets[role] = asset_key
            old = job.assets.get(role)
            if old == asset_key:
                return job
            adopted = {}
            for purpose, reading_id in job.adopted.items():
                record = self.reading(key, reading_id, c)
                if role not in record["source_set"]:
                    adopted[purpose] = reading_id
            settings = dict(job.settings)
            if role == "reference":
                for name in ("scale", "pairs", "box", "line_start", "line_end", "placements", "paper_box"):
                    settings.pop(name, None)
            else:
                placements = dict(settings.get("placements", {}))
                placements.pop(role, None)
                settings["placements"] = placements
            ink_data = self._inks_for_roles(assets, {ink.role: ink.dump() for ink in job.inks})
            c.execute("UPDATE job SET assets=?,inks=?,settings=?,adopted=?,revision=revision+1,updated_at=? WHERE key=?",
                      (json_bytes(assets), json_bytes(ink_data), json_bytes(settings), json_bytes(adopted), timestamp(), key))
            self._event(c, key, "source_changed", {"role": role, "previous": old, "replacement": asset_key,
                                                  "adoptions_kept": sorted(adopted)})
        return self.job(key)

    def _check_revision(self, job, expected):
        if type(expected) is not int or job.revision != expected:
            raise BenchError("The job was changed in another view. Reload it before saving.")

    def save_reading(self, key, expected, tool, title, source_set, method, result):
        tool = text(tool, "Inspection tool", 42)
        title = text(title, "Reading title", 90)
        when, reading_key = timestamp(), new_key()
        if not isinstance(source_set, dict) or not source_set:
            raise BenchError("An inspection record needs the original sources it actually used.")
        method_json = json_fit(method, MAX_SETTING_BYTES, "Reading settings")
        data_json = json_fit(result, MAX_READING_BYTES, "Reading")
        with self.edit() as c:
            job = self.job(key, c)
            self._check_revision(job, expected)
            if any(job.assets.get(role) != image for role, image in source_set.items()):
                raise BenchError("A reading cannot be saved against a changed original.")
            count = c.execute("SELECT count(*) FROM reading WHERE job=?", (key,)).fetchone()[0]
            if count >= MAX_READINGS_PER_JOB:
                raise BenchError("A press job can retain up to 120 readings.")
            c.execute("INSERT INTO reading VALUES(?,?,?,?,?,?,?,?,?)",
                      (reading_key, key, tool, title, when, when, json_bytes(source_set), method_json, data_json))
            self._event(c, key, "reading_saved", {"reading": reading_key, "tool": tool})
        return self.reading(key, reading_key)

    def _reading_record(self, row, summary=False):
        mini = dict(row)
        mini["source_set"] = json.loads(row["source_set"])
        if summary:
            mini.pop("method")
            mini.pop("data")
        else:
            mini["method"] = json.loads(row["method"])
            mini["data"] = json.loads(row["data"])
        return mini

    def reading(self, job_key, reading_key, c=None):
        key_value(job_key, "job")
        key_value(reading_key, "reading")
        if c is None:
            with self.read() as reader:
                return self.reading(job_key, reading_key, reader)
        found = c.execute("SELECT * FROM reading WHERE key=? AND job=?", (reading_key, job_key)).fetchone()
        if found is None:
            raise BenchError("That inspection reading does not belong to this job.")
        return self._reading_record(found)

    def readings(self, job):
        with self.read() as c:
            rows = c.execute("SELECT * FROM reading WHERE job=? ORDER BY updated_at DESC,rowid DESC", (job.key,))
            output = []
            for row in rows:
                record = self._reading_record(row, summary=True)
                record["adopted_as"] = [purpose for purpose, rid in job.adopted.items() if rid == record["key"]]
                record["current_sources"] = all(job.assets.get(role) == key for role, key in record["source_set"].items())
                output.append(record)
            return output

    def adopt(self, key, expected, reading_id, use):
        use = text(use, "Adoption target", 42)
        with self.edit() as c:
            job = self.job(key, c)
            self._check_revision(job, expected)
            record = self.reading(key, reading_id, c)
            if use not in record["data"].get("value", {}).get("adoptable_as", []):
                raise BenchError("That reading cannot supply the selected operation.")
            if any(job.assets.get(role) != value for role, value in record["source_set"].items()):
                raise BenchError("The saved reading's original sources do not match this job now.")
            adopted = dict(job.adopted)
            if adopted.get(use) == reading_id:
                return job
            adopted[use] = reading_id
            c.execute("UPDATE job SET adopted=?,revision=revision+1,updated_at=? WHERE key=?",
                      (json_bytes(adopted), timestamp(), key))
            self._event(c, key, "reading_adopted", {"reading": reading_id, "target": use})
        return self.job(key)

    def clear_adoption(self, key, expected, purpose):
        with self.edit() as c:
            job = self.job(key, c)
            self._check_revision(job, expected)
            adopted = dict(job.adopted)
            removed = adopted.pop(purpose, None)
            if removed is None:
                return job
            c.execute("UPDATE job SET adopted=?,revision=revision+1,updated_at=? WHERE key=?",
                      (json_bytes(adopted), timestamp(), key))
            self._event(c, key, "adoption_removed", {"reading": removed, "target": purpose})
        return self.job(key)

    def adopted(self, job, purpose):
        key = job.adopted.get(purpose)
        if key is None:
            return None
        item = self.reading(job.key, key)
        for role, source in item["source_set"].items():
            if job.assets.get(role) != source:
                return None
        return item

    def _event(self, c, key, event_type, details):
        c.execute("INSERT INTO history(job,event_type,details,moment) VALUES(?,?,?,?)",
                  (key, event_type, json_bytes(details), timestamp()))

    def log_event(self, key, event_type, details):
        key_value(key, "job")
        with self.edit() as c:
            self.job(key, c)
            self._event(c, key, event_type, details)

    def history(self, job, count=50):
        with self.read() as c:
            rows = c.execute("SELECT event,event_type,details,moment FROM history "
                             "WHERE job=? ORDER BY event DESC LIMIT ?", (job.key, count))
            return [{**dict(row), "details": json.loads(row["details"])} for row in rows]

    def verified_original(self, key):
        asset = self.get_asset(key)
        payload = self.original_path(key).read_bytes()
        if len(payload) != asset.byte_size or sha256(payload).hexdigest() != asset.content_sha256:
            raise BenchError("The retained original no longer matches its import fingerprint.")
        return asset, payload
