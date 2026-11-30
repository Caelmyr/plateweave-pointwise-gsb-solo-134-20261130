"""HTTP entry points for the local press bench and exact source downloads."""

from io import BytesIO
from pathlib import Path
import os

from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from .comparison import compare_summary
from .export import export_bundle
from .model import BenchError, Options
from .pixels import MAX_BYTES
from .store import ROLES, Store
from .workflow import Bench, public_catalog

BASE = Path(__file__).resolve().parents[1]


def json_object():
    if not request.is_json:
        raise BenchError("Send the requested controls as a JSON object.")
    try:
        body = request.get_json()
    except BadRequest as exc:
        raise BenchError("The requested controls are not valid JSON.") from exc
    if not isinstance(body, dict):
        raise BenchError("Send the requested controls as a JSON object.")
    return body


def download(payload, media, name):
    response = send_file(BytesIO(payload), mimetype=media, as_attachment=True, download_name=name,
                         max_age=0, etag=False, conditional=False)
    return response


def create_app():
    app = Flask(__name__, static_folder=str(BASE / "web"), static_url_path="/ui")
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 800_000
    app.config["MAX_FORM_MEMORY_SIZE"] = 850_000
    app.json.sort_keys = False
    directory = os.environ.get("PLATEWEAVE_DATA", str(BASE / "runtime-data"))
    store = Store(directory)
    bench = Bench(store, BASE / "examples")

    @app.errorhandler(BenchError)
    def client_error(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(RequestEntityTooLarge)
    def size_error(error):
        return jsonify(error="Upload one source image below 20 MiB."), 413

    @app.errorhandler(404)
    def missing(error):
        if request.path.startswith("/api/"):
            return jsonify(error="This workbench operation or resource does not exist."), 404
        return error

    @app.after_request
    def local_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' blob: data:; "
                                                       "style-src 'self'; script-src 'self'; "
                                                       "frame-ancestors 'none'; object-src 'none'")
        if request.path.startswith("/api/") and not request.path.endswith("/preview"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html", max_age=0)

    @app.get("/api/health")
    def health():
        with store.read() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
        return jsonify(status="ok", product="PlateWeave", format_version=version)

    @app.get("/api/tools")
    def catalog():
        return jsonify(tools=public_catalog(), source_roles=ROLES)

    @app.get("/api/jobs")
    def list_jobs():
        return jsonify(jobs=[job.dump() for job in store.jobs()])

    @app.post("/api/jobs")
    def new_job():
        body = json_object()
        job = store.new_job(body.get("title"), body.get("assets"), body.get("inks"), body.get("settings"))
        return jsonify(bench.job_document(job.key)), 201

    @app.post("/api/demo")
    def load_demo():
        job = bench.demo()
        return jsonify(bench.job_document(job.key)), 201

    @app.get("/api/jobs/<key>")
    def read_job(key):
        return jsonify(bench.job_document(key))

    @app.put("/api/jobs/<key>")
    def update_job(key):
        body = json_object()
        store.revise(key, body.get("revision"), body.get("title"), body.get("settings"), body.get("inks"))
        return jsonify(bench.job_document(key))

    @app.put("/api/jobs/<key>/sources/<role>")
    def attach_source(key, role):
        body = json_object()
        asset = body.get("asset")
        if asset is not None and not isinstance(asset, str):
            raise BenchError("Choose an imported original to attach.")
        store.change_asset(key, body.get("revision"), role, asset)
        return jsonify(bench.job_document(key))

    @app.post("/api/sources")
    def import_source():
        src = request.files.get("image")
        if src is None:
            raise BenchError("Choose an image to import.")
        data = src.stream.read(MAX_BYTES + 1)
        asset = store.import_asset(data, src.filename)
        return jsonify(asset=asset.dump()), 201

    @app.get("/api/sources/<key>/preview")
    def source_preview(key):
        asset = store.get_asset(key)
        return send_file(store.oriented_path(key), mimetype="image/png", max_age=3600, etag=asset.content_sha256)

    @app.get("/api/sources/<key>/original")
    def source_original(key):
        asset, payload = store.verified_original(key)
        return download(payload, "application/octet-stream", asset.filename)

    @app.post("/api/jobs/<key>/measure/<tool>")
    def measure(key, tool):
        body = json_object()
        _, result, _, _ = bench.measure(key, tool, body)
        return jsonify(result=result)

    @app.post("/api/jobs/<key>/preview/<tool>")
    def preview(key, tool):
        body = json_object()
        payload = bench.preview(key, tool, body)
        return Response(payload, mimetype="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/jobs/<key>/probe")
    def probe(key):
        return jsonify(probe=bench.probe(key, json_object()))

    @app.post("/api/jobs/<key>/readings/<tool>")
    def save_reading(key, tool):
        body = json_object()
        entry = bench.save_measurement(key, tool, body.get("inputs", {}), body.get("revision"), body.get("title"))
        return jsonify(reading=entry, document=bench.job_document(key)), 201

    @app.get("/api/jobs/<key>/readings/<rid>")
    def saved_reading(key, rid):
        job = store.job(key)
        selected = store.reading(job.key, rid)
        return jsonify(reading=selected)

    @app.put("/api/jobs/<key>/adopt/<purpose>")
    def adopt_reading(key, purpose):
        body = json_object()
        store.adopt(key, body.get("revision"), body.get("reading"), purpose)
        return jsonify(bench.job_document(key))

    @app.delete("/api/jobs/<key>/adopt/<purpose>")
    def clear_reading(key, purpose):
        body = json_object()
        store.clear_adoption(key, body.get("revision"), purpose)
        return jsonify(bench.job_document(key))

    @app.post("/api/jobs/<key>/readings/<rid>/verify")
    def verify_reading(key, rid):
        result = bench.verify_wheel_ticket(key, rid)
        return jsonify(verification=result, events=store.history(store.job(key)))

    @app.get("/api/jobs/<key>/readings/<rid>/download/<kind>")
    def reading_download(key, rid, kind):
        return download(*bench.download(key, rid, kind))

    @app.post("/api/jobs/<key>/compare")
    def compare_readings(key):
        body = json_object()
        job = store.job(key)
        return jsonify(result=compare_summary(store, job, body.get("readings")))

    @app.post("/api/jobs/<key>/proof-bundle")
    def bundle(key):
        body = json_object()
        include = Options.parse(body).switch("include_originals", False)
        job = store.job(key)
        payload = export_bundle(store, job, body.get("readings"), include)
        return download(payload, "application/zip", "plateweave-proof-package.zip")

    return app
