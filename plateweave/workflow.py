"""Application service for running inspections against chosen and adopted sources."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import calibration, carriage, colorwork, detail, distortion, edge, filmqc, paper, press, pressmarks, production, proofqc, register, separations, witness
from .export import data_csv, docket_image, native_proof, sheet_pdf, sheet_preview
from .model import Affine, BenchError, Box, Options, Point, Setup, finite, scalar, text
from .pixels import png_bytes


@dataclass(frozen=True)
class Inspection:
    key: str
    name: str
    group: str
    summary: str
    fields: tuple[str, ...]
    category: str
    engine: object


TOOLS = (
    Inspection("marks", "Registration marks", "Register", "Locate measurable crosses on an original plate.", ("source_role", "arm_radius", "mark_half_width", "mark_strength", "max_marks", "polarity"), "sources", register.search_marks),
    Inspection("register", "Paired registration fit", "Register", "Fit the labeled originals without altering them.", ("moving_role", "fit_model", "fit_gate", "pairs"), "registration", register.fit_register),
    Inspection("drift", "Local press drift", "Register", "Compare how matched texture moves inside the adopted placement.", ("moving_role", "station_side", "search_radius", "patch_correlation"), "registration", register.patch_drift),
    Inspection("scale", "Physical ruler", "Register", "Measure a source line using a known span.", ("placement_uncertainty", "ruler"), "sources", calibration.physical_scale),
    Inspection("square", "Target squareness", "Register", "Read four measured sides and angles on a check target.", ("target_side_mm",), "sources", calibration.square_check),
    Inspection("ruler", "Ruler contrast", "Register", "Inspect luma transitions across a printed rule.", ("tick_blur", "tick_band", "tick_change"), "sources", calibration.ruler_contrast),
    Inspection("overlay", "Color plate composite", "Film", "Mix the placed ink colors on the original reference grid.", ("plate_threshold", "support_mode", "ink_render", "plate_polarity"), "composite", separations.composite_reading),
    Inspection("coverage", "Plate coverage", "Film", "Measure ink on each supported plate and the same crop.", ("plate_threshold", "plate_polarity", "paper_white"), "composite", separations.coverage_reading),
    Inspection("overlap", "Overlap and ink load", "Film", "Locate where multiple real plate footprints meet.", ("plate_threshold", "overlap_layers", "overlap_piece", "mark_overlap_parts"), "composite", separations.overlap_reading),
    Inspection("plate", "Plate film preview", "Film", "Inspect and download a source-scale monochrome film.", ("source_role", "plate_threshold", "plate_polarity", "plate_output"), "composite", separations.plate_reading),
    Inspection("islands", "Ink islands", "Film", "Identify independent solid elements and clipped groups.", ("source_role", "plate_threshold", "island_area", "connectivity"), "paper", detail.islands),
    Inspection("openings", "Negative spaces", "Film", "Separate closed openings from background and missing pixels.", ("source_role", "plate_threshold", "opening_area", "include_open_background"), "paper", detail.apertures),
    Inspection("strokes", "Stroke width stations", "Film", "Measure actual bounded ink width across the guide.", ("plate_threshold", "stroke_reach", "stroke_stations", "stroke_minimum"), "paper", detail.cross_strokes),
    Inspection("thin", "Thin film warning", "Film", "Find narrow original ink ridges before making a screen.", ("source_role", "plate_threshold", "film_min_width", "film_density_gate"), "paper", detail.thin_film),
    Inspection("clearance", "Feature gap check", "Film", "Measure supported separation between actual ink islands.", ("source_role", "plate_threshold", "feature_distance", "contact_area"), "paper", detail.contact_distance),
    Inspection("paper", "Paper base", "Paper", "Read and adopt a supported blank-paper level.", ("source_role", "paper_cells"), "sources", paper.reference_paper),
    Inspection("density", "Ink density grid", "Paper", "Read density per supported station using the current blank.", ("source_role", "density_rows", "density_columns", "dense_gate", "grid_support", "paper_white"), "paper", paper.density_grid),
    Inspection("uniform", "Paper shading", "Paper", "Look for spatial change in the photographed support.", ("source_role", "shading_radius", "shade_exclusion", "shade_amount"), "sources", paper.uniformity),
    Inspection("profile", "Original density profile", "Paper", "Follow the actual luminance and density across a line.", ("profile_half_width", "dense_gate", "paper_white"), "paper", paper.density_profile),
    Inspection("border", "Blank margin check", "Paper", "Measure stray ink in four disjoint edge bands.", ("source_role", "border_px", "border_density", "paper_white"), "paper", paper.blank_border),
    Inspection("strip", "Tone control strip", "Paper", "Read an ordered set of measured exposure or density steps.", ("source_role", "tone_steps", "strip_direction", "strip_white", "strip_margin"), "sources", calibration.control_strip),
    Inspection("edge", "Ink edge spread", "Texture", "Read signed transitions across the same original edge.", ("edge_half_width", "edge_stations", "edge_contrast", "edge_warning", "edge_direction"), "sources", edge.edge_spread),
    Inspection("screen", "Fabric screen pitch", "Texture", "Find a dominant structure period in a supported patch.", ("source_role", "screen_period_min", "screen_period_max"), "sources", edge.screen_pitch),
    Inspection("dots", "Observed dot spacing", "Texture", "Read spacing between real dark-dot centers.", ("source_role", "dot_blur", "dot_exclusion", "dot_luma_contrast"), "sources", edge.dot_spacing),
    Inspection("texture", "Paper and ink texture", "Texture", "Compare actual high-frequency contrast across a patch.", ("source_role", "texture_blur", "texture_edge_gate"), "sources", edge.relief_texture),
    Inspection("sheet", "Press sheet", "Output", "Place the measured crop on a sheet at actual size.", ("sheet_width", "sheet_height", "sheet_copies", "sheet_margins", "gutter_x", "gutter_y", "sheet_orientation", "trim_gap", "trim_arm", "ruler"), "sources", press.sheet_plan),
    Inspection("limit", "Physical trim guard", "Output", "Mark physical trim boundaries back into the original.", ("physical_limits", "border_warning_mm", "trim_luma", "ruler"), "sources", press.physical_limits),
    Inspection("proofdiff", "Actual proof deviation", "Output", "Compare a photograph and the plate preview on shared evidence.", ("proof_tolerance", "proof_columns", "proof_rows", "proof_min_coverage"), "composite", press.proof_difference),
    Inspection("proofline", "Actual versus plate line", "Output", "Read actual and predicted luma on the same transect.", ("proof_line_width",), "composite", press.proof_traverse),
    Inspection("paired", "Registered source crop", "Register", "Show the two original images at the same reference positions.", ("moving_role", "paired_crop_support", "paired_crop_layout", "paired_min_coverage"), "paired", witness.registered_crop),
    Inspection("keycheck", "Aligned originals check", "Register", "Locate image evidence that differs after placement.", ("moving_role", "comparison_swing", "comparison_region"), "paired", witness.aligned_evidence),
    Inspection("tiles", "Registration check regions", "Register", "Read comparable texture and check the adopted placement over the image.", ("moving_role", "match_tiles_x", "match_tiles_y", "match_local_support", "match_local_correlation"), "paired", witness.region_correlation),
    Inspection("matchline", "Registered line evidence", "Register", "Read the paired sources along one original physical guide.", ("moving_role", "paired_profile_width"), "paired", witness.paired_line),
    Inspection("oblique", "Oriented evidence crop", "Output", "Prepare a supported crop parallel to a chosen source edge.", ("extract_depth", "extract_sampling", "extract_side"), "sources", witness.oblique_extract),
    Inspection("color", "Proof color stations", "Paper", "Compare measured stations with a chosen proof color.", ("source_role", "color_columns", "color_rows", "color_compare_rgb", "color_delta_gate", "color_min_support"), "sources", colorwork.color_cells),
    Inspection("palette", "Observed swatch territories", "Paper", "Assign supported source colors to distinguishable sample swatches.", ("source_role", "palette_distance", "palette_margin"), "sources", colorwork.palette_coverage),
    Inspection("colorline", "Relative color profile", "Paper", "Measure relative color along an original transect.", ("color_compare_rgb", "color_profile_width"), "sources", colorwork.color_line),
    Inspection("cast", "Paper color cast", "Paper", "Read the relative tint of bright original paper.", ("source_role", "cast_light_gate"), "sources", colorwork.paper_cast),
    Inspection("ladder", "Exposure threshold ladder", "Film", "Compare plate coverage over selected gates.", ("source_role", "ladder_start", "ladder_end", "ladder_steps", "film_soft_band"), "paper", filmqc.transfer_ladder),
    Inspection("bridges", "Fragile film bridges", "Film", "Locate film islands relying on narrow connections.", ("source_role", "plate_threshold", "bridge_radius", "bridge_area"), "paper", filmqc.bridge_check),
    Inspection("transfer", "Plate transfer line", "Film", "Read supported solid runs and occupancy across a guide.", ("plate_threshold", "transfer_half_width", "transfer_axis_support", "solid_band_gate"), "paper", filmqc.transfer_axis),
    Inspection("wheel", "Pressure wheel ticket", "Film", "Sign one locked two-wheel carriage setting that clears every solid run on the guide.", ("plate_threshold", "transfer_half_width", "transfer_axis_support", "solid_band_gate"), "paper", carriage.wheel_ticket),
    Inspection("specks", "Film speckle count", "Film", "Count small evidenced ink islands away from missing edges.", ("source_role", "plate_threshold", "speckle_min", "speckle_max"), "paper", filmqc.speckle),
    Inspection("filmmap", "Film exposure stations", "Film", "Measure clear, solid and unresolved exposure samples in each station.", ("source_role", "film_columns", "film_rows", "film_solid_gate", "film_clear_gate", "film_station_support", "film_margin_gate"), "paper", filmqc.film_cells),
    Inspection("frame", "Frame size and skew", "Output", "Read original frame geometry against the known frame dimensions.", ("frame_target_width", "frame_target_height", "frame_side_tolerance", "ruler"), "sources", pressmarks.register_frame),
    Inspection("margin", "Press edge ink clearance", "Output", "Measure first supported ink near each side of the original frame.", ("press_margin_reach", "press_margin_stations", "press_margin_luma", "press_margin_side"), "sources", pressmarks.edge_margin),
    Inspection("fidaxis", "Press fiducial line", "Register", "Refine already marked source positions and read their alignment.", ("fiducial_points", "fiducial_luma", "fiducial_radius"), "sources", pressmarks.fiducial_axis),
    Inspection("halos", "Ink edge halo read", "Texture", "Compare supported clear and ink-side evidence at the local boundary.", ("dry_check_luma", "dry_zone_width"), "sources", pressmarks.ink_dryness),

    Inspection("filmset", "Matched film set", "Output", "Send each native plate through a common physical sheet layout.", ("sheet_width", "sheet_height", "sheet_margins", "set_copies", "sheet_orientation", "set_min_support", "set_film_tone", "set_common_only", "set_preview_role", "plate_threshold", "ruler"), "composite", production.film_set),
    Inspection("balance", "Plate balance stations", "Film", "Compare registered plate ink shares on the same original station.", ("ink_balance_columns", "ink_balance_rows", "plate_threshold", "ink_balance_minimum_support", "ink_balance_difference"), "composite", production.plate_balance),
    Inspection("footprint", "Color plate footprints", "Film", "Read the actual plate combinations observed on common source evidence.", ("plate_threshold", "support_mode"), "composite", production.color_plate_occupancy),
    Inspection("stock", "Stock clearance stations", "Output", "Locate supported original stations relative to physical stock.", ("stock_edges", "stock_margin_mm", "ruler"), "sources", production.stock_clearance),
    Inspection("traps", "Inter-plate boundary risk", "Film", "Find narrow gaps between evidenced neighboring plate edges.", ("plate_threshold", "trap_distance_px"), "composite", proofqc.boundary_risk),
    Inspection("cliptone", "Exposure clipping", "Paper", "Check the near-white and near-dark evidence distribution.", ("source_role", "white_clip", "black_clip", "tone_bands"), "sources", proofqc.clipping_report),
    Inspection("noise", "Film grain disturbance", "Texture", "Measure native local departures around ink or paper levels.", ("source_role", "noise_window", "noise_warning", "noise_min_live", "station_tones"), "sources", proofqc.group_noise),
    Inspection("swatches", "Printed control swatches", "Paper", "Measure each swatch along the marked original strip.", ("swatch_count", "swatch_half_width", "swatch_inset", "swatch_min_support"), "sources", proofqc.ink_profile_swatches),
    Inspection("evidence", "Original support map", "Paper", "Distinguish source gaps from pale opaque paper.", ("source_role", "missing_zone_minimum"), "sources", proofqc.mask_origin),
    Inspection("ruledge", "Ruled edge straightness", "Register", "Measure native source deviations along a printed guide.", ("rule_search_width", "rule_stations", "rule_edge_direction", "rule_min_slope"), "sources", distortion.ruled_edge),
    Inspection("gridline", "Measured press grid", "Register", "Read the actual horizontal and vertical spacings of marked intersections.", ("grid_points", "target_columns", "target_rows", "target_period_x", "target_period_y"), "sources", distortion.square_grid),
    Inspection("inkangles", "Directional ink structure", "Texture", "Read the predominant directions of original ink edges.", ("skew_sigma", "skew_slope_gate", "skew_bins"), "sources", distortion.skew_histogram),

)
TOOLS_BY_ID = {item.key: item for item in TOOLS}


def public_catalog():
    return [{"key": item.key, "name": item.name, "group": item.group, "summary": item.summary,
             "fields": list(item.fields)} for item in TOOLS]


def tool_record(tool):
    try:
        return TOOLS_BY_ID[tool]
    except (KeyError, TypeError) as exc:
        raise BenchError("Choose a listed PlateWeave inspection.") from exc


def prepared_payload(job, incoming):
    if not isinstance(incoming, dict):
        raise BenchError("Inspection inputs must be a JSON object.")
    settings = dict(job.settings)
    for key in ("box", "line_start", "line_end", "pairs", "scale", "placements", "paper_box",
                "moving_box", "placement", "paper_by_role"):
        if key in incoming:
            settings[key] = incoming[key]
    tool_options = settings.get("tool_options", {})
    if not isinstance(tool_options, dict):
        raise BenchError("The job tool settings are invalid.")
    override = incoming.get("options", {})
    if not isinstance(override, dict):
        raise BenchError("Tool settings require named values.")
    return {**settings, **tool_options, **override}


class Bench:
    def __init__(self, store, examples):
        self.store = store
        self.examples = Path(examples).resolve()

    def demo(self):
        sources = {}
        for role, fname in (
            ("reference", "key-plate.png"), ("cyan", "blue-plate.png"),
            ("magenta", "berry-plate.png"), ("yellow", "gold-plate.png"),
            ("proof", "press-proof.png"),
        ):
            path = self.examples / fname
            sources[role] = self.store.import_asset(path.read_bytes(), fname, synthetic=True).key
        with (self.examples / "bench-settings.json").open() as f:
            import json
            defaults = json.load(f)
        return self.store.new_job("Night garden / three colors", sources, settings=defaults)

    def job_document(self, key):
        job = self.store.job(key)
        sources = {role: self.store.get_asset(source).dump() for role, source in job.assets.items()}
        for role, asset in sources.items():
            asset["preview"] = f"/api/sources/{asset['key']}/preview"
            asset["download"] = f"/api/sources/{asset['key']}/original"
        return {"job": job.dump(), "assets": sources, "readings": self.store.readings(job),
                "events": self.store.history(job)}

    def current_placements(self, job):
        result = {}
        for role in job.assets:
            if role == "reference":
                continue
            selection = self.store.adopted(job, "placement_" + role)
            if selection:
                val = selection["data"]["value"]
                if val.get("role") == role:
                    result[role] = Affine.parse(val["placement"]).dump()
        return result

    def current_paper(self, job):
        result = {}
        for role in job.assets:
            reading = self.store.adopted(job, "paper_" + role)
            if reading:
                luma = finite(reading["data"]["value"].get("luma"), "Adopted paper")
                if 0.1 <= luma <= 1:
                    result[role] = luma
        return result

    def current_scale(self, job):
        reading = self.store.adopted(job, "scale")
        if reading:
            return reading["data"]["value"]["scale"]
        return job.settings.get("scale")

    def _roles_for(self, job, opts, tool):
        if tool.category == "composite":
            return tuple(job.assets)
        if tool.category in ("paired", "registration"):
            requested = opts.values.get("moving_role")
            if requested is None:
                requested = next((name for name in ("cyan", "magenta", "yellow", "proof") if name in job.assets), None)
            return ("reference", requested) if requested in job.assets else ("reference",)
        role = opts.values.get("source_role", "reference")
        if role not in job.assets:
            raise BenchError("That original source role is not attached.")
        return tuple(dict.fromkeys(("reference", role)))

    def _context(self, job, payload, tool, load_all=False):
        available = prepared_payload(job, payload)
        opts = Options.parse(available)
        asset = self.store.get_asset(job.assets["reference"])
        adopted_affine = self.current_placements(job)
        if "placements" not in payload and "placements" not in payload.get("options", {}):
            previous = job.settings.get("placements", {})
            if isinstance(previous, dict):
                available["placements"] = {**previous, **adopted_affine}
        if tool.key == "drift" and "placement" not in available:
            name = available.get("moving_role", next((name for name in ("cyan", "magenta", "yellow", "proof")
                                                     if name in job.assets), None))
            available["placement"] = adopted_affine.get(name) or job.settings.get("placements", {}).get(name)
        if "scale" not in payload and self.store.adopted(job, "scale"):
            available["scale"] = self.current_scale(job)
        setup = Setup.parse(asset.width, asset.height, available, self.current_scale(job))
        roles = tuple(job.assets) if load_all else self._roles_for(job, opts, tool)
        sources = {role: self.store.source(job.assets[role]) for role in roles}
        papers = self.current_paper(job)
        if isinstance(payload.get("options", {}).get("retained_paper"), dict):
            retained = payload["options"]["retained_paper"]
            papers = {k: finite(v, "Retained paper level") for k, v in retained.items() if k in job.assets}
        return setup, sources, adopted_affine, papers

    def measure(self, job_key, tool_id, inputs):
        job = self.store.job(job_key)
        tool = tool_record(tool_id)
        setup, sources, adopted, papers = self._context(job, inputs, tool)
        if tool.category == "composite":
            reading, used = tool.engine(job, sources, setup, adopted, papers.get("reference"))
        elif tool.category == "paired":
            reading, used = tool.engine(sources, setup, adopted)
        elif tool.category == "paper":
            reading, used = tool.engine(sources, setup, papers)
        else:
            reading, used = tool.engine(sources, setup)
        original = {role: job.assets[role] for role in sorted(used)}
        result = reading.dump()
        result["input_sources"] = original
        result["job_revision"] = job.revision
        result["note_sources"] = [role for role in original]
        return job, result, setup, original

    def save_measurement(self, job_key, tool, inputs, revision, title):
        job, result, setup, original = self.measure(job_key, tool, inputs)
        if revision != job.revision:
            raise BenchError("Reload the current job before saving this measurement.")
        name = text(title or result["title"], "Reading title", 90)
        config = setup.dump()
        # Keep the inputs that reproduce this measurement rather than ambient UI state.
        config["options"] = dict(config["options"])
        config["options"]["retained_paper"] = self.current_paper(job)
        return self.store.save_reading(job_key, revision, tool, name, original, config, result)

    def preview(self, job_key, tool_id, payload):
        job = self.store.job(job_key)
        tool = tool_record(tool_id)
        setup, sources, adopted, papers = self._context(job, payload, tool)
        if tool_id == "overlay":
            rgba, _, _ = separations.composite(job, sources, setup, adopted, papers.get("reference"))
            return png_bytes(rgba)
        if tool_id == "plate":
            rgba, _, _ = separations.plate_crop(job, sources, setup, adopted, papers.get("reference"))
            return png_bytes(rgba)
        if tool_id == "filmset":
            return production.film_set_preview(job, sources, setup, adopted, papers.get("reference"))
        if tool_id == "paired":
            return png_bytes(witness.crop_image(sources, setup, adopted))
        if tool_id == "oblique":
            return png_bytes(witness.oblique_preview(sources, setup))
        if tool_id == "sheet":
            plan, _ = press.sheet_plan(sources, setup)
            return sheet_preview(sources["reference"].extract(setup.box), plan.value)
        _, reading, _, used = self.measure(job_key, tool_id, payload)
        role = reading.get("value", {}).get("source_role", "reference")
        use = used.get(role) or used.get("reference") or next(iter(used.values()))
        return native_proof(self.store.source(use), reading)

    def probe(self, job_key, inputs):
        job = self.store.job(job_key)
        opts = Options.parse(inputs)
        action = opts.choice("probe_kind", "source", ("source", "placed", "composite", "sheet"))
        pt = opts.point("point")
        role = opts.choice("role", "reference", tuple(job.assets))
        asset = self.store.get_asset(job.assets[role])
        if action == "source":
            size = opts.integer("window", 0, 0, 12)
            return self.store.source(asset.key).raw_pixel(pt, size)
        if action == "placed":
            adopted = self.current_placements(job)
            affine = Affine.parse(adopted.get(role, job.settings.get("placements", {}).get(role)))
            return register.placed_readback({role: self.store.source(asset.key)}, role, affine, pt)
        if action == "sheet":
            source = self.store.get_asset(job.assets["reference"])
            current = Setup.parse(source.width, source.height, prepared_payload(job, inputs), self.current_scale(job))
            frame = calibration.PhysicalFrame.from_scale(current.scale)
            x, y = frame.sheet(pt)
            original = self.store.source(job.assets["reference"]).raw_pixel(pt)
            return {"sheet_x_mm": scalar(x), "sheet_y_mm": scalar(y), "original": original}
        tool = tool_record("overlay")
        setup, sources, adopted, papers = self._context(job, inputs, tool, load_all=True)
        return separations.paint_probe(job, sources, setup, adopted, papers.get("reference"), pt)

    def verify_wheel_ticket(self, job_key, reading_id):
        job = self.store.job(job_key)
        entry = self.store.reading(job.key, reading_id)
        if entry["tool"] != "wheel":
            raise BenchError("Only a saved pressure wheel ticket can be verified this way.")
        if "proof" not in job.assets:
            raise BenchError("Attach the returned first-piece photo as the Actual proof photo "
                             "before verifying this ticket.")
        proof = self.store.source(job.assets["proof"])
        result = carriage.verify_ticket(job, entry, proof)
        self.store.log_event(job.key, "wheel_verified", {
            "reading": entry["key"], "proof_asset": result["proof_asset"],
            "observed_second_mark_mid_mm": result["observed_second_mark_mid_mm"],
            "difference_mm": result["difference_mm"], "accepted": result["accepted"]})
        return result

    def download(self, job_key, reading_id, kind):
        job = self.store.job(job_key)
        entry = self.store.reading(job.key, reading_id)
        result = entry["data"]
        label = result.get("value", {}).get("source_role", "reference")
        lookup = entry["source_set"]
        key = lookup.get(label) or lookup.get("reference") or next(iter(lookup.values()))
        source = self.store.source(key)
        if kind == "csv":
            return data_csv(result["rows"]), "text/csv", f"{entry['tool']}-readings.csv"
        if kind == "docket":
            return docket_image(source, result), "image/png", f"{entry['tool']}-review.png"
        if kind == "proof":
            return native_proof(source, result), "image/png", f"{entry['tool']}-original-evidence.png"
        if kind == "sheet":
            if entry["tool"] != "sheet":
                raise BenchError("Save a Press sheet reading before downloading its PDF.")
            crop = Box.parse(result["value"].get("crop"), source.width, source.height)
            return sheet_pdf(source.extract(crop), result["value"], entry["title"]), "application/pdf", "press-sheet-actual-size.pdf"
        if kind == "filmset":
            if entry["tool"] != "filmset":
                raise BenchError("Save a Matched film set measurement to export its native originals and physical PDFs.")
            if any(job.assets.get(role) != original for role, original in lookup.items()):
                raise BenchError("The adopted film set refers to earlier original sources.")
            spec = tool_record("filmset")
            setup, sources, adopted, papers = self._context(job, entry["method"], spec, load_all=True)
            payload = production.film_set_archive(job, sources, setup, adopted, papers.get("reference"), result)
            return payload, "application/zip", "matched-film-set.zip"
        if kind == "paired" or kind == "oblique":
            if entry["tool"] != kind:
                raise BenchError("Save the prepared source view before downloading its pixels.")
            if any(job.assets.get(role) != value for role, value in lookup.items()):
                raise BenchError("Open the associated original sources first.")
            return self.preview(job.key, kind, entry["method"]), "image/png", f"{kind}-source.png"
        if kind == "film":
            if entry["tool"] != "plate":
                raise BenchError("Save a Plate film preview before exporting the original-size film.")
            if any(job.assets.get(role) != value for role, value in lookup.items()):
                raise BenchError("Open the original job sources associated with this film first.")
            payload = entry["method"]
            return self.preview(job.key, "plate", payload), "image/png", "plate-film.png"
        raise BenchError("Choose a valid reading download.")
