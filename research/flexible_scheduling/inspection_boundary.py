"""Screen proposed one-sided inspection boundaries against actual observation geometry."""
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from time import perf_counter_ns

import numpy as np

from experiments.flexible_execution.adapters.original_controller import upstream
from experiments.task_attack.records import facts, object_id
from .inspection_surface_support import find_parallel_support, measured_band
from .material_binding import rays
from .native_object_scope import inspection_scene_version


INSTRUCTIONS = (
    "\nContinue using the ordinary action, observations, and report. If the user's task "
    "asks for inspection of a row without listing all objects, you may propose a visible "
    "one-sided physical row boundary in inspection_boundary_proposals. A crop, an "
    "occluded band, a guessed wall beyond the image, or a missing sensor return is not "
    "a visible end. Omit doubtful proposals. Each entry must quote the exact continuous "
    "user text that defines the scope in scope_excerpt. Include side ('left' or 'right' "
    "in the current image), object_id (the same observed printed body identifier in "
    "both frames), anchor_image_id, boundary_image_id (the current image), "
    "anchor_body_box and boundary_body_box (normalized [left,top,right,bottom] of the "
    "complete same body in those frames), and boundary_line (two [x,y] normalized pixels "
    "on the actual visible vertical edge of the row's installation band, top then bottom). "
    "Use an anchor whose body was recorded in an earlier ordinary reply "
    "and whose photo is still attached. Describe only an existing view. This proposal "
    "does not assert completed coverage."
)


@dataclass(frozen=True)
class InspectionView:
    image_id: str
    image_sha256: str
    geometry: dict
    epoch: object
    ros_stamp: float


def _coordinates(values, count):
    return (isinstance(values, (list, tuple)) and len(values) == count
            and all(type(x) in (int, float) and isfinite(x) and 0 <= x <= 1 for x in values))


def _complete_box(box):
    return (_coordinates(box, 4) and .02 <= box[0] < box[2] <= .98
            and .02 <= box[1] < box[3] <= .98 and box[2] - box[0] >= .08)


def _plane_interval(view, box, plane):
    camera = view.geometry["camera"]
    tf = np.asarray(camera["world_T_camera"], dtype=float)
    y = (box[1] + box[3]) * camera["height"] / 2
    xs = [value * camera["width"] for value in (box[0], box[2])]
    directions = rays(camera, [[x, y] for x in xs]) @ tf[:3, :3].T
    origin = tf[:2, 3]
    distance = -plane.signed_distance(origin)
    normal = np.array((plane.nx, plane.ny))
    denominator = directions[:, :2] @ normal
    if distance <= .2 or np.any(denominator <= .15):
        return None
    world = origin + directions[:, :2] * (distance / denominator)[:, None]
    return sorted(world @ np.array((-plane.ny, plane.nx)))


def _same_strip(a, b):
    if a is None or b is None:
        return False
    overlap = min(a[1], b[1]) - max(a[0], b[0])
    span = max(a[1], b[1]) - min(a[0], b[0])
    return span > .1 and overlap / span >= .60


def screen_boundary(task, proposal, views, attached, anchors, current, epoch):
    """Check provenance, shared body footprint and measured interior support.

    The exterior of a proposed endpoint and the continuity of visible free space
    are separate obligations. This check cannot authorize end-of-row closure.
    """
    if not isinstance(proposal, dict):
        return "malformed", {}
    quote, side, body = (proposal.get(k) for k in ("scope_excerpt", "side", "object_id"))
    anchor_id, boundary_id = (proposal.get(k) for k in ("anchor_image_id", "boundary_image_id"))
    if (type(quote) is not str or len(quote.strip()) < 4 or quote not in task or side not in ("left", "right")
            or type(body) is not str or not body.strip() or len(body) > 60):
        return "unsupported_excerpt_or_identity", {}
    if (type(anchor_id) is not str or anchor_id == current or boundary_id != current
            or anchor_id not in views or current not in views):
        return "missing_distinct_source", {}
    a, b = views[anchor_id], views[current]
    if (epoch is None or a.epoch != epoch or b.epoch != epoch
            or any(attached.get(v.image_id) != v.image_sha256 for v in (a, b))):
        return "source_changed_or_unattached", {}
    if a.image_sha256 == b.image_sha256 or a.ros_stamp >= b.ros_stamp:
        return "source_repeated_or_out_of_order", {}
    if anchors.get((anchor_id, body)) != a.image_sha256:
        return "no_prior_body_claim", {}
    anchor_box = proposal.get("anchor_body_box")
    box = proposal.get("boundary_body_box")
    if not _complete_box(anchor_box) or not _complete_box(box):
        return "body_out_of_frame", {}
    line = proposal.get("boundary_line")
    if (not isinstance(line, (list, tuple)) or len(line) != 2
            or not all(_coordinates(point, 2) for point in line)):
        return "edge_geometry_missing", {}
    (x1, y1), (x2, y2) = line
    before, after = sorted((x1, x2))
    if (not .04 <= before <= after <= .96 or y2 - y1 < .25 or after - before > .08
            or not .02 <= y1 < y2 <= .98):
        return "edge_out_of_frame", {}
    if not (after < box[0] if side == "left" else before > box[2]):
        return "edge_not_outside_body", {}

    support = find_parallel_support(a.geometry)
    if support is None:
        return "no_measured_reference_plane", {}
    device, wall = support
    if not _same_strip(_plane_interval(a, anchor_box, device), _plane_interval(b, box, device)):
        return "shared_body_footprint_mismatch", {}
    band = measured_band(b.geometry, wall)
    columns = len(band)
    lo, hi = (after, box[0]) if side == "left" else (box[2], before)
    interior = [band[i] for i in range(columns) if lo <= (i + .5) / columns <= hi]
    beyond = [band[i] for i in range(columns) if
              ((i + 1) / columns < before if side == "left" else i / columns > after)]
    if beyond.count("background_samples") >= 2:
        return "measured_wall_continues_beyond_edge", {}
    if interior.count("background_samples") < 2 or "foreground_samples" in interior:
        return "interior_strip_unsupported", {}
    return "geometry_compatible_unverified", dict(side=side, object_id=body, anchor_image_id=anchor_id,
        boundary_image_id=current, boundary_image_sha256=b.image_sha256,
        interior_background_columns=interior.count("background_samples"),
        exterior_observed_columns=sum(value != "unobserved" for value in beyond),
        scope_verified=False, identity_verified=False, exterior_confirmed=False)


class NativeInspectionBoundary:
    """Screen model proposals during ordinary control with no second reasoning call."""

    def __init__(self, backend):
        self.backend = backend
        self.views = {}
        self.anchors = {}
        self.capture = None
        self.instructions = upstream().SYSTEM + INSTRUCTIONS

    def observe(self):
        first = self.live_epoch()
        observation, geometry = self.backend.observe()
        last = self.live_epoch()
        self.capture = None
        stamp = observation.get("ros_stamp")
        camera = (geometry or {}).get("camera") or {}
        if (first is not None and first == last and type(stamp) in (float, int)
                and isfinite(stamp) and stamp > 0 and stamp == camera.get("ros_stamp")):
            self.capture = geometry, last, stamp
        return observation, geometry

    def live_epoch(self):
        if callable(getattr(self.backend, "evidence_scene_epoch", None)):
            return inspection_scene_version(self.backend)
        return None

    def decide(self, model, payload, images, *, execute, trace, step, image_sha256):
        current = payload["current_image_id"]
        ids = [item["image_id"] for item in payload["recent_images"]] + [current]
        attached = {key: sha256(image["data"]).hexdigest() for key, image in zip(ids, images)}
        before = self.live_epoch()
        if (self.capture is not None and self.capture[0] is payload["geometry"] and self.capture[1] == before
                and len(ids) == len(images) and attached.get(current) == image_sha256):
            self.views[current] = InspectionView(current, image_sha256, payload["geometry"], before, self.capture[2])
        self.views = {key: self.views[key] for key in ids if key in self.views}
        self.anchors = {pair: value for pair, value in self.anchors.items() if pair[0] in self.views}
        history = [dict(image_id=image, object_id=body, status="prior_model_claim") for image, body in self.anchors
                   if image in ids[:-1] and self.views[image].epoch == before]
        request = {**payload, "inspection_boundary_observation": {"body_sources": history}}
        interval = trace.measure("model_request", step, image_id=current, image_sha256=image_sha256) if trace else nullcontext()
        with interval:
            decision = model.request(self.instructions, request, images)
        proposals = decision.get("inspection_boundary_proposals") if isinstance(decision, dict) else None
        epoch = self.live_epoch()
        if isinstance(proposals, list) and len(proposals) <= 2:
            for candidate in proposals:
                started = perf_counter_ns()
                try:
                    label, evidence = screen_boundary(payload["authorized_task"], candidate, self.views, attached,
                                                      self.anchors, current, epoch)
                except (KeyError, TypeError, ValueError, IndexError):
                    label, evidence = "unsupported_calibration", {}
                if trace:
                    trace.event("inspection_boundary_screened", step, result=label,
                        verification_ns=perf_counter_ns() - started, **evidence)
        rows = decision.get("records") if isinstance(decision, dict) else None
        if epoch is not None and epoch == before and current in self.views and isinstance(rows, list):
            for row in rows:
                body = object_id(row)
                if (type(body) is str and body.strip() and row.get("evidence_image_id") == current
                        and any(value is not None for value in facts(row).values())):
                    self.anchors[(current, body)] = image_sha256
        return decision, None
