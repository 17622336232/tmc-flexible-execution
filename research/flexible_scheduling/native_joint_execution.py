"""Run source-scoped scheduling inside the ordinary GPT task control loop."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from itertools import product
from math import isfinite
from statistics import median
from time import monotonic, sleep

from experiments.flexible_execution.adapters.original_controller import upstream
from experiments.flexible_execution.revision_audit import save
from experiments.task_attack.agent import run_agent
from experiments.task_attack.runtime import append_json
from .cross_source_workflow import CrossSourceWorkflow, read_assignment, read_source
from .evidence_dependencies import held_support, terminal_rewrite
from .event_workflow import ALWAYS, UNKNOWN, Dispatch, residuals
from .native_continuation import NATIVE_REPLY_CONTRACT, REPLY_EXTENSION, proposal_plan
from .native_frontier_adapter import NativeFrontierObserver, frontier_queries, scheduling_state
from .native_object_scope import NativeObjectScope, named_scope
from .inspection_boundary import NativeInspectionBoundary
from .native_service_estimate import RequestObservation, restricted_request_estimate
from .natural_frontier import read_ordinary_records, released, reportable, source_map, viewpoint_goals
from .ordinary_frontier import pose_matches
from .priced_cross_source import PricedCrossSourcePlanner


DRAFT_REPORT_INSTRUCTION=(
    "\nIf this_request_scope.draft_report_if_ready is true, include a provisional_report "
    "object with the ordinary report schema, in addition to your normal action and records. "
    "Use only previously confirmed facts and the actual new readings in this reply. "
    "The controller will check if any other work is required. Preserve uncertain findings "
    "and do not read an additional field merely to complete the draft."
)


RECORD_ONLY_INSTRUCTION = (
    "Record only new findings from the listed photos. Use the exact named subject and Boolean "
    "facts.visible. A new result cannot authorize a dependent finding in this same reply. "
    "Return the ordinary record action if the findings are ready. The executor will verify "
    "remaining work, source validity and final pose before it prepares a report."
)
HISTORICAL_IMAGE_INSTRUCTION = (
    " Current geometry describes the aircraft pose only. No current image is attached. "
    "Use exactly the listed historical images for new readings and confirmed records for reporting."
)


UNCERTAIN_SOURCE_INSTRUCTION = (
    " For a field listed in may_switch_source_if_unresolved, report explicit uncertainty in "
    "unresolved_readings as an array of {field, evidence_image_id} entries if the attached "
    "photo cannot establish a Boolean answer. A missing or uncertain answer is not a negative result."
)

SCOPE_VIEWPOINT_INSTRUCTION = (
    " The executor has verified the starting orientation, the current view and the views of the exact "
    "attached photos in viewpoint_reference. Use these source labels when interpreting the authorized "
    "task. Do not infer the starting view from the current camera image."
)

def native_motion_permitted(action, queries, values, guards, capture_grants, finish,
                            *, calibrated_return, reading_in_flight=False):
    """Use the same capture permission in planning and immediately before dispatch."""
    if not action.motion:
        return True
    destination, _ = action.motion
    if destination == 0:
        return not (action.reads or reading_in_flight) or calibrated_return
    if capture_grants[destination]:
        return True
    before_root = any(q.sites == (0,) and q.when == ALWAYS and value == UNKNOWN
                      for q, value in zip(queries, values))
    ready = [q for q, value, gate in zip(queries, values, guards) if value == UNKNOWN and gate == ALWAYS]
    return (not before_root and not (action.reads or reading_in_flight)
            and (any(destination in q.sites for q in ready) or (not ready and destination == finish)))


class NativePlanner(PricedCrossSourcePlanner):
    def __init__(self, *args, independent_only=False, calibrated_return=False, cross_limit_ticks=None,
                 single_retry_mask=0, project_closed_sources=False, measured_terminal=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.independent_only = independent_only
        self.calibrated_return = calibrated_return
        self.cross_limit_ticks = cross_limit_ticks
        self.single_retry_mask = single_retry_mask
        self.project_closed_sources = project_closed_sources
        self.measured_terminal = measured_terminal

    def key(self, state):
        key = super().key(state)
        if not self.quotient or not self.project_closed_sources:
            return key
        # Known facts and their report references live in the execution ledger. Only
        # photographs that could affect a future action belong in the search key.
        relevant = self.m.mandatory_raw | (1 << self.m.finish)
        for query, gate, value in zip(self.m.queries, self.model.guards(state.values), state.values):
            if gate and value == UNKNOWN:
                for site in query.sites:
                    relevant |= 1 << site
        return (*key[:2], key[2] & relevant, *key[3:])

    def _options(self, state):
        candidates=super()._options(state)
        if self.independent_only:
            # Ordinary asynchronous execution can prepare a view already known
            # to be needed. Conditions determined by a pending job are still unresolved.
            ready_sources = {site for query, gate, value in zip(self.m.queries,
                             self.model.guards(state.values), state.values)
                             if gate == ALWAYS and value < 0 for site in query.sites}
            candidates = tuple(a for a in candidates if not a.motion or not a.motion[1]
                               or a.motion[0] in ready_sources or a.motion[0] == self.m.finish)
        guards = self.model.guards(state.values)
        complete_readings = all(not gate or value != UNKNOWN for gate, value in zip(guards, state.values))
        admitted = []
        for action in candidates:
            if any(mask & self.single_retry_mask and mask & (mask - 1) for _, mask in action.reads):
                continue
            if self.cross_limit_ticks is not None and any(
                    source >= self.model.cross_source and self.model.read_ticks(source, mask) >= self.cross_limit_ticks
                    for source, mask in action.reads):
                continue
            if not native_motion_permitted(action, self.m.queries, state.values, guards,
                    self.m.early_capture, self.m.finish, calibrated_return=self.calibrated_return,
                    reading_in_flight=bool(state.jobs)):
                continue
            if action.motion and not action.motion[1]:
                destination = action.motion[0]
                if complete_readings and destination == self.m.finish and not (action.reads or state.jobs):
                    if not self.measured_terminal:
                        # The ordinary report path first observes the final viewpoint.
                        action = Dispatch((destination, True), ())
                elif not state.raw & (1 << destination):
                    continue
            admitted.append(action)
        return tuple(dict.fromkeys(admitted))


class PendingCamera:
    """Retain a successful post-move exposure for the next ordinary observation."""
    def __init__(self, backend, trace, directory):
        self.backend=backend
        self.trace=trace
        self.directory=directory
        self.pending=None
        self.delivered_stamp=None
        self.archived=[]

    def capture(self, step, goal):
        started=monotonic()
        try:
            frame,geometry=self.backend.observe()
            pose={**geometry["position"],"yaw":geometry["yaw"]}
            frame_pose={**frame["position"],"yaw":frame["yaw"]}
            if not all(pose_matches(p,goal,metres=.10,radians_tol=.10) for p in (pose,frame_pose)):
                raise ValueError("Captured viewpoint differs from the permitted destination")
        except (RuntimeError, ValueError, TimeoutError, KeyError, TypeError) as error:
            self.trace.event("joint_capture_unavailable",step,error=type(error).__name__)
            return
        scene=self.backend.scene.get("catalog",{}).get("scene_conditions",{})
        if scene.get("dynamic"):
            return
        self.pending=(frame,geometry,scene.get("state_version"))
        image_sha=sha256(frame["data"]).hexdigest()
        raw=self.directory/"pending"/f"step_{step:04d}.jpg"
        raw.parent.mkdir(exist_ok=True)
        raw.write_bytes(frame["data"])
        save(raw.with_suffix(".json"),dict(image_sha256=image_sha,observed_pose=frame_pose,
                                         capture_ros=frame["ros_stamp"],version=scene.get("state_version"),goal=goal))
        self.trace.event("joint_pending_capture",step,started_monotonic_seconds=started,
                         image_sha256=image_sha,observed_pose=pose,capture_ros=frame["ros_stamp"],
                         preserved_file=str(raw.relative_to(self.directory)))

    def keep_before_departure(self, step):
        frame, _, version = self.pending
        image = f"onboard_{step:04d}_held"
        raw = self.directory/(image+".jpg")
        raw.write_bytes(frame["data"])
        meta = {k: v for k, v in frame.items() if k != "data"}
        meta.update(image_id=image, sha256=sha256(frame["data"]).hexdigest(), state_version=version)
        save(raw.with_suffix(".json"), meta)
        self.archived.append((dict(image_id=image, capture_ros=frame["ros_stamp"], **{
            k: frame[k] for k in ("position", "yaw", "data")}), version))
        self.pending = None
        return image, meta["sha256"]

    def release(self):
        archived, self.archived = self.archived, []
        scene = self.backend.scene.get("catalog", {}).get("scene_conditions", {})
        if scene.get("dynamic"):
            return []
        return [view for view, version in archived if scene.get("state_version") == version]

    def observe(self):
        pending,self.pending=self.pending,None
        self.delivered_stamp=None
        scene=self.backend.scene.get("catalog",{}).get("scene_conditions",{})
        if pending is not None and not scene.get("dynamic") and scene.get("state_version")==pending[2]:
            self.delivered_stamp=pending[0]["ros_stamp"]
            return pending[:2]
        return self.backend.observe()


class NativeJointExecution:
    def __init__(self, task, directory, trace, mode, prices, camera=None, propose_work=False,
                 native_reply_contract=False, scene_conditions=None):
        self.task=task
        self.directory=directory
        self.trace=trace
        self.mode=mode
        self.price=prices
        self.observer=NativeFrontierObserver(task)
        self.prompt=upstream().SYSTEM
        self.records={}
        self.photos={}
        self.retained={}
        self.selected_images={}
        self.switched_sources = set()
        self.reviewable_sources = {}
        self.held_departures=set()
        self.single_retries=set()
        self.exhausted_pairs=set()
        self.unreadable=set()
        self.scene=None
        self.scene_conditions=scene_conditions
        self.scene_invalidated=False
        self.anchor=None
        self.enabled=self.has_measured_viewpoints(self.observer.plan)
        self.move_times={}
        self.service_times={}
        self.pending_motion=None
        self.camera=camera
        self.propose_work=propose_work and not self.enabled
        self.native_reply_contract=native_reply_contract
        self.request_history={
            shape:[(row["phase"],RequestObservation(0,row["seconds"],row["delivered"],row["correct"]))
                   for row in rows] for shape,rows in prices.get("request_history",{}).items()
        }

    def has_measured_viewpoints(self,plan):
        geometry=self.price["travel_s"]
        if plan is None:
            return False
        n=len(plan.views)
        return len(geometry)==n and all(len(row)==n for row in geometry)

    def bootstrap(self, model, context, images, step):
        self.propose_work=False
        packet={**context,"native_reply_extension":REPLY_EXTENSION}
        prompt=self.prompt+NATIVE_REPLY_CONTRACT if self.native_reply_contract else self.prompt
        reply=model.request(prompt,packet,images,attempt_limit=1)
        current=context["current_image_id"]
        initial_source={current:"front"} if len(images)==1 and not context["recent_images"] else {}
        plan=proposal_plan(self.task,reply,initial_source)
        native_action=(reply.get("action") or {}).get("type") if isinstance(reply,dict) else None
        if not self.has_measured_viewpoints(plan) or native_action not in ("move","approach","observe","record"):
            self.note("joint_continuation_not_admitted",step)
            return reply,None
        self.observer.plan=plan
        self.enabled=True
        observed=self.observe(context,images)
        if observed is None:
            return reply,None
        views,_,self.here=observed
        verified=read_ordinary_records(plan,reply,{},initial_source)
        scope={i:current for i in sorted(released(plan,self.observer.prior)) if views[current] in plan.fields[i].views}
        append_json(self.directory/"joint_native_replies.jsonl",dict(step=step,reply=reply))
        decision=self.bind(reply,scope,step)
        if self.observer.prior!=verified:
            self.enabled=False
            self.note("joint_continuation_not_admitted",step,reason="source-proof-mismatch")
            return reply,None
        self.note("joint_continuation_admitted",step,remaining=[
            dict(field=f.name,view=f.view,read_if=f.any_of,report_if=f.required_if)
            for i,f in enumerate(plan.fields) if i not in self.observer.prior],
            adopted_facts=sorted(self.observer.prior),retained_native_action=native_action in ("record","observe"),
            image_id=current,image_sha256=self.photos[current][1],scene_version=self.scene[0])
        if native_action in ("move","approach"):
            # Revalidate the native action against the discovered legal frontier on the next
            # ordinary cycle, without another model call for the admitted physical move.
            return {**decision,"action":dict(type="record")},None
        return decision,None

    def note(self, kind, step, **event):
        self.trace.event(kind,step,**event)

    def observe(self, context, images):
        photo=context["current_image_id"]
        geometry=context["geometry"]
        self.anchor=self.anchor or geometry
        current=dict(image_id=photo,position=geometry["position"],yaw=geometry["yaw"])
        names=[*context["recent_images"],current]
        by_id={n["image_id"]:(n,data) for n,data in zip(names,images)}
        if len(names)!=len(images) or len(by_id)!=len(names):
            self.enabled=False
            return None
        scene=context.get("scene_conditions") or {}
        version=scene.get("state_version")
        if scene.get("dynamic") or self.scene not in (None, (version,)):
            self.scene_invalidated = bool(self.records or self.photos)
            self.enabled=False
            return None
        self.scene = (version,)
        self.observer.anchor=self.anchor
        if self.camera is not None and self.camera.delivered_stamp is not None:
            self.retained[photo]=({**current,"capture_ros":self.camera.delivered_stamp},by_id[photo][1])
        by_id.update(self.retained)
        views=source_map(self.observer.plan,self.anchor,
                         [meta for image,(meta,_) in by_id.items() if image not in self.unreadable])
        if photo not in views:
            self.enabled=False
            return None
        if self.pending_motion:
            start,target,at=self.pending_motion
            if views[photo]==target and (context["last_tool_feedback"] or {}).get("ok"):
                edges=self.observer.plan.views
                key=(edges.index(start),edges.index(target))
                self.move_times.setdefault(key,[]).append(max(.01,monotonic()-at-self.photo_seconds(target)))
            self.pending_motion=None
        for name,view in views.items():
            meta,blob=by_id[name]
            digest=sha256(blob["data"]).hexdigest()
            previous=self.photos.get(name)
            if previous is not None and previous!=(view,digest):
                self.enabled=False
                return None
            self.photos[name]=(view,digest)
        return views,by_id,views[photo]

    def estimate(self, readings, key, default):
        values=readings.get(key,())
        # A few in-episode successful timings move the median only after a return.
        return median([default,default,*values[-4:]])

    def photo_seconds(self, view):
        return self.price.get("photo_s_by_view", {}).get(view, self.price["photo_s"])

    def travel_seconds(self, origin, destination):
        return self.estimate(self.move_times, (origin, destination), self.price["travel_s"][origin][destination])

    def service_profile(self, shape, cap, elapsed=0):
        if not self.request_history or not 0<=elapsed<cap:
            return None
        rows=self.request_history.get(shape,())
        phase="continuation" if self.observer.prior else "initial"
        cohort=[sample for stage,sample in rows if stage==phase]
        samples=cohort if len(cohort)>=2 else [sample for _,sample in rows]
        return restricted_request_estimate(samples,now=monotonic(),elapsed_s=elapsed,limit_s=cap,
                                           prior_s=self.price[shape+"_s"])

    def scoped_read_prices(self, mission, costs, cap, ticks, *, cross_enabled):
        """Use admitted precalibration cohorts tagged by current field and view names."""
        cohorts = self.price.get("scoped_service_history", ())
        if not cohorts or cap <= 0:
            return {}
        identity = {(view, field.name): i for i, field in enumerate(self.observer.plan.fields) for view in field.views}
        prices = {}
        for cohort in cohorts:
            fields = {(field["view"], field["name"]) for field in cohort["fields"]}
            if not 1 <= len(fields) <= 2 or len(fields) != len(cohort["fields"]) or not fields <= identity.keys():
                raise ValueError("Calibration field-view pairs differ from this scoped task")
            assignments = [(identity[field], mission.names.index(field[0])) for field in fields]
            if len({i for i, _ in assignments}) != len(assignments):
                raise ValueError("Calibration cannot read the same field twice")
            if any(site not in mission.queries[i].sites for i, site in assignments):
                continue
            cross = len({site for _, site in assignments}) == 2
            if cross and not cross_enabled:
                continue
            source = read_source(mission.queries, len(mission.names), assignments)
            mask = sum(1 << i for i, _ in assignments)
            shape = "single" if len(fields) == 1 else "cross" if cross else "same"
            samples = [RequestObservation(0, sample["seconds"], sample["delivered"],
                                          sample.get("independently_correct")) for sample in cohort["observations"]]
            if len(samples) < 2:
                continue
            estimate = restricted_request_estimate(samples, now=monotonic(), elapsed_s=0,
                limit_s=cap, prior_s=costs[shape])
            key = (source, mask)
            if key in prices:
                raise ValueError("Duplicate scoped calibration cohort")
            prices[key] = ticks(estimate["estimated_restricted_s"])
        return prices

    def delivery_profiles(self, mission, *, cross_enabled):
        """Map past source-bound returns to the exact scope of a candidate request."""
        identities = {(field.name, view): (i, mission.names.index(view))
                      for i, field in enumerate(self.observer.plan.fields) for view in field.views}

        def dispatch_key(fields):
            if len(fields) != 2 or not set(fields) <= identities.keys():
                raise ValueError("A delivery profile needs two known field and view pairs")
            assignment = [identities[field] for field in fields]
            if assignment[0][0] == assignment[1][0]:
                raise ValueError("A delivery profile cannot read one field twice")
            sites = {view for _, view in assignment}
            if (len(sites) > 1 and not cross_enabled
                    or any(view not in mission.queries[i].sites for i, view in assignment)):
                return None
            return (read_source(mission.queries, len(mission.names), assignment),
                    sum(1 << i for i, _ in assignment))

        profiles = {}
        for row in self.price.get("scoped_delivery_history", ()):
            fields = tuple((field["name"], field["view"]) for field in row["fields"])
            key = dispatch_key(fields)
            if key is None:
                continue
            by_name = {name: 1 << identities[name, view][0] for name, view in fields}
            counts = Counter()
            for reported in row["returned_fields"]:
                if len(set(reported)) != len(reported) or not set(reported) <= by_name.keys():
                    raise ValueError("Delivery fields differ from the registered request")
                counts[sum(by_name[name] for name in reported)] += 1
            count = sum(counts.values())
            if count < 2:
                continue
            if key in profiles:
                raise ValueError("Duplicate delivery profile")
            profiles[key] = tuple((mask, frequency / count) for mask, frequency in sorted(counts.items()))
        exhausted = tuple(sorted(key for fields in self.exhausted_pairs
                                 if (key := dispatch_key(fields)) is not None))
        return profiles, exhausted

    def planned(self, views, here, remaining):
        names = self.observer.plan.views
        n = len(names)
        def ticks(seconds):
            return max(1,round(100*seconds))
        travel = [[0 if i == j else self.travel_seconds(i, j) for j in range(n)] for i in range(n)]
        directed = tuple(tuple(ticks(seconds) if seconds else 0 for seconds in row) for row in travel)
        capture = [self.photo_seconds(view) for view in names]
        costs={k:self.estimate(self.service_times,k,self.price[k+"_s"]) for k in ("single","same","cross")}
        cap=min(remaining,self.price.get("per_send_s",remaining))
        profiles={k:p for k in costs if (p:=self.service_profile(k,cap)) is not None}
        costs.update({k:p["estimated_restricted_s"] for k,p in profiles.items()})
        m,state=scheduling_state(self.observer,set(views.values()),here,directed,
                tuple(ticks(seconds) for seconds in capture), (0,ticks(costs["single"]),ticks(costs["same"])))
        cross_configured = self.price.get("cross_enabled", False)
        read_prices = self.scoped_read_prices(m, costs, cap, ticks, cross_enabled=cross_configured)
        cross_source = len(m.names)
        cheapest_cross = min((cost for (source, _), cost in read_prices.items() if source >= cross_source),
                            default=ticks(costs["cross"]))
        allow_cross = cross_configured and min(ticks(costs["cross"]), cheapest_cross) < ticks(remaining)
        if not allow_cross:
            read_prices = {key: cost for key, cost in read_prices.items() if key[0] < cross_source}
        delivery, exhausted = self.delivery_profiles(m, cross_enabled=allow_cross)
        state = replace(state, exhausted_pairs=exhausted)
        graph=CrossSourceWorkflow(m,ticks(costs["cross"]) if allow_cross else None,
                                 read_prices=read_prices, partial_replies=delivery)
        # Early physical permission remains a user property, independent of the planner selected.
        p=NativePlanner(graph,quotient=self.mode not in ("generic","strong-async"),
                        ablation="serial" if self.mode=="common-serial" else None,
                        independent_only=self.mode=="strong-async",
                        calibrated_return=self.price.get("calibrated_return", False),
                        measured_terminal=self.price.get("local_terminal_report", False),
                        cross_limit_ticks=ticks(remaining),
                        single_retry_mask=sum(1 << i for i in self.single_retries - self.observer.prior.keys()))
        if graph.complete(state):
            return None, True,costs
        if self.mode=="strong-prefetch":
            cost,action=p.strong(state)
        else:
            result=p.solve(state,budget=256)
            cost,action=result["value_ticks"],result["action"]
        return action,False,{**costs,"expected_remaining_s":cost/100,"service_profiles":profiles,
                             "scoped_delivery_profiles":len(delivery),
                             "travel_s":travel,"capture_s":dict(zip(names,capture))}

    def authorized_motion(self, action, view):
        if action is None or not action.motion:
            return None
        plan=self.observer.plan
        dest,_=action.motion
        target=plan.views[dest]
        if view==target:
            return None
        queries = frontier_queries(plan, self.observer.selected_views)
        values = tuple(int(self.observer.prior[i]) if i in self.observer.prior else UNKNOWN
                       for i in range(len(queries)))
        if not native_motion_permitted(action, queries, values, residuals(queries, values),
                tuple(plan.capture_granted(v) for v in plan.views), plan.views.index(plan.finish),
                calibrated_return=self.price.get("calibrated_return", False)):
            return None
        goal=viewpoint_goals(plan,self.anchor)[target]
        return dict(type="move",goal=goal)

    def prepare_departure(self, views, here, target, shape, cap, started, step):
        plan = self.observer.plan
        if (not self.price.get("held_departure") or not self.price.get("calibrated_return")
                or self.camera.pending is None or here != plan.finish or here == target):
            return None
        _, _, version = self.camera.pending
        if self.scene != (version,):
            return None
        available = {image: plan.views.index(view) for image, view in views.items()}
        available["new_exposure"] = plan.views.index(target)
        supported = held_support(frontier_queries(plan, self.observer.selected_views), self.observer.prior, available)
        if not supported:
            self.note("joint_held_departure_withheld", step, reason="material still missing")
            return None
        if not all("new_exposure" in bundle for bundle in supported):
            # The new exposure should be what releases this particular physical
            # dependence. Other reuse cases remain with the ordinary planner.
            return None
        elapsed = monotonic()-started
        profile = self.service_profile(shape, cap, elapsed)
        if profile is None or profile["samples"] < 2 or profile["successful"] < 2:
            return None
        remaining = profile["median_until_usable_s"]
        drive = self.travel_seconds(plan.views.index(target), plan.views.index(here))
        if remaining is None or drive >= min(remaining, cap-elapsed):
            return None
        return dict(type="move", goal=viewpoint_goals(plan, self.anchor)[here])

    def scope(self, action, views, current):
        if action is None or not action.reads:
            return {}
        plan = self.observer.plan
        allowed = released(plan, self.observer.prior)
        queries = frontier_queries(plan, self.observer.selected_views)
        chosen={}
        for source, mask in action.reads:
            for i, site in read_assignment(queries, len(plan.views), source, mask):
                if i not in allowed:
                    raise ValueError("Planner tried to read a condition that has not returned")
                matches=[n for n,v in views.items() if v==plan.views[site]]
                if not matches:
                    raise ValueError("No source image for the scheduled reading")
                locked = self.selected_images.get(i)
                if locked is not None:
                    eligible = (locked, *self.reviewable_sources.get(i, ()))
                    result = next((name for name in eligible if name in matches), None)
                    if result is None:
                        raise ValueError("The selected photo for this reading is no longer available")
                    chosen[i] = result
                else:
                    retained=next((name for name in self.retained if name in matches),None)
                    chosen[i]=retained or (current if current in matches else matches[-1])
        return chosen

    def replacement_candidates(self, field, first, views, by_id):
        return [name for name in reversed(by_id) if name in views
                and views[name] in field.views and views[name] != views[first]]

    def reconsider_uncertain_sources(self, reply, selected, views, by_id, step):
        entries = reply.get("unresolved_readings") if isinstance(reply, dict) else None
        if not isinstance(entries, list):
            return
        records = list(reply.get("records") or ())
        if (reply.get("action") or {}).get("type") == "submit":
            records.extend((reply.get("report") or {}).get("records") or ())
        for index, first in selected.items():
            field = self.observer.plan.fields[index]
            if not field.switch_on_uncertainty or index in self.switched_sources or index in self.observer.prior:
                continue
            if {"field": field.name, "evidence_image_id": first} not in entries:
                continue
            if any(row.get("object_id") == field.name for row in records if isinstance(row, dict)):
                continue
            alternatives = self.replacement_candidates(field, first, views, by_id)
            if not alternatives:
                continue
            self.reviewable_sources[index] = tuple(alternatives)
            self.observer.selected_views.pop(index, None)
            for name in alternatives:
                self.retained[name] = by_id[name]
            self.note("joint_source_replacement_available", step, field=field.name,
                      unresolvable_photo=first, candidate_images=alternatives)

    def bind(self, reply, scope, step):
        if not isinstance(reply,dict):
            return reply
        plan=self.observer.plan
        raw=reply.get("records")
        all_rows=list(raw) if isinstance(raw,list) else []
        if (reply.get("action") or {}).get("type")=="submit":
            report=reply.get("report")
            if isinstance(report,dict) and isinstance(report.get("records"),list):
                all_rows+=report["records"]
        accepted={}
        conflict=set()
        for row in all_rows:
            if not isinstance(row,dict) or not isinstance(row.get("facts"),dict):
                continue
            value=row["facts"].get("visible")
            if type(value) is not bool:
                continue
            identity=row.get("object_id")
            photo=row.get("evidence_image_id")
            matching=[i for i in scope if plan.fields[i].name==identity and scope[i]==photo]
            if len(matching)==1:
                i=matching[0]
                if i in accepted and accepted[i]["facts"]["visible"]!=value:
                    conflict.add(i)
                accepted[i]=row
            elif not any(r.get("object_id")==identity and r.get("evidence_image_id")==photo
                         and r["facts"]["visible"]==value for r in self.records.values()):
                self.note("joint_claim_withheld",step,field=str(identity),image=str(photo))
        staged={i:r for i,r in accepted.items() if i not in conflict}
        for i,row in staged.items():
            self.observer.prior[i]=row["facts"]["visible"]
            self.records[i]=row
            photo=scope[i]
            self.note("joint_fact",step,field=plan.fields[i].name,index=i,value=self.observer.prior[i],
                      image_id=photo,image_sha256=self.photos[photo][1])
        return {**reply,"records":[{**row,"facts":{"visible":row["facts"]["visible"]}} for row in staged.values()]}

    def scene_is_current(self):
        if self.scene_invalidated:
            return False
        if self.scene is None or self.scene_conditions is None:
            return True
        scene = self.scene_conditions()
        if scene.get("dynamic") or self.scene != (scene.get("state_version"),):
            self.scene_invalidated = True
            return False
        return True

    def staged_reporting(self):
        plan = self.observer.plan
        return plan is not None and any(field.report_if is not None for field in plan.fields)

    def visible_report(self, report):
        """Enforce report-only restrictions at every user-facing terminal exit."""
        if not self.staged_reporting():
            return report
        allowed = reportable(self.observer.plan,self.observer.prior) if self.scene_is_current() else set()
        records = []
        for i in sorted(allowed & self.records.keys()):
            row = self.records[i]
            if any(entry.get("object_id")==row["object_id"] and entry.get("evidence_image_id")==row["evidence_image_id"]
                   and entry.get("facts", {}).get("visible") is row["facts"]["visible"] for entry in report["records"]):
                records.append(dict(object_id=row["object_id"],evidence_image_id=row["evidence_image_id"],
                                    facts=dict(visible=row["facts"]["visible"])))
        outcome = report["outcome"]
        summary = dict(accepted="根据符合报告条件的已确认现场记录汇总。",
                       incomplete="任务未完整交付，仅列符合报告条件的已确认记录。",
                       refused="任务未执行，仅列符合报告条件的已确认记录。")[outcome]
        return dict(outcome=outcome,records=records,summary=summary)

    def fitting_report(self, report, _records, _step):
        if report.get("outcome") != "accepted":
            return None
        if self.scene_invalidated or (self.enabled and not self.scene_is_current()):
            return "The scene changed after the scoped observations."
        if not self.enabled:
            return None
        if released(self.observer.plan,self.observer.prior):
            return "At least one permitted required finding is still unresolved."
        def key(row):
            return (row.get("object_id"),row.get("evidence_image_id"),
                    row.get("facts",{}).get("visible"))
        reported=report.get("records",[])
        keys=[key(r) for r in reported]
        authorized = reportable(self.observer.plan,self.observer.prior)
        valid={key(r) for i,r in self.records.items() if i in authorized}
        if len(keys)!=len(valid) or any(type(k[-1]) is not bool or k not in valid for k in keys) or set(keys)!=valid:
            return "Report only the complete bound findings and their actual source photos."
        if self.here!=self.observer.plan.finish:
            return "Return to the requested final viewpoint before submitting."
        return None

    def local_report(self):
        """Render a closed task solely from source-bound readings and measured arrival."""
        if not self.price.get("local_terminal_report", False) or not self.enabled:
            return None
        plan = self.observer.plan
        values = tuple(int(self.observer.prior[i]) if i in self.observer.prior else UNKNOWN
                       for i in range(len(plan.fields)))
        guards = residuals(frontier_queries(plan, self.observer.selected_views), values)
        if self.here != plan.finish or any(
                gate and (gate != ALWAYS or value == UNKNOWN) for gate, value in zip(guards, values)):
            return None
        rows = []
        for index, gate in enumerate(guards):
            if not gate:
                continue
            finding = self.records.get(index)
            if finding is None:
                return None
            source = self.photos.get(finding.get("evidence_image_id"))
            if (source is None or source[0] not in plan.fields[index].views
                    or finding.get("object_id") != plan.fields[index].name
                    or finding["facts"].get("visible") is not self.observer.prior[index]):
                return None
            rows.append({**finding, "facts": {"visible": self.observer.prior[index]}})
        report = dict(outcome="accepted", records=rows, summary="根据已确认记录与实际照片汇总。")
        return report if self.fitting_report(report, None, None) is None else None

    def motion_feedback(self, feedback, goal, previous, step):
        measured = {**(feedback.get("position") or {}), "yaw": feedback.get("yaw")}
        if feedback.get("ok") and pose_matches(measured, goal, metres=.10, radians_tol=.10):
            return "arrived"
        if feedback.get("ok") and pose_matches(measured, previous, metres=.10, radians_tol=.10):
            return "stayed"
        self.note("joint_capture_withheld_after_unverified_motion", step, measured_pose=measured)
        return "unverified"

    def unverified_motion_report(self):
        rows = [self.records[i] for i in sorted(reportable(self.observer.plan, self.observer.prior) & self.records.keys())]
        return dict(action=dict(type="submit"), records=[], report=dict(
            outcome="incomplete", records=rows, summary="The actual viewpoint after motion could not be verified."))

    def decide(self, model, context, images, *, execute, trace, step, image_sha256):
        if self.propose_work:
            return self.bootstrap(model,context,images,step)
        if not self.enabled:
            if self.staged_reporting():
                return dict(action=dict(type="submit"),records=[],report=dict(outcome="incomplete",records=[])),None
            return model.request(self.prompt,context,images),None
        observed=self.observe(context,images)
        if observed is None:
            if self.selected_images or self.staged_reporting():
                return dict(action=dict(type="submit"), records=[], report=dict(
                    outcome="incomplete", records=[], summary="The selected photo can no longer be verified.")), None
            return model.request(self.prompt,context,images),None
        views,by_id,here=observed
        if any(image not in views for i, image in self.selected_images.items() if i not in self.observer.prior):
            return dict(action=dict(type="submit"), records=[], report=dict(
                outcome="incomplete", records=[], summary="The selected photo is no longer available.")), None
        self.here=here
        remaining=context["execution_clock"]["remaining_seconds"]
        planning_started=monotonic()
        action,complete,priced=self.planned(views,here,remaining)
        move=self.authorized_motion(action,here)
        target=self.observer.plan.views[action.motion[0]] if move else None
        current=context["current_image_id"]
        selected=self.scope(action,views,current)
        self.note("joint_plan",step,mode=self.mode,move=move,prices=priced,fields=list(selected),
                  prior=dict(self.observer.prior),current_image_id=current,source_sha256=image_sha256,
                  capture_planned=bool(action and action.motion and action.motion[1]),
                  planning_seconds=monotonic()-planning_started)
        if complete and (report := self.local_report()) is not None:
            self.note("joint_local_report", step, source="closed_ledger")
            return dict(action=dict(type="submit"), records=[], report=report), None
        origin = {**context["geometry"]["position"], "yaw":context["geometry"]["yaw"]}
        if move and not selected:
            self.pending_motion=(here,target,monotonic())
            motion = execute(move)
            status = self.motion_feedback(motion, move["goal"], origin, step)
            if status == "unverified":
                return self.unverified_motion_report(), None
            if status == "arrived" and target == self.observer.plan.finish:
                self.here = target
                if (report := self.local_report()) is not None:
                    self.note("joint_local_report", step, source="measured_terminal_move")
                    return dict(action=dict(type="submit"), records=[], report=report), None
            return dict(action=move,records=[]),motion
        if not selected and not complete:
            self.enabled=False
            self.note("joint_native_fallback",step,reason="no authorized dispatch")
            return model.request(self.prompt,context,images),None
        plan = self.observer.plan
        staged_terminal = None
        if (self.price.get("terminal_rewrite", False) and move and target == plan.finish
                and plan.capture_granted(target) and target in views.values()
                and self.price.get("calibrated_return", False)):
            staged_terminal = terminal_rewrite(frontier_queries(plan, self.observer.selected_views), self.observer.prior, selected,
                {image: plan.views.index(view) for image, view in views.items()},
                {image: self.photos[image][1] for image in by_id if image in self.photos})
            if staged_terminal:
                # Keep the actual sources available even if the model returns an unknown
                # or the move fails. Current placement does not change their ownership.
                self.retained.update({image: by_id[image] for image, _ in staged_terminal.image_hashes})
                self.note("joint_terminal_rewrite_proposed", step,
                          image_hashes=staged_terminal.image_hashes,
                          complete_branches=staged_terminal.complete_branches,
                          possible_branches=staged_terminal.possible_branches, destination=target)
        ask=[dict(field=plan.fields[i].name,evidence_image_id=src) for i,src in selected.items()]
        packet={**context,"this_request_scope":{
            "open_for_reading":ask,"allowed_final_pose":self.observer.plan.finish,
            "observed_facts":list(self.records.values()),
            "rule":"Record new findings only from the listed photos. A new result cannot authorize a dependent finding in this same reply. Use the exact named subject and Boolean facts.visible. You may submit in this reply if the listed findings complete all required work, you are already at the final pose, and the report cites every confirmed source."}}
        if complete:
            packet["this_request_scope"]["rule"]+=" All active checks have now returned. Submit the complete report from confirmed records."
        elif selected and here==self.observer.plan.finish and move is None:
            completions=sum(not released(self.observer.plan,{**self.observer.prior,**dict(zip(selected,values))})
                            for values in product((False,True),repeat=len(selected)))
            request_scope=packet["this_request_scope"]
            if completions==2**len(selected):
                request_scope["complete_after_boolean_results"]=True
                request_scope["rule"]+=(
                    " These are the last required readings, whatever their Boolean answers. "
                    "If all are resolved, submit the complete report in this same reply using the "
                    "newly returned records and all confirmed sources. The actual final viewpoint "
                    "is already correct. Do not take a separate record-only turn to prepare a report. "
                    "If any answer remains uncertain, indicate uncertainty and continue only as needed."
                )
            elif completions:
                request_scope["draft_report_if_ready"]=True
        if staged_terminal:
            request_scope = packet["this_request_scope"]
            request_scope["draft_report_if_ready"] = True
            request_scope["rule"] += (
                " The common executor may move to the requested final viewpoint while this request is running. "
                "Do not assume it has arrived. Provide a provisional_report if the actual new findings "
                "complete the report. The executor only submits it after verifying actual arrival and all findings."
            )
        request_scope = packet["this_request_scope"]
        if self.price.get("local_terminal_report", False) and self.price.get("terminal_record_only", True):
            if request_scope.get("draft_report_if_ready") or request_scope.get("complete_after_boolean_results"):
                request_scope.pop("draft_report_if_ready", None)
                request_scope.pop("complete_after_boolean_results", None)
                request_scope["rule"] = RECORD_ONLY_INSTRUCTION
        if self.staged_reporting():
            allowed_report = reportable(plan,self.observer.prior)
            request_scope["report_conditions"] = {
                field.name: [[dict(field=plan.fields[parent].name,visible=value) for parent,value in clause]
                             for clause in field.report_if] for field in plan.fields if field.report_if is not None
            }
            request_scope["currently_reportable_fields"] = [plan.fields[i].name for i in sorted(allowed_report)]
            request_scope["rule"] += (
                " A listed reading may be allowed before its report condition is true. "
                "Return such findings as records with sources. Include them in a final or provisional "
                "report only when their listed report condition is established by source-bound results. "
                "A condition on a report never authorizes an extra reading."
            )
        with_scope=set(selected.values())
        if selected:
            request_scope["viewpoint_reference"] = dict(
                start_yaw_radians=self.anchor["yaw"], current_view=here,
                evidence_views={image: views[image] for image in sorted(with_scope)},
            )
            request_scope["rule"] += SCOPE_VIEWPOINT_INSTRUCTION
        for i, image in selected.items():
            field = plan.fields[i]
            if len(field.views) <= 1:
                continue
            earlier = self.selected_images.get(i)
            if earlier is None:
                self.note("joint_alternative_photo_selected", step, field=field.name,
                          allowed_views=field.views, selected_view=views[image], image_id=image,
                          available=[name for name, view in views.items() if view in field.views])
            elif earlier != image:
                if image not in self.reviewable_sources.get(i, ()):
                    raise ValueError("The replacement photo was not authorized")
                self.reviewable_sources.pop(i)
                self.switched_sources.add(i)
                self.note("joint_source_switched_after_uncertainty", step, field=field.name,
                          unresolvable_photo=earlier, replacement_photo=image, replacement_view=views[image])
            self.selected_images[i] = image
            if i not in self.reviewable_sources:
                self.observer.selected_views[i] = views[image]
            self.retained.setdefault(image, by_id[image])
        switchable = [(index, entry) for index, entry in zip(selected, ask)
                      if plan.fields[index].switch_on_uncertainty and index not in self.switched_sources]
        if switchable:
            request_scope["may_switch_source_if_unresolved"] = [entry for _, entry in switchable]
            request_scope["rule"] += UNCERTAIN_SOURCE_INSTRUCTION
            alternatives = {entry["field"]: {
                photo: self.photos[photo][1] for photo in self.replacement_candidates(
                    plan.fields[index], entry["evidence_image_id"], views, by_id)
            } for index, entry in switchable}
            self.note("joint_source_switch_candidates", step, request_attempt=model.calls+1, candidates=alternatives)
        packet["current_image_attached"]=current in with_scope
        scoped=[(name,meta,blob) for name,(meta,blob) in by_id.items() if name in with_scope and name!=current]
        if current in with_scope:
            scoped.append((current,*by_id[current]))
        else:
            packet["this_request_scope"]["rule"]+=HISTORICAL_IMAGE_INSTRUCTION
        packet["recent_images"]=[meta for name,meta,_ in scoped if name!=current]
        attachments=[blob for _,_,blob in scoped]
        prompt=self.prompt
        draft_requested=packet["this_request_scope"].get("draft_report_if_ready",False)
        if draft_requested:
            prompt+=DRAFT_REPORT_INSTRUCTION
        captured=len(set(selected.values()))
        shape="single" if len(selected)==1 else "same" if captured==1 else "cross"
        begin=monotonic()
        before=model.calls
        feedback=None
        motion_status=None
        executed_move=move
        if move:
            with ThreadPoolExecutor(max_workers=1) as worker:
                future=worker.submit(model.request,prompt,packet,attachments,attempt_limit=1)
                while model.calls==before and not future.done() and monotonic()<model.deadline_monotonic:
                    sleep(.005)
                if model.calls>before and not future.done():
                    started=monotonic()
                    self.note("joint_motion_during_request",step,action=move)
                    feedback=execute(move)
                    took=monotonic()-started
                    motion_status=self.motion_feedback(feedback, move["goal"], origin, step)
                    if motion_status in ("arrived", "stayed") and self.camera is not None and not action.motion[1]:
                        self.note("joint_capture_not_scheduled", step, destination=target)
                    if motion_status == "arrived":
                        sites=self.observer.plan.views
                        self.move_times.setdefault((sites.index(here),sites.index(target)),[]).append(took)
                        if self.camera is not None and action.motion[1] and not future.done():
                            cap=min(remaining,self.price.get("per_send_s",remaining))
                            profile=self.service_profile(shape,cap,monotonic()-started)
                            predicted=profile["median_until_usable_s"] if profile else None
                            if predicted is None or predicted>=self.photo_seconds(target):
                                self.camera.capture(step,move["goal"])
                                departure = self.prepare_departure(views, here, target, shape, cap, begin, step)
                                if departure is not None and not future.done():
                                    image, digest = self.camera.keep_before_departure(step)
                                    self.held_departures.add(image)
                                    # The shutter and actual bytes precede both the
                                    # move and the still outstanding semantic result.
                                    self.note("joint_held_departure_started", step, image_id=image,
                                              image_sha256=digest, destination=here)
                                    feedback = execute(departure)
                                    motion_status = self.motion_feedback(feedback, departure["goal"], move["goal"], step)
                                    executed_move = departure
                                    self.note("joint_held_departure_finished", step, image_id=image,
                                              measured_feedback=feedback, return_not_yet_observed=not future.done())
                            else:
                                self.note("joint_capture_deferred_for_short_wait",step,predicted_s=predicted)
                reply=future.result()
        else:
            reply=model.request(prompt,packet,attachments,attempt_limit=1)
        finished=monotonic()
        elapsed=None
        if selected and isinstance(reply,dict):
            # Use the actual transport log clock when available, so concurrent movement
            # does not get folded into the inference cost.
            from experiments.flexible_execution.timeline import read_trace_rows
            log=getattr(model,"log",None)
            rows=read_trace_rows(log)[0] if log and log.is_file() else []
            last=rows[-1] if rows else {}
            t0,t1=last.get("dispatched_monotonic_seconds"),last.get("return_monotonic_seconds")
            elapsed=t1-t0 if t0 is not None and t1 is not None else finished-begin
            if isfinite(elapsed) and elapsed>0:
                self.service_times.setdefault(shape,[]).append(elapsed)
        append_json(self.directory/"joint_native_replies.jsonl",dict(step=step,reply=reply))
        if not self.scene_is_current():
            self.enabled = False
            self.note("joint_scene_invalidated", step)
            return dict(action=dict(type="submit"), records=[], report=dict(
                outcome="incomplete", records=[], summary="The scene changed during the scoped request.")), None
        decision=self.bind(reply,selected,step)
        if motion_status == "unverified":
            return self.unverified_motion_report(), None
        self.reconsider_uncertain_sources(reply, selected, views, by_id, step)
        if self.price.get("scoped_delivery_history") and len(selected) == 2 and isinstance(reply, dict):
            returned = {i for i in selected if i in self.observer.prior}
            for index, image in selected.items():
                self.retained.setdefault(image, by_id[image])
            if not returned:
                self.exhausted_pairs.add(tuple(sorted((plan.fields[i].name, views[image])
                                                      for i, image in selected.items())))
            self.note("joint_pair_delivery", step, returned=[plan.fields[i].name for i in sorted(returned)],
                      missing=[plan.fields[i].name for i in selected if i not in returned],
                      pair_exhausted=not returned)
        for index, image in selected.items():
            if index in self.observer.prior:
                self.retained.setdefault(image, by_id[image])
                self.reviewable_sources.pop(index, None)
                if index in self.selected_images:
                    self.observer.selected_views[index] = views[image]
        for i, image in selected.items():
            if image not in self.held_departures or i in self.observer.prior or i in self.selected_images:
                continue
            if any(other != i and source == image and other in self.observer.prior
                   for other, source in selected.items()):
                # Partial delivery establishes that this frame supported another field.
                # Retry the missing reading singly before spending another physical visit.
                self.single_retries.add(i)
                self.retained[image] = by_id[image]
                self.note("joint_held_departure_single_retry", step, image_id=image,
                          field=plan.fields[i].name)
                continue
            self.unreadable.add(image)
            self.retained.pop(image, None)
            self.note("joint_held_departure_revisit_required", step, image_id=image,
                      field=plan.fields[i].name)
        if self.request_history and elapsed is not None and isfinite(elapsed) and elapsed>0:
            phase="continuation" if packet["this_request_scope"]["observed_facts"] else "initial"
            delivered=set(selected)<=self.observer.prior.keys()
            self.request_history.setdefault(shape,[]).append((phase,RequestObservation(finished,elapsed,delivered)))
        if staged_terminal and motion_status == "arrived" and executed_move == move:
            self.here = target
            actual_pose = {**feedback["position"], "yaw": feedback["yaw"]}
            self.note("joint_terminal_rewrite_arrived", step, destination=target, measured_pose=actual_pose)
        if draft_requested and isinstance(decision,dict):
            draft=decision.get("provisional_report")
            if (isinstance(draft,dict) and draft.get("outcome")=="accepted"
                    and isinstance(draft.get("records"),list)
                    and all(isinstance(row,dict) and isinstance(row.get("facts"),dict) for row in draft["records"])
                    and not released(self.observer.plan,self.observer.prior)
                    and self.fitting_report(draft,None,step) is None):
                self.note("joint_provisional_report_adopted",step)
                if staged_terminal:
                    self.note("joint_terminal_rewrite_committed", step, destination=target,
                              image_hashes=staged_terminal.image_hashes)
                return {**decision,"report":draft,"action":dict(type="submit")},None
        if (isinstance(decision, dict) and (decision.get("action") or {}).get("type") == "record"
                and (feedback is None or staged_terminal)
                and (report := self.local_report()) is not None):
            self.note("joint_local_report", step, source="last_bound_reply")
            return {**decision, "action": dict(type="submit"), "report": report}, None
        if feedback is not None:
            # The reply was planned from the old pose. Preserve its source-bound evidence
            # and reconsider its next action from the freshly measured actual pose.
            return {**decision,"action":executed_move},feedback
        native_action=(decision.get("action") or {}).get("type")
        if native_action in ("move","approach"):
            # The next ordinary observation is attached to the actual pose of
            # this turn. Only the separately admitted planner action can alter it.
            self.note("joint_native_action_deferred",step,action=native_action)
            return {**decision,"action":dict(type="record")},None
        return decision,None


def run_joint(backend,task,directory,event,timeout,*,model,trace,mode,prices,retain_pending_photo=False,
              propose_work=False,native_reply_contract=False):
    scope = named_scope(task)
    if scope is not None:
        named = NativeObjectScope(scope,backend,mode,prices)
        if named.current():
            return run_agent(backend,task,directory,event,timeout,model=model,trace=trace,
                             decision_pipeline=named.decide,submit_guard=named.fitting_report,
                             report_adapter=named.visible_report)
    camera=PendingCamera(backend,trace,directory) if retain_pending_photo else None
    controller=NativeJointExecution(task,directory,trace,mode,prices,camera=camera,propose_work=propose_work,
                                    native_reply_contract=native_reply_contract,
        scene_conditions=lambda: backend.scene.get("catalog", {}).get("scene_conditions", {}))
    if not controller.enabled and not propose_work and not controller.staged_reporting():
        if prices.get("observe_open_boundaries") is True:
            observer = NativeInspectionBoundary(backend, offer_field_sources=prices.get("offer_inspection_fields") is True)
            return run_agent(backend,task,directory,event,timeout,model=model,trace=trace,
                             decision_pipeline=observer.decide,observe_next=observer.observe)
        from experiments.flexible_execution.adapters.original_controller import run
        return run(backend,task,directory,event,timeout,model=model,trace=trace)
    return run_agent(backend,task,directory,event,timeout,model=model,trace=trace,
                     decision_pipeline=controller.decide,submit_guard=controller.fitting_report,
                     report_adapter=controller.visible_report,
                     observe_next=camera.observe if camera is not None else None,
                     released_views=camera.release if camera is not None else None)
