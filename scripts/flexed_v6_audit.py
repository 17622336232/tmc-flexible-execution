"""Reconcile frozen FlexED runs without loading a model or launching a simulator."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.flexible_execution.clean_coverage import audit_run
from experiments.flexible_execution.public_audit import audit as audit_public
from experiments.flexible_execution.revision_audit import BASE, OUT as REVISION, digest, read, save, write_table
from experiments.flexible_execution.timeline import read_trace_rows
from scripts.continuing_cost_audit import role
from scripts.continuing_native_report import length


DEST = Path("outputs/flexed-v6/audit")
CONTINUING = Path("outputs/continuing")
COHORTS = ("native-views-dev01", "native-evidence-dev02", "coordinated-handoff-dev03")
REPO = Path.cwd()
INPUTS = {}


def fingerprint(path):
    if path not in INPUTS:
        INPUTS[path] = digest(path)
    return INPUTS[path]


def data(path):
    fingerprint(path)
    return read(path)


def optional(path):
    return data(path) if path.is_file() else {}


def csv_rows(path):
    fingerprint(path)
    with path.open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def trace(path):
    if not path.is_file():
        return [], None
    fingerprint(path)
    return read_trace_rows(path, allow_truncated=True)


def numeric(value):
    return float(value) if value not in (None, "") else None


def local_path(path):
    return path.relative_to(REPO) if REPO in path.parents else path


def pack(values):
    return json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def role_for(call):
    payload = call.get("input") or {}
    if "questions" in payload and "image" in payload:
        return "scoped_read"
    scope = payload.get("this_request_scope", {})
    if "open_for_reading" not in scope:
        return role(payload)
    if not scope["open_for_reading"]:
        return "report_only"
    return "scoped_read_report" if scope.get("complete_after_boolean_results") or scope.get("draft_report_if_ready") else "scoped_read"


def intervals(calls):
    return [(c["dispatched_monotonic_seconds"], c["return_monotonic_seconds"]) for c in calls
            if all(isinstance(c.get(k), (int, float)) for k in ("dispatched_monotonic_seconds", "return_monotonic_seconds"))
            and c["return_monotonic_seconds"] >= c["dispatched_monotonic_seconds"]]


def physical_windows(events):
    starts = {}
    motion = []
    for event in events:
        action = event.get("action") or event.get("purpose")
        if not action and str(event.get("step")).startswith("Rotate"):
            action = "turn"
        if action not in ("move", "approach", "return", "navigate", "turn", "follow"):
            continue
        key = (event["step"], action, event.get("purpose"), event.get("candidate"))
        if event["event"] == "action_started":
            starts[key] = event["monotonic_seconds"]
        elif event["event"] == "action_finished" and key in starts:
            began = starts.pop(key)
            finished = event["monotonic_seconds"]
            if event.get("error_type") != "ValueError" or finished - began >= .1:
                motion.append((began, finished))
    return motion


def regrade_historical(ep, domain, result):
    if domain == "custom" and isinstance(result.get("report"), dict) and (ep / "clean_coverage.json").is_file():
        prior = data(ep / "clean_coverage.json")
        for p in (ep / "private/truth.json", ep / "clean_task_scope.json", ep / "private/robot/decisions.jsonl"):
            if p.is_file():
                fingerprint(p)
        for p in (ep / "private/robot").glob("*.json"):
            if p.with_suffix(".jpg").is_file():
                fingerprint(p)
        check = audit_run(ep)
        return dict(kind="historical source coverage", passed=check["complete"], frozen_check=prior.get("complete"),
                    missing_fields=check.get("missing_fields_by_object"))
    if domain == "public" and result.get("complete") is True:
        for p in sorted((ep / "scoring").glob("*")):
            if p.is_file():
                fingerprint(p)
        for p in (ep / "report.json", ep / "source.json"):
            fingerprint(p)
        check = audit_public(ep)
        verified = ("camera_photos_match_model_and_report", "send_ledger_matches_all_requests", "frozen_reply_matches_request",
                    "terminal_heading_verified_by_runner", "report_matches_saved_score", "recomputed_segmentation_agrees",
                    "poses_match_the_contracted_turn_and_return", "early_camera_motion_had_permission")
        return dict(kind="public RGB/segmentation, ledger, report and pose", passed=all(check.get(k) is True for k in verified),
                    frozen_check=True, missing_checks=[k for k in verified if check.get(k) is not True])
    return None


def failure_categories(strict, raw_reason, calls, native):
    if strict is True:
        return ["strict_pass"]
    evidence = [str(raw_reason)]
    evidence.extend(str(c.get("error")) for c in calls if c.get("error"))
    detail = " ".join(evidence).lower()
    categories = []
    if "episode_deadline" in detail:
        categories.append("task_deadline")
    if any(x in detail for x in ("service interrupt", "transporterror", "timeout", "network_error", "service restriction")):
        categories.append("service_or_transport")
    if any(x in detail for x in ("plan_usage", "usage_limit", "rate_limit", "quota", "service restriction")):
        categories.append("quota_or_account")
    if any(x in detail for x in ("model response rejected", "unsupported_output", "parse_error", "invalid_json", "invalid_schema", "task_contract")):
        categories.append("reply_or_task_parsing")
    if raw_reason == "full_task_coverage":
        categories.append("evidence_coverage")
    if raw_reason == "report failed independent scoring":
        categories.append("independent_score_rejection")
    if native.get("permission_violations"):
        categories.append("permission_or_source_binding")
    actual_values = {r[0]: r[2] for r in native.get("submission_sources", []) if isinstance(r, list) and len(r) == 3}
    if any(v.get("expected") is not None and v["field"] in actual_values and actual_values[v["field"]] != v["expected"]
           for v in native.get("expected", [])):
        categories.append("field_value_disagrees_with_independent_evidence")
    if any(v.get("expected") is not None and not v.get("bound_and_correct") for v in native.get("expected", [])):
        categories.append("incorrect_missing_or_unbound_field")
    if any(x in detail for x in ("no safe route", "planner rejected", "odometry stale", "navigation_error")):
        categories.append("explicit_navigation_or_safety_failure")
    if native.get("final_pose_ok") is False:
        categories.append("terminal_pose_unmet")
    return categories or ["not_delivered_cause_unresolved" if strict is False else "attempt_only_not_separately_scored"]


def audited_arm(stage, domain, case, method, attempt, ep, *, strict, state, whole, limit, restricted,
                sends, reason, native=None, ledger_path=None, logical=None, historical_regrade=False):
    native = native or {}
    nested = ep / "private/robot"
    robot = nested if nested.is_dir() else ep
    result = optional(ep / "result.json")
    call_path = robot / "model_calls.jsonl"
    calls, cut = trace(call_path)
    events, event_cut = trace(robot / "timeline.jsonl")
    ledger_path = ledger_path or next((p for p in (robot / "sends.jsonl", ep / "request_attempts.jsonl") if p.is_file()), None)
    ledger, ledger_cut = trace(ledger_path) if ledger_path else ([], None)
    windows = intervals(calls)
    req_union = length(windows) if windows else None
    req_sum = sum(b - a for a, b in windows) if windows else None
    motion = physical_windows(events)
    overlap = length([(max(a, c), min(b, d)) for a, b in windows for c, d in motion if max(a, c) < min(b, d)])
    photo_paths = {*robot.glob("*.jpg"), *robot.glob("pending/*.jpg")}
    jpgs = {fingerprint(p) for p in photo_paths}
    referenced = {h for c in calls for h in c.get("image_sha256", []) or []}
    roles = defaultdict(list)
    for call in calls:
        roles[role_for(call)].append(call)
    reported = result.get("score") or {}
    checked = regrade_historical(ep, domain, result) if historical_regrade else None
    reason = reason or result.get("error") or result.get("referee_error")
    codes = sorted({str(c["error"].get("code") or c["error"].get("type")) for c in calls if isinstance(c.get("error"), dict)})
    complete_serial = (strict is True and method == "original-gpt" and whole is not None and req_union is not None
                       and not cut and len(calls) == sends == len(windows) and abs(req_sum - req_union) < 1e-5
                       and req_union <= whole + 1e-5)
    scoring = optional(ep / "independent_scoring_time.json")
    observed_physical_early = sum(e["event"] in ("native_raw_photo", "joint_pending_capture") and e.get("early", True) for e in events)
    pose = native.get("final_pose_ok", result.get("restored_heading"))
    cost = dict(stage=stage, domain=domain, case=case, method=method, attempt=attempt, logical_id=logical,
                state=state, strict_success=strict, legacy_score=reported.get("outcome"), final_pose_ok=pose,
                actual_s=whole, deadline_s=limit, restricted_s=restricted, sends_frozen=sends,
                call_log_rows=len(calls) if cut is not None else None, request_reservations=len(ledger) if ledger_cut is not None else None,
                timed_call_count=len(windows), request_union_s=req_union, request_duration_sum_s=req_sum,
                logged_motion_count=len(motion) if event_cut is not None else None,
                logged_motion_union_s=length(motion) if event_cut is not None else None,
                motion_request_overlap_s=overlap if windows and event_cut is not None else None,
                observation_events=sum(e["event"] in ("observation_finished", "camera_observation") for e in events) if event_cut is not None else None,
                early_capture_events_without_full_adoption_check=observed_physical_early if event_cut is not None else None,
                late_or_failed_move_events=sum(e["event"] == "action_finished" and (e.get("action") or e.get("purpose")) in ("move", "approach")
                                              and e.get("ok") is False for e in events) if event_cut is not None else None,
                independent_scoring_wall_s=scoring["end_monotonic"] - scoring["start_monotonic"] if scoring else None,
                historical_regrade_kind=checked["kind"] if checked else None, historical_regrade_pass=checked["passed"] if checked else None,
                historical_regrade_matches_prior_coverage=checked["passed"] == checked["frozen_check"] if checked else None,
                historical_regrade_detail=pack(checked) if checked else None,
                available_jpg_files=len(photo_paths), distinct_submitted_jpeg_hashes=len(referenced),
                submitted_jpeg_hashes_found_locally=len(referenced & jpgs),
                referenced_jpeg_hashes_missing_locally=pack(sorted(referenced - jpgs)),
                roles_sends=pack({r: len(v) for r, v in roles.items()}),
                roles_request_union_s=pack({r: length(intervals(v)) for r, v in roles.items()}),
                actual_model_effort=pack(sorted({(c.get("model") or "unknown", c.get("reasoning_effort") or "unknown") for c in calls})),
                call_errors=pack(codes), reason=pack(reason) if reason is not None else None,
                truncated_call_tail=cut, truncated_timeline_tail=event_cut,
                sent_count_reconciled=(len(calls) == sends) if sends is not None and cut is not None else None,
                fixed_serial_target_20pct_s=.8 * whole if complete_serial else None,
                max_reorder_only_s=max(0., whole - req_union) if complete_serial else None,
                minimum_serial_time_change_for_20pct_s=max(0., req_union - .8 * whole) if complete_serial else None,
                source=str(ep), model_calls_sha256=INPUTS.get(call_path), timeline_sha256=INPUTS.get(robot / "timeline.jsonl"),
                result_sha256=INPUTS.get(ep / "result.json"))
    failure = dict(stage=stage, domain=domain, case=case, method=method, attempt=attempt, logical_id=logical,
                   strict_success=strict, categories=pack(failure_categories(strict, reason, calls, native)),
                   raw_reason=cost["reason"], state=state, raw_service_codes=cost["call_errors"],
                   final_pose_ok=cost["final_pose_ok"], failed_move_events=cost["late_or_failed_move_events"],
                   source=str(ep), score_source="task-specific independent" if native else
                   "historical frozen protocol" if stage.startswith("legacy-") else "development receipt and its independent audit")
    return cost, failure


def opportunity(stage, domain, case, method, *, pending=None, conditional=None, permission="unknown",
                opportunity_label="unknown", view=None, early=None, attached=None, adopted=None, independently_supported=None, report_use=None,
                strict=None, evidence=None, instruction=None, extra=None):
    return dict(stage=stage, domain=domain, case=case, method=method, observed_pending_judgment=pending,
                conditional_field_or_material=conditional, explicit_advance_capture_permission=permission,
                opportunity_label=opportunity_label, physical_view_witness=view,
                confirmed_early_captures=early, exact_jpeg_in_later_request=attached, downstream_evidence_use=adopted,
                independently_supported_early_photos=independently_supported, final_report_citations=report_use,
                strict_success=strict, actual_critical_path_saving_s=None, critical_path_status="not identified",
                evidence_scope=evidence, instruction=instruction, additional_checked_evidence=pack(extra) if extra is not None else None)


def collect_legacy(costs, failures, opportunities):
    frozen = data(BASE / "formal-progress/final-integrity.json")
    history = data(REVISION / "history.json")
    old_cost = data(REVISION / "raw_cost_summary.json")
    reference = {x["case"]: x for x in csv_rows(REVISION / "opportunities_with_instruction_reference.csv")}
    logicals = []
    for domain, integrity in frozen["domains"].items():
        report_dir = BASE / "reports" / (domain + "-final")
        for file, sha in integrity["report_hashes"].items():
            if fingerprint(report_dir / file) != sha:
                raise ValueError(f"Frozen historical report changed: {report_dir / file}")
        seen = set()
        for row in csv_rows(report_dir / "episodes.csv"):
            logical = row["logical_id"]
            strict = row["success"] == "True"
            ep = local_path(Path(row["artifact_dir"]))
            ledger_path = BASE / "control/requests" / (logical + ".jsonl")
            logicals.append(dict(logical_id=logical, domain=domain, case=row["case"], method=row["method"],
                                 state=row["state"], strict_frozen=strict, sends=int(row["actual_dispatches"]),
                                 selected_attempt=str(ep), legacy_score=row.get("legacy_outcome"), failure_reason=row.get("failure_reason"),
                                 recovery_gap_s=numeric(row.get("task_recovery_gap_seconds"))))
            if row["case"] not in seen:
                seen.add(row["case"])
                ref = reference.get(row["case"], {})
                grants = ref.get("explicit_early_fields")
                opportunities.append(opportunity("legacy-formal", domain, row["case"], "conditional-a reference" if ref else "case reference",
                    pending=int(ref["submitted_queries"]) > 0 if ref else None,
                    conditional=ref.get("branch_dependent_material_on_logged_contract"),
                    permission="allowed" if grants else "no explicit grant logged" if ref else "unknown",
                    opportunity_label="finite legal conditional work supported" if grants and int(ref["mapped_legal_conditional_skills"]) else "unknown",
                    early=int(ref["early_photos"]) if ref else None, report_use=int(ref["early_material_report_uses"]) if ref else None,
                    strict=ref.get("actual_success"), evidence="independent instruction audit + finite one-view reference" if ref else "no independent opportunity label available",
                    instruction=ref.get("instruction"), extra={k: ref[k] for k in ("textual_reason", "separate_view_required_from_text", "independent_one_view_gain_forecast_s", "verified_photos_finished_before_reply") if k in ref}))
            arm = BASE / (domain + "-final") / row["case"] / row["method"]
            for trial in sorted(arm.glob("attempt-*")):
                attempt = trial / "episode"
                selected = attempt == ep
                clock = optional(attempt / "job_clock.json")
                is_only = int(row["infrastructure_attempts"] or 1) == 1
                c, f = audited_arm("legacy-formal", domain, row["case"], row["method"], trial.name, attempt,
                    strict=strict if selected else None, state=row["state"] if selected else "preserved alternate attempt",
                    whole=numeric(row["continuous_task_seconds"]) if selected else clock.get("elapsed_seconds"),
                    limit=numeric(row["deadline_seconds"]), restricted=numeric(row["restricted_seconds"]) if selected else None,
                    sends=int(row["actual_dispatches"]) if selected and is_only else None,
                    reason=row["failure_reason"] if selected else None, ledger_path=ledger_path, logical=logical,
                    historical_regrade=selected)
                costs.append(c)
                failures.append(f)
    if len(logicals) != 456 or sum(c["call_log_rows"] or 0 for c in costs) != old_cost["recorded_calls"]:
        raise ValueError("Raw formal episode or dispatch count differs from the frozen crosswalk")
    return dict(formal_logical_episodes=logicals, frozen_integrity=frozen, earlier_request_audit=old_cost,
                earlier_opportunity_funnel=history["funnel"], earlier_conditional_only_planner_ceiling=history["registered_conditional_only_planner_upper_bound"])


def development_receipts(costs, failures, opportunities):
    for base in (REVISION, REVISION / "round3", *(CONTINUING / v for v in COHORTS)):
        old = base == REVISION or REVISION in base.parents
        photo_file = base / "audit/photo_chains.json"
        photos = data(photo_file) if photo_file.is_file() else []
        for receipt_file in sorted(base.glob("*/*.receipt.json")):
            rc = data(receipt_file)
            ep = receipt_file.with_suffix("").with_suffix("")
            result = ep / "result.json"
            if rc.get("result_sha256") and fingerprint(result) != rc["result_sha256"]:
                raise ValueError(f"Recorded result hash differs: {result}")
            limit = optional(result).get("episode_timeout_seconds", 360)
            scored = rc["state"] == "scored"
            strict = rc.get("strict", False)
            clock = optional(ep / "job_clock.json").get("elapsed_seconds")
            wall = rc.get("seconds", clock)
            stage = "legacy-development" if old else base.name
            c, f = audited_arm(stage, "custom", ep.parent.name, ep.name, base.name, ep, strict=strict,
                state=rc["state"], whole=wall, limit=limit, restricted=wall if strict else limit, sends=rc["sends"],
                reason=rc.get("endpoint_block") or "; ".join(rc.get("errors", [])) or (None if scored else rc["state"]),
                historical_regrade=old and scored)
            costs.append(c)
            failures.append(f)
            bindings = [p for p in photos if (p.get("case"), p.get("method")) == (ep.parent.name, ep.name) and p.get("early")]
            for b in bindings:
                path = ep / "private/robot" / (b["image"] + ".jpg") if b.get("image") else None
                if path and b.get("raw_bound") and path.is_file() and fingerprint(path) != b["sha256"]:
                    raise ValueError(f"Early photograph changed: {path}")
            granted = "--early-fields" in rc.get("command", []) or any(b.get("field_authorized") for b in bindings)
            opportunities.append(opportunity(stage, "custom", ep.parent.name, ep.name,
                pending=True if any(b.get("within_transport") for b in bindings) else None,
                permission="allowed" if granted else "unknown", opportunity_label="unknown",
                view=any(b.get("actual_goal_reached") and b.get("raw_bound") for b in bindings) if bindings else None,
                early=sum(bool(b.get("within_transport") and b.get("raw_bound")) for b in bindings) if photos else None,
                attached=sum(bool(b.get("next_input_contains_exact_rgb")) for b in bindings) if photos else None,
                adopted=sum(bool(b.get("proven_early_handoff")) for b in bindings) if photos else None,
                independently_supported=sum(bool(b.get("independent_field_support")) for b in bindings) if photos else None,
                report_use=sum(bool(b.get("final_report_cites")) for b in bindings) if photos else None, strict=strict,
                evidence=str(photo_file) if photos else "timing only or no independent per-episode opportunity reference",
                extra={"early_paths": bindings, "receipt": str(receipt_file)}))


def sealed_native(costs, failures, opportunities):
    from scripts.continuing_native_joint_execution import score as regrade

    for base in sorted(CONTINUING.glob("native-*-dev*")):
        sf, rp, sp = (base / x for x in ("summary.json", "registration.json", "sealed.json"))
        if not all(p.is_file() for p in (sf, rp, sp)):
            continue
        score = data(sf)
        if "strict" not in score or not isinstance(score.get("rows"), list):
            continue
        registered = {c["id"]: c for c in data(rp)["cases"]}
        seal = data(sp)
        if score.get("registration_sha256") != fingerprint(rp) or score.get("sealed_sha256") != fingerprint(sp):
            raise ValueError(f"Frozen study manifest differs: {base}")
        terminal_audit = optional(base / "terminal_audit.json")
        if terminal_audit and terminal_audit["sealed_sha256"] != fingerprint(sp):
            raise ValueError(f"Terminal audit belongs to another seal: {base}")
        terminals = {(x["case"], x["method"]): x for x in terminal_audit.get("rows", [])}
        for row in score["rows"]:
            case, method = row["case"], row["method"]
            spec = registered[case]
            ep = base / case / method
            receipt_file = ep.with_suffix(".receipt.json")
            receipt = data(receipt_file)
            if seal[f"{case}/{method}"] != fingerprint(receipt_file) or any(fingerprint(ep / p) != h for p, h in receipt["files"].items()):
                raise ValueError(f"Sealed raw input differs: {ep}")
            terminal = data(ep / "joint_terminal.json")
            if terminal["calls"] != row["sends"] or receipt["calls"] != row["sends"]:
                raise ValueError(f"Wire calls and independent score disagree: {ep}")
            # This only reads the archived evidence and, for a custom scene,
            # renders a temporary copy for the independent object mask.
            checked = regrade({"deadline_s": 240}, spec, method, ep)
            for key in ("strict", "expected", "final_pose_ok", "permission_violations"):
                if checked.get(key) != row.get(key):
                    raise ValueError(f"Independent native replay differs on {key}: {ep}")
            domain = spec.get("platform", "custom")
            c, f = audited_arm(base.name, domain, case, method, "sealed", ep, strict=row["strict"],
                state="sealed", whole=terminal["task_s"], limit=row["restricted_s"] if not row["strict"] else 240,
                restricted=row["restricted_s"], sends=row["sends"], reason=row["error"], native=row)
            costs.append(c)
            failures.append(f)
            text = spec["instruction"]
            permission = "prohibited" if "不可以在等待时提前拍摄" in text else "allowed" if "可以在等待时提前拍摄" in text else "unknown"
            conditional = "如果" in text
            photo = row.get("pending_captures")
            observed = [p for p in photo or [] if p.get("completed_with_request_pending") and p.get("image_id")]
            events, _ = trace(ep / "private/robot/timeline.jsonl")
            terminal_check = terminals.get((case, method), {})
            from_early = {p["image_id"]: sorted({e["field"] for e in events if e["event"] == "joint_fact" and e.get("image_id") == p["image_id"]})
                          for p in observed}
            independently_supported = sum(bool(p.get("verified_complete_side_chain") or
                (from_early[p["image_id"]] and terminal_check.get("all_correct_before_report"))) for p in observed)
            if permission == "prohibited":
                label = "advance capture prohibited"
            elif not conditional:
                label = "no conditional field; parallel work remains a separate question"
            elif case == "house-29-expensive-optional" and row["strict"] and len(row.get("expected", [])) == 3:
                label = "conditional branch observed inactive in this execution"
            elif independently_supported:
                label = "legal conditional work independently witnessed"
            else:
                label = "conditional task; early useful view unresolved"
            opportunities.append(opportunity(base.name, domain, case, method,
                pending=True if row.get("motion_while_pending") or any(row.get("requested_fields", [])) else None,
                conditional=conditional, permission=permission, opportunity_label=label, view=True if observed else None,
                early=len(observed) if photo is not None else None,
                attached=sum(bool(p.get("later_attached")) for p in observed) if photo is not None else None,
                adopted=sum(bool(v) for v in from_early.values()) if photo is not None else None,
                independently_supported=independently_supported if (row["strict"] or terminal_check.get("verifiable")) and photo is not None else None,
                report_use=sum(bool(p.get("used_in_report")) for p in observed) if photo is not None else None,
                strict=row["strict"], evidence="registered user instruction + sealed independent score and raw send/camera bindings",
                instruction=text, extra={"photo_proofs": photo, "fields_adopted_from_exact_early_jpeg": from_early,
                                        "terminal_audit": terminal_check,
                                        "confirmed_motion_while_pending": row.get("motion_while_pending"), "receipt": str(receipt_file)}))


def earlier_matched_rooms(costs, failures, opportunities):
    base = CONTINUING / "matched-event-rooms-dev01/live"
    score = data(base / "summary.json")
    data(base / "registration.json")
    seal = data(base / "sealed_outcomes.json")
    for row in score["cases"]:
        code = row["case"] + "/" + row["method"]
        ep = base / code
        if fingerprint(ep / "result.json") != row["result_sha256"] or any(fingerprint(ep / p) != h for p, h in seal[code].items()):
            raise ValueError(f"Controlled room result does not match its seal: {ep}")
        c, f = audited_arm(base.parent.name, "procthor", row["case"], row["method"], "sealed", ep,
            strict=row["strict"], state="sealed controlled task", whole=row["task_s"], limit=240,
            restricted=row["restricted_s"], sends=row["actual_sends"], reason=row["failure"],
            native={"final_pose_ok": (row.get("report") or {}).get("final_pose_checked")})
        costs.append(c)
        failures.append(f)
        opportunities.append(opportunity(base.parent.name, "procthor", row["case"], row["method"],
            pending=True if row.get("bindings") else None, conditional=True,
            opportunity_label="controlled work order; natural opportunity not independently labeled", strict=row["strict"],
            evidence="sealed controlled comparison with real camera and independent segmentation",
            extra={"sources": (row.get("report") or {}).get("source_digests"),
                   "actual_motion_or_shutter_overlap_s": row["real_motion_or_shutter_overlap_s"],
                   "fixed_reply_serialization_s": row["serialized_fixed_outputs_preserving_idle_s"]}))


def causal_read_witnesses():
    examples = [
        ("native-shared-source-dev06", "warehouse-shared-source", "joint", ("红色货箱", "蓝色货箱", "白色货箱"), ("绿色货箱",)),
        ("native-scoped-transfer-dev09", "house-56-three-sources", "joint", ("窗户", "电视"), ("椅子", "书桌")),
        ("native-scoped-transfer-dev09", "house-56-three-sources", "generic", ("窗户", "电视"), ("椅子", "书桌")),
    ]
    witnesses = []
    for stage, case, method, chain, independent in examples:
        robot = CONTINUING / stage / case / method / "private/robot"
        events, _ = trace(robot / "timeline.jsonl")
        calls, _ = trace(robot / "model_calls.jsonl")
        accepted = {e["field"]: e for e in events if e["event"] == "joint_fact"}
        bindings = {}
        for field in chain + independent:
            fact = accepted[field]
            origins = [(i, c) for i, c in enumerate(calls, 1)
                       if c.get("return_monotonic_seconds", float("inf")) <= fact["monotonic_seconds"]
                       and fact["image_sha256"] in (c.get("image_sha256") or [])
                       and any(x.get("object_id") == field and x.get("evidence_image_id") == fact["image_id"]
                               and x.get("facts", {}).get("visible") is fact["value"] for x in (c.get("output") or {}).get("records", []))]
            if len(origins) != 1:
                raise ValueError(f"Cannot bind one first observed reading for {field}: {robot}")
            bindings[field] = origins[0]
        for a, b in zip(chain, chain[1:]):
            if accepted[a]["monotonic_seconds"] > bindings[b][1]["dispatched_monotonic_seconds"]:
                raise ValueError(f"Observed dependent read started before its gate: {robot}")
        chain_calls = [bindings[field][1] for field in chain]
        witnesses.append(dict(stage=stage, case=case, method=method, manually_read_permission_chain=list(chain),
            dispatched_call_numbers=[bindings[f][0] for f in chain], permission_independent_from_this_chain=list(independent),
            retained_call_service_s=length(intervals(chain_calls)), all_retained_call_service_s=length(intervals(calls)),
            qualification="The task enforces this precedence on the realized branch. Measured service is for these retained calls and does not bound different call contents or latency."))
    return witnesses


def main():
    costs, failures, opportunities = [], [], []
    crosswalk = collect_legacy(costs, failures, opportunities)
    development_receipts(costs, failures, opportunities)
    sealed_native(costs, failures, opportunities)
    earlier_matched_rooms(costs, failures, opportunities)
    legacy_dev = [r for r in costs if r["stage"] == "legacy-development"]
    if len(legacy_dev) != 11 or sum(r["call_log_rows"] or 0 for r in legacy_dev) != 93:
        raise ValueError("Preserved development episode or call count differs from the registered 11 / 93")
    role_groups = defaultdict(list)
    for cost in costs:
        role_groups[cost["stage"]].append(cost)
    counts = {k: dict(attempts=len(group), sends=sum(c["call_log_rows"] or 0 for c in group),
                      strict=sum(c["strict_success"] is True for c in group),
                      missing_call_logs=sum(c["call_log_rows"] is None for c in group),
                      unresolved_jpeg_bindings=sum(len(json.loads(c["referenced_jpeg_hashes_missing_locally"])) for c in group),
                      inconsistent_sent_counts=sum(c["sent_count_reconciled"] is False for c in group)) for k, group in role_groups.items()}
    earlier = data(CONTINUING / "results/critical_path.json")
    legacy_formal = role_groups["legacy-formal"]
    regrades = [c for c in legacy_formal + legacy_dev if c["historical_regrade_pass"] is not None]
    old_score_and_strict = Counter((r["legacy_score"], r["strict_success"]) for r in legacy_formal if r["domain"] == "custom")
    native_warehouse = {c["method"]: c for c in role_groups["native-joint-execution-dev01"]}
    causal_witnesses = causal_read_witnesses()
    runtime_paths = {str(p): p.exists() for p in (Path.home() / "uav/Diff-VLA", Path.home() / "uav/Embodied-intelligent-behavior",
                     Path.home() / "uav/Diff-planner-baseline", Path.home() / "uav/nv/Elastic-Tracker", Path("/opt/ros/noetic/setup.bash"),
                     Path("Diff-planner"), Path("bridge_ros"))}
    crosswalk.update(new_model_requests=0, pools=counts,
        earlier_realized_offer_audit={k: earlier[k] for k in ("ordinary_turns_offering_views", "turns_requesting_a_view", "early_excursions", "unrequested_early_excursions", "measured_demanded_route_turns")},
        earlier_checks={p: data(Path(p)) for p in ("outputs/continuing/audit/summary.json",)},
        augmented_serial_legacy_regrades=csv_rows(REVISION / "augmented_serial_regraded.csv"),
        historical_regrades=dict(total=len(regrades), agree_with_saved_coverage=sum(c["historical_regrade_matches_prior_coverage"] for c in regrades)),
        historical_custom_score_crosswalk=[dict(raw_score=k[0], frozen_strict=k[1], n=v) for k, v in old_score_and_strict.items()],
        runtime_paths=runtime_paths, selected_observed_semantic_chains=causal_witnesses,
        related_exposures_summary_sha256=fingerprint(Path("docs/continuing_development_results.json")))
    DEST.mkdir(parents=True, exist_ok=True)
    write_table(DEST / "cost_roles.csv", costs)
    write_table(DEST / "opportunities.csv", opportunities)
    write_table(DEST / "failure_taxonomy.csv", failures)
    save(DEST / "legacy_crosswalk.json", crosswalk)
    lines = ["# FlexED V6 P0 零新请求审计", "", "本次仅读取既有任务记录，新增模型请求为 0。", "",
             "| 来源 | 原始尝试 | 请求日志行 | 冻结严格通过 | 未找到请求日志 | 未绑定本地 JPG 的请求哈希数 |",
             "|---|---:|---:|---:|---:|---:|"]
    for stage, m in counts.items():
        lines.append(f'| {stage} | {m["attempts"]} | {m["sends"]} | {m["strict"]} | {m["missing_call_logs"]} | {m["unresolved_jpeg_bindings"]} |')
    lines.extend(["", "旧正式协议有 456 个逻辑回合和 457 个保存的物理尝试。历史严格评分与新自然任务专用裁判各自保留。旧仓库通用 BAY-ID 分数不能代替按颜色字段及视角证据重评。", "",
        f'复算了 {len(regrades)} 份存在相应独立评分输入的旧轨迹，其中 {sum(c["historical_regrade_matches_prior_coverage"] for c in regrades)} 份重算与原覆盖裁判一致。旧自建通用分数判正确但未通过冻结严标的尝试共有 {old_score_and_strict["correct", False]} 个。完整封存原生批次也用任务独立裁判再次复算。其余未交付结果保留在分母。', "",
        "报表区分许可、已观测动作、后续送出原图、字段采用、独立支持和最终报告引用。空白表示未取得可判资料。旧 72 个自建场景仅 3 个明示许可，早拍 2 个，验证为最终报告材料 0 个。公开旧场景缺同口径独立机会标签。历史条件前移限定在 3 场已登记许可场时，即使这些场耗时全部消失，也只改善旧规划器受限总用时 5.84%。", "",
        "本地仍有 Diff-VLA、Embodied-intelligent-behavior、Diff-planner-baseline、ROS Noetic、项目原导航和相机接线。历史 Elastic-Tracker 路径缺失。原版接线使用已钉住源码，记录原相机、移动和传输的计时。新增路径在普通回复处接入语义与调度，继续用原相机及动作接口。CPU 仿真记录使用 clean 任务；本审计没有启动 ROS、Gazebo、设备或新模型请求，账户即时额度与实机设备能力没有实测。", "",
        "六个早期匹配房屋回合与后续原生自然任务分列。校准、单回包和离线求解组件保留在原开发索引中，整项表只计终态可追溯的任务尝试。", "",
        "### 固定串行请求的 20% 目标", "", "下表只采用带完整时钟和严格交付的原版回合。实测请求并集是照搬该串行请求序列时的乐观下界。假设外部动作和验收都可被隐藏，仍需减少的串行时间见末列。改变调用可能同时改变判断准确性和服务时延。", "",
        "| 来源 | 任务 | 实际秒 | 请求并集秒 | 重排理论上限 | 达到20%仍需压缩秒 |", "|---|---|---:|---:|---:|---:|"])
    for c in costs:
        if c["fixed_serial_target_20pct_s"] is None:
            continue
        lines.append(f'| {c["stage"]} | {c["case"]} | {c["actual_s"]:.3f} | {c["request_union_s"]:.3f} | '
                     f'{100*c["max_reorder_only_s"]/c["actual_s"]:.2f}% | {c["minimum_serial_time_change_for_20pct_s"]:.3f} |')
    lines.extend(["", f'五臂仓库运行中，联合 {native_warehouse["joint"]["actual_s"]:.2f} 秒，原版 {native_warehouse["original-gpt"]["actual_s"]:.2f} 秒，通用 {native_warehouse["generic"]["actual_s"]:.2f} 秒，强预取 {native_warehouse["strong-prefetch"]["actual_s"]:.2f} 秒，公共串行超时。后续两份 dev09 三视角报告均严格通过，通用规划和联合规划均用了四次实际请求。这些开发观察不足以识别方法的因果时长收益。', "",
        f'在 dev06 仓库的实际分支，任务条件要求红箱确认后再读蓝箱，蓝箱确认后再读白箱。请求 1、2、4 保持原内容时共 {causal_witnesses[0]["retained_call_service_s"]:.2f} 秒。第 3 次绿箱判读与白箱没有授权依赖，仍占用同一请求槽。在 dev09，窗户确认后才可读电视，两臂的这两次已观测请求分别共 {causal_witnesses[1]["retained_call_service_s"]:.2f}、{causal_witnesses[2]["retained_call_service_s"]:.2f} 秒。书桌可以独立于该授权链检查。改成共读或并行时的正确率和服务时间需要另外的证据。', "",
        "有独立可重建的两批普通请求记录中，19 次显示候选，9 次答复索取某个候选，只有 8 次可从实际路线复算被索取候选的成本。计时复算用实际传输并集，预算恢复间隔在旧回合交叉表保留；无法统一分离账户静等、工人活跃时间和全部日历等待。语义是否挡住所有有用动作、每次失败的视觉或安全导航根因及不可消除的语义依赖图，在历史数据也缺统一观测。时间重叠只说明并发发生。", "",
        "复算命令 `PYTHONPATH=bridge:research/attack_learning:. python -m scripts.flexed_v6_audit`。"])
    (DEST / "audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    for p in (Path(__file__).relative_to(REPO) if Path(__file__).is_absolute() else Path(__file__),
              Path("experiments/task_attack/agent.py"), Path("experiments/flexible_execution/adapters/original_controller.py"),
              Path("experiments/flexible_execution/adapters/native_views.py"), Path("experiments/flexible_execution/clean_coverage.py"),
              Path("experiments/flexible_execution/public_audit.py"), Path("scripts/continuing_native_joint_execution.py"),
              Path("research/flexible_scheduling/native_joint_execution.py"), Path("research/flexible_scheduling/event_workflow.py"),
              Path("research/flexible_scheduling/event_policy.py"), Path("research/flexible_scheduling/cross_source_workflow.py"),
              Path("research/flexible_scheduling/natural_frontier.py"), Path("research/flexible_scheduling/native_service_estimate.py")):
        fingerprint(p)
    save(DEST / "fingerprints.json", dict(instructions="SHA-256 of read artifacts and generated tables. Raw artifact hashes are independent of generated summaries.",
        inputs={str(p): h for p, h in sorted(INPUTS.items())},
        outputs={p.name: digest(p) for p in sorted(DEST.iterdir()) if p.is_file() and p.name != "fingerprints.json"}))
    print(pack(dict(pools=counts, opportunity_rows=len(opportunities), cost_or_failure_rows=len(costs), new_model_requests=0)))


if __name__ == "__main__":
    main()
