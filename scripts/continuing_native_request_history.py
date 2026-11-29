"""Build a request-shape prior from intact development receipts, including timeouts."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from experiments.flexible_execution.revision_audit import digest,read,save
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.native_service_estimate import RequestObservation,restricted_request_estimate


ROOT=Path("outputs/continuing")
NATIVE=("native-joint-execution-dev01","native-pending-photo-dev02")
CROSS="cross-source-assay-dev02"


def build():
    history=defaultdict(list)
    for name in NATIVE:
        study=ROOT/name
        graded=read(study/"summary.json")
        sealed=read(study/"sealed.json")
        if digest(study/"sealed.json")!=graded["sealed_sha256"]:
            raise ValueError("A timing cohort does not match its frozen score")
        for row in graded["rows"]:
            key=row["case"]+"/"+row["method"]
            ep=study/key
            receipt=ep.with_suffix(".receipt.json")
            calls=ep/"private/robot/model_calls.jsonl"
            if (digest(receipt)!=sealed[key]
                    or digest(calls)!=read(receipt)["files"]["private/robot/model_calls.jsonl"]):
                raise ValueError("A historical request ledger changed")
            for turn,request in enumerate(read_trace_rows(calls)[0]):
                scope=request["input"].get("this_request_scope",{}).get("open_for_reading",[])
                if not scope:
                    continue
                views={f["evidence_image_id"] for f in scope}
                shape="single" if len(scope)==1 else "same" if len(views)==1 else "cross"
                took=request["return_monotonic_seconds"]-request["dispatched_monotonic_seconds"]
                delivered="output" in request
                history[shape].append(dict(seconds=took,delivered=delivered,correct=True if row["strict"] else None,
                                           phase="initial" if turn==0 else "continuation",
                                           cohort=name,source_sha256=digest(calls)))
    cross_summary=ROOT/CROSS/"summary.json"
    for row in read(cross_summary)["cases"]:
        for variant,reply in row["observations"].items():
            shape="cross" if variant=="joint" else "single"
            history[shape].append(dict(seconds=reply["service_s"],delivered=reply["valid"],
                                     correct=all(row["correct"][variant].values()),phase="calibration",
                                     cohort=CROSS,source_sha256=digest(cross_summary)))
    return dict(history)


def from_natural_tasks(*, delivery_masks=False):
    """Keep scoped decisions run inside full tasks, separate from fixed-image prompts."""
    from scripts.continuing_native_joint_execution import reply_findings

    cohorts = (*NATIVE,"native-shared-source-dev06","native-order-branches-dev07",
               "native-scoped-transfer-dev09","flexed-terminal-continuation-dev01",
               "flexed-signed-condition-dev03","flexed-terminal-record-dev04")
    if delivery_masks:
        cohorts += ("native-reply-continuation-dev03","native-reply-permission-dev04",
                    "native-resolved-scope-dev05","native-three-views-dev08","flexed-held-return-dev02",
                    "flexed-alternative-source-dev05")
    history, receipts = defaultdict(list), {}
    paired = defaultdict(list)
    for name in cohorts:
        study = ROOT/name
        for receipt in sorted(study.glob("*/*.receipt.json")):
            original = read(receipt)
            episode = receipt.with_name(receipt.name[:-len(".receipt.json")])
            calls = episode/"private/robot/model_calls.jsonl"
            recorded = original["files"].get("private/robot/model_calls.jsonl")
            if recorded is None:
                continue
            if recorded != digest(calls):
                raise ValueError("A previous natural task's transport log changed")
            receipts[str(receipt)] = digest(receipt)
            for turn, request in enumerate(read_trace_rows(calls)[0]):
                scope = (request["input"].get("this_request_scope") or {}).get("open_for_reading",[])
                if not scope or "dispatched_monotonic_seconds" not in request:
                    continue
                if request["model"]!="gpt-6.1-terra" or request["reasoning_effort"]!="max":
                    raise ValueError("Request cohort model mismatch")
                names = {q["evidence_image_id"] for q in scope}
                shape = "single" if len(scope)==1 else "same" if len(names)==1 else "cross"
                findings = reply_findings(request.get("output") or {})
                scoped = {(q["field"],q["evidence_image_id"]) for q in scope}
                returned = {(field,photo):value for field,photo,value in findings if (field,photo) in scoped}
                conflict = any(len({value for name,source,value in findings if (name,source)==key})>1 for key in returned)
                took = request["return_monotonic_seconds"]-request["dispatched_monotonic_seconds"]
                if took < 0:
                    raise ValueError("Negative historical request duration")
                flags = request["input"]["this_request_scope"]
                if delivery_masks and len(scoped) == 2:
                    candidates = defaultdict(set)
                    for field,photo,value in findings:
                        if (field,photo) in scoped:
                            candidates[field,photo].add(value)
                    intact = sorted((field,photo) for (field,photo), values in candidates.items() if len(values) == 1)
                    parsed = isinstance(request.get("output"),dict)
                    outcome = "no_reply" if not parsed else ("conflict" if conflict else
                              {0:"none", 1:"partial", 2:"full"}[len(intact)])
                    image_roles = flags.get("viewpoint_reference",{}).get("evidence_views",{})
                    task = request["input"]["authorized_task"]
                    # Exact field and view signatures keep different questions
                    # separate. They are not sufficient to pool independent scenes.
                    names_and_views = tuple(sorted((field,image_roles.get(photo,"unrecorded")) for field,photo in scoped))
                    paired[(shape,task,names_and_views)].append(dict(cohort=name, episode=str(episode),
                        seconds=took, outcome=outcome, returned=[field for field,_ in intact],
                        evidence_sha256=request["image_sha256"], ordinal=turn+1,
                        transport_error=(request.get("error") or {}).get("code")))
                history[shape].append(dict(seconds=took,delivered=set(returned)==scoped and not conflict,
                     correct=None,phase="initial" if turn==0 else "continuation",cohort=name,
                     source_sha256=recorded,ordinal=turn+1,terminal_report_requested=bool(
                         flags.get("complete_after_boolean_results") or flags.get("draft_report_if_ready")),
                     attachment_count=len(request["image_sha256"]),
                     error=(request.get("error") or {}).get("code")))
    counts = {shape:dict(requests=len(rows),delivered=sum(r["delivered"] for r in rows),
                         failures=dict(Counter(r["error"] or "incomplete-fields" for r in rows if not r["delivered"])))
              for shape,rows in history.items()}
    if delivery_masks:
        grouped = [dict(shape=shape, exact_task=task, field_views=views, samples=samples)
                   for (shape,task,views),samples in sorted(paired.items())]
        states = Counter(sample["outcome"] for group in grouped for sample in group["samples"])
        repeated = [group for group in grouped if all(view!="unrecorded" for _,view in group["field_views"])
                    and len({sample["episode"] for sample in group["samples"]
                             if sample["outcome"] not in ("no_reply","conflict")})>=2]
        output = Path("outputs/flexed-v6/mechanism/natural-pair-delivery-dev01.json")
        from scripts.continuing_crossworld_views import assert_snapshot
        assert_snapshot(output,dict(source_receipts=receipts,pair_outcomes=dict(states), groups=grouped,
                            repeated_across_episodes=len(repeated), new_requests=0,
                            scope="Known native request scopes. Presence of a source-bound Boolean is separate "
                                  "from independent correctness. Exact task and view do not imply independent "
                                  "scenes, equivalent image bytes, prompts, or equivalent service distributions."))
        print(dict(pairs=sum(states.values()),outcomes=dict(states),groups=len(grouped),
                   repeated_across_episodes=len(repeated)))
    else:
        output = Path("outputs/flexed-v6/mechanism/natural-service-history-dev02.json")
        save(output,dict(source_receipts=receipts,counts=counts,samples=dict(history),new_requests=0,
                        scope="Development-only native scoped requests. Unverified field correctness remains unknown. Short fixed-photo prompts and original unrestricted replies are excluded."))
    print(counts)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--native-only",action="store_true")
    parser.add_argument("--delivery-masks",action="store_true")
    args=parser.parse_args()
    if args.native_only or args.delivery_masks:
        from_natural_tasks(delivery_masks=args.delivery_masks)
        return
    rows=build()
    profile={}
    for key,prior in (("single",15.72),("same",21.07),("cross",101.40)):
        samples=[RequestObservation(0,row["seconds"],row["delivered"],row["correct"]) for row in rows[key]]
        profile[key]={str((wait,cutoff)):restricted_request_estimate(samples,now=0,elapsed_s=wait,
                      limit_s=cutoff,prior_s=prior) for wait,cutoff in ((0,120),(0,30),(10,120))}
    output=ROOT/"native-service-history-dev01.json"
    save(output,dict(prior_sources=list(NATIVE)+[CROSS],new_requests=0,samples=rows,profile=profile))
    for key,estimates in profile.items():
        print(key,{k:round(v["estimated_restricted_s"],2) for k,v in estimates.items()})


if __name__=="__main__":
    main()
