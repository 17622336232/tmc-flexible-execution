"""Chronological primary-camera history, separate from a post-run rescue audit.

Calendar observations use only issued jobs with actual receipt metadata.
A late recovery may complete a task. It does not rewrite the status,
duration or read permission of the first failed measurement.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean
import json

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.panel_timing import historical_pairs,typed
from scripts.flexed_v8_stage_bank import HISTORY,assemble,instruction,layout_checks,sequences
from scripts.flexed_v8_field_protocol import (SOURCES,GROUPS,old,controls,ARM,BASE,BANK,FROZEN,
                                               read,lines,study)
from scripts.flexed_v8_material_protocol import controls as former
from scripts.flexed_v8_first_choice import settled
from scripts.flexed_v8_width_control import PHASES,masks,archive,entry,prior,Calendar,replay
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_diagnostics import write

STAGES=("archive","before-second","before-new")
ROLES=("blocked","box_count","cracked","reading")
ONLY_PRIMARY=dict(phase_history=True,panel_only=True,release_geometry=True,two_way_width=True)


def records(n):
    cfg=study(n) if n in GROUPS else old(n)
    sensor=(controls if n in GROUPS else former)(cfg)["inspection"]
    directory=BASE/cfg["id"]
    layout_checks(directory,cfg)
    return directory,cfg,sensor


def snapshots():
    settled()
    if digest(BANK)!=FROZEN:
        raise ValueError("Source history changed")
    base=read(BANK)
    additions=[]
    yield STAGES[0],base
    for ns,tag in zip((SOURCES,GROUPS),STAGES[1:]):
        for n in ns:
            src,cfg,sensor=records(n)
            if getattr(sensor,"single_target",False):
                continue
            matcher={instruction(sensor):sensor.name("S1")}
            seq=[sequences(src,m,matcher) for m in ARM]
            if not any(seq):
                raise ValueError("No eligible evidence in the registered layout")
            row=assemble(seq,"past-%03d"%(len(HISTORY)+(SOURCES+GROUPS).index(n)))
            if not row or row["field"] not in ROLES:
                raise ValueError("Unrecognised primary instrument")
            additions.append(row)
        if len(additions)!=6*STAGES.index(tag):
            raise ValueError("Incomplete set of mandatory layouts")
        yield tag,dict(base,series=base["series"]+additions)


def summary(stages):
    for label,bank in stages:
        for field in ROLES:
            rows=[r for r in bank["series"] if r["field"]==field]
            pairs,info=historical_pairs(rows,field,4,uniform=True)
            single=[v for p in rows for v in p["each"] if typed(v)]
            grouped=[v for p in rows for v in p["together"] if typed(v)]
            bad=lambda events:sum(r["status"]!="complete" for r in events)
            yield dict(stage=label,role=field,blocks=len(rows),single=len(single),
                       unresolved_single=bad(single),grouped=len(grouped),unresolved_group=bad(grouped),
                       matched_each=info["blocks"],pairs_returned=len(pairs),
                       filter=info.get("reject","eligible-for-pricing"))


def later_evidence(root,schema,calls,receipts,start):
    """Actual additional time to verified observations of the refused fields.

    End at the last measured response if some evidence remains unavailable.
    No success is inferred from the mere presence of a complete-looking list.
    """
    c=calls[start-1]
    src={q["view"]:q["image_id"] for q in c["input"]["question_photos"]}
    sites=("S1","S2","S3","S4")
    newly={}
    after=c["return_monotonic_seconds"]
    services=0.
    timeout=0
    count=0
    end=after
    for j,job in enumerate(calls[start:],start+1):
        count+=1
        t=job["dispatched_monotonic_seconds"]
        end=job["return_monotonic_seconds"]
        if not after<=t<end:
            raise ValueError("Out-of-order response clock")
        services+=end-t
        timeout+=int(bool(job.get("error")))
        ack=receipts.get(j)
        if not ack or ack["conflict"] or ack["violations"]:
            continue
        ids=shown_ids(job["input"])
        out=job.get("output") or {}
        for key in set(src).intersection(ack["accepted"])-set(newly):
            candidates=[r for r in out.get("records",()) if isinstance(r,dict)
                        and r.get("object_id")==key and schema.fields(r,sites)]
            if len(candidates)!=1:
                continue
            img=candidates[0]["evidence_image_id"]
            if not isinstance(img,str) or not img.startswith("onboard_") or not img[8:].isalnum():
                raise ValueError("Invalid observation")
            meta=read(root/(img+".json"))
            if (ids.count(img)!=1 or img not in ack["source_ids"] or ack["t"]<end
                    or meta["received"]>t or meta["key"]!=key or meta["image_id"]!=img
                    or not meta["sha256"]==job["image_sha256"][ids.index(img)]==digest(root/(img+".jpg"))):
                raise ValueError("Unavailable or altered late evidence")
            newly[key]=img
        if len(newly)==len(src):
            end=max(end,ack["t"])
            break
        after=end
    return dict(later_verified=len(newly),same_image=sum(src[k]==img for k,img in newly.items()),
                complete_later=len(newly)==len(src),additional_calls=count,additional_errors=timeout,
                additional_service_s=round(services,6),
                until_coverage_or_end_s=round(end-c["return_monotonic_seconds"],6))


def recoveries():
    from scripts.flexed_v8_field_control import cases
    fixed={(r["group"],r["arm"],r["call"]):r for r in cases() if r["paired"]}
    for n in SOURCES+GROUPS:
        d,cfg,schema=records(n)
        if getattr(schema,"single_target",False):
            continue
        for m in ARM:
            root=d/m/"private/robot"
            calls=lines(root/"model_calls.jsonl")
            receipts={r["call"]:r for r in lines(root/"scheduler.jsonl") if r["event"]=="receipt"}
            visited=set()
            for i,c in enumerate(calls,1):
                qs=c["input"].get("question_photos") or ()
                sites={v["view"] for v in qs}
                if (not qs or not all(s.startswith("S") for s in sites)
                        or c["instructions_sha256"]!=instruction(schema) or visited&sites):
                    continue
                visited.update(sites)
                ack=receipts.get(i,{})
                if (not c.get("error") and sites<=set(ack.get("accepted",())) and
                        not ack.get("conflict") and not ack.get("violations")):
                    continue
                paired=fixed.get((n,m,i))
                yield dict(group=n,arm=m,first_unresolved_call=i,width=len(sites),
                           initial_s=round(c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"],6),
                           trigger_accepted=len(sites.intersection(ack.get("accepted",()))),
                           **later_evidence(root,schema,calls,receipts,i),
                           separate_photo_match_s=paired["second_s"] if paired else "",
                           separate_agreement=paired["observed_agreement"] if paired else "")
                break


def scenarios(stages,clocks):
    for n,s in zip(GROUPS,SOURCES):
        cfg=study(n)
        proposal=entry(n,"flexed",protocol=study)
        if set(proposal["work"])&{"on_read","on_follow"}:
            raise ValueError("This contrast requires omitted width preferences")
        for tag,bank in stages:
            h=prior(s,bank)
            for mask,p in product(masks(s),PHASES):
                price=[]
                def inspect(events,cam):
                    price.extend(x for x in events if x.get("stage")=="grouping")
                c=Calendar(clocks,cfg["transfer"]["scene"])
                r=replay(n,mask,p,"frozen-flexed",proposal,h,c,experiment=ONLY_PRIMARY,watch=inspect)
                q,=price
                yield dict(group=n,mask="".join(str(int(b)) for b in mask),phase=p,arm=tag,
                           why=q["why"],**r)
            print("sealed",n,tag,flush=True)


def effect(rows):
    book={(r["group"],r["mask"],r["phase"],r["arm"]):r for r in rows}
    expected={(n,"".join(str(int(x)) for x in b),p,a) for n,s in zip(GROUPS,SOURCES)
              for b,p,a in product(masks(s),PHASES,STAGES)}
    if len(book)!=len(rows) or set(book)!=expected or any(not x["complete"] for x in rows):
        raise ValueError("Incomplete matched controls")
    for n in (*GROUPS,"all"):
        for a in STAGES:
            cases=[r for r in rows if (n=="all" or r["group"]==n) and r["arm"]==a]
            def avg(k):
                return round(mean(r[k] for r in cases),6)
            ref=[book[r["group"],r["mask"],r["phase"],STAGES[0]] for r in cases]
            diff=[x["elapsed"]-y["elapsed"] for x,y in zip(ref,cases)]
            yield dict(group=n,stage=a,cases=len(cases),four=sum(v["first_width"]==4 for v in cases),
                       same_time=sum(abs(t)<=.0001 for t in diff),improve=sum(t>.0001 for t in diff),
                       slower=sum(t<-.0001 for t in diff),elapsed_s=avg("elapsed"),wait_s=avg("wait"),
                       with_cost_s=round(avg("elapsed")+.001*avg("cpu_ms"),6),
                       calls=avg("calls"),expired=sum(t["expired"] for t in cases),
                       reasons=" ".join(k+"="+str(v) for k,v in sorted(Counter(t["why"] for t in cases).items())))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stem",type=Path)
    ap.add_argument("--traces",type=Path)
    ap.add_argument("--freeze",type=Path)
    ap.add_argument("--read",action="store_true")
    args=ap.parse_args()
    stages=list(snapshots())
    if args.freeze:
        write(args.freeze,stages[-1][1])
    def store(name,values):
        table=list(values)
        save_table(Path(str(args.stem)+"_"+name+".csv"),table)
        for r in table:
            if r.get("group")=="all" or name=="RECOVERY":
                print(r)
    store("SUPPORT",summary(stages))
    store("RECOVERY",recoveries())
    if args.traces:
        if not args.read:
            with args.traces.open("x",encoding="utf-8") as f:
                for row in scenarios(stages,list(archive())):
                    print(json.dumps(row,allow_nan=False),file=f)
        store("CLOCKS",effect(lines(args.traces)))
