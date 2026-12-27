"""Replay accepted room/warehouse attachments, then intervene only on their validity."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from research.flexed_v8.evidence import Photo,Ledger,inspect_contract
from research.flexed_v8.referee import where,lines,read
from research.flexed_v8.history import digest
from scripts.flexed_v8_context_measure import save

LOCK="d062b2e4d8c4fdd3fe91785b0eb8d9f325e22bcecf64b8f6594d448a11f1b58c"
BASE=Path("outputs/flexed-v8")


def roots():
    for i in range(1,10):
        folder=BASE/(("warehouse-v8-" if i in (3,4) else "matched-v8-")+"%02d"%i)
        for root in sorted(folder.glob("*/flexed/private/robot")):
            yield i,root.parents[2].name,root


def replay(block,name,folder):
    warehouse=block in (3,4)
    degrees=40 if warehouse else 90
    origin=read(folder.parent.parent/"result.json")["anchor"]
    sent=lines(folder/"model_calls.jsonl")
    log=lines(folder/"flex.jsonl")
    dispatched=[v for v in log if v["event"]=="bound-service"]
    returned=[v for v in log if v["event"]=="service-return"]
    task=sent[0]["input"]["authorized_task"]
    control=inspect_contract(task,degrees)
    if dispatched and len(dispatched)!=len(sent) or dispatched and control is None:
        raise ValueError("Unregistered call")
    book=Ledger(control,dispatched[0]["binding"]["epoch"]) if dispatched else None
    passed=0
    for i,job in enumerate(sent):
        data=job["input"]
        ids=[item["image_id"] for item in data["recent_images"]]+[data["current_image_id"]]
        row=dict(block=block,form=name,source="warehouse" if warehouse else "room",
                 turn=i+1,attachments=len(ids),bound=bool(book),failed=bool(job.get("error")),
                 accepted=0,changed=0,offered=0,covered=False)
        if (data["authorized_task"]!=task or job["model"]!="gpt-6.1-terra" or
                job["reasoning_effort"]!="medium" or len(ids)!=len(set(ids)) or len(ids)!=len(job["image_sha256"])):
            raise ValueError("Changed role or task")
        photos=[]
        issue=job["dispatched_monotonic_seconds"]
        end=job["return_monotonic_seconds"]
        for img,sig in zip(ids,job["image_sha256"]):
            meta=read(folder/(img+".json"))
            if (meta["sha256"]!=sig or digest(folder/(img+".jpg"))!=sig or meta["ros_stamp"]>issue
                    or not 0<=issue<=end):
                raise ValueError("Exposure did not support this request")
            if book:
                photos.append(Photo(img,where(meta,origin,degrees),sig,meta["ros_stamp"],book.epoch))
        if not book:
            yield row,None
            continue
        orig=dispatched[i]["binding"]
        if orig["at"]>issue:
            raise ValueError("Retroactive authority")
        binding=book.bind(photos,orig["at"],book.epoch)
        if (not binding or tuple(orig["allowed"])!=binding["allowed"]
                or binding["attachments"]!=orig["attachments"]):
            raise ValueError(("Rebuild mismatch",block,name,i))
        if row["failed"]:
            yield row,None
            continue
        active=returned[passed]
        tic=active["receipt_clock"]
        if tic<end:
            raise ValueError("Unobserved service")
        passed+=1
        before=deepcopy(book)
        accepted=book.accept(binding,job["output"],tic,book.epoch)
        if accepted!=active["accepted"] or sorted(book.conflict)!=active["conflicts"]:
            raise ValueError(("Acceptance drift",block,name,i,accepted,active["accepted"]))
        row.update(accepted=len(accepted),offered=len(book.offers),covered=control.covered(book.facts),
                   changed=len(set(accepted)-set(before.facts)))
        yield row,(before,binding,job["output"],tic,deepcopy(book),tuple(accepted))
    if passed!=len(returned):
        raise ValueError("Dropped successful services")


def reachable(contract,field):
    # Independent definition by backtracking each premise, including
    # dependencies whose truth has the opposite requested polarity.
    def visit(name):
        if name==field:
            return True
        q=contract.fields[name]
        return bool(q.gate and visit(q.gate[0]))
    return {q.name for q in contract.work if visit(q.name)}


def interventions(meta,item,mode):
    before,receipt,reply,t,after,accepted=item
    for name in accepted:
        impact=reachable(after.contract,name)
        required=set(after.facts)-impact
        for phase in ("before-receipt","before-delivery"):
            during=phase=="before-receipt"
            test=deepcopy(before if during else after)
            notice=.5*(receipt["at"]+t) if during else t+.001
            if mode=="field":
                test.revise({name:notice},notice,test.epoch)
            elif mode=="clear":
                test.bind([],notice,"reset")
            elif mode!="unchanged":
                raise ValueError("Unknown comparison")
            if during:
                test.accept(deepcopy(receipt),deepcopy(reply),t,test.epoch)
            names=set(test.facts)
            keep=sum(x in required and test.facts.get(x)==after.facts[x] and
                     test.sources.get(x)==after.sources[x] for x in names)
            pic=after.sources[name][0]
            same=sum(after.sources[x][0]==pic for x in required)
            yield dict(block=meta["block"],form=meta["form"],turn=meta["turn"],
                index=list(after.contract.fields).index(name),phase=phase,mode=mode,valid=len(required),
                affected=len(impact.intersection(after.facts)),retained=keep,stale=len(names-required),
                same_picture=same,lost=len(required)-keep,exact=names==required and keep==len(names))


def measure(prefix,updated):
    if digest(Path("docs/FLEXED_V8_REFRESH_PROTOCOL.md"))!=LOCK:
        raise ValueError("Append a new protocol first")
    study=[]
    outcomes=[]
    for pos in roots():
        for record,item in replay(*pos):
            study.append(record)
            if item:
                for arm in (("field",) if updated else ("unchanged","clear")):
                    outcomes.extend(interventions(record,item,arm))
    if len(study)!=44 or len(list(roots()))!=17:
        raise ValueError("Incomplete natural archive")
    print("attempts",len(study),"registered",sum(r["bound"] for r in study),
          "failed",sum(r["failed"] for r in study),"accepted",sum(r["accepted"] for r in study))
    for arm in sorted({v["mode"] for v in outcomes}):
        sub=[v for v in outcomes if v["mode"]==arm]
        print(arm,len(sub),{k:sum(v[k] for v in sub) for k in
            ("valid","affected","retained","stale","same_picture","lost","exact")})
    save(prefix,"RECEIPTS",study)
    save(prefix,"CHANGES",outcomes)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("prefix",type=Path)
    parser.add_argument("--updated",action="store_true")
    args=parser.parse_args()
    measure(args.prefix,args.updated)
