"""Full event execution under two fresh layouts' observed service burdens.

Only latency, not the answer, is a stimulus. Origin-specific instrument
differences and timing gaps prevent exact counterfactual identification.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8 import paired_choice
from scripts import flexed_v8_mission_transfer as transfer
from scripts.flexed_v8_stage_control import StageCamera
from scripts.flexed_v8_mission_results import sources,clock_rows
from scripts import flexed_v8_matched_programs as robust
from scripts.flexed_v8_context_measure import save
from scripts.flexed_v8_integrated_report import controls,compare
from scripts.flexed_v8_mission_protocol import BASE,digest
from research.flexed_v8.referee import lines

LOCK="d391ff34fcbcaa03b2acf7c07161d58d114738f26300db69c57e67beec5fd43b"
SITES=tuple("S%d"%x for x in range(1,5))
ARMS=("flexed","deployed","srdrone","typefly")
BLOCKS={83:("one-response","with-confirmation"),
        86:("clock-first","clock-second","clock-third")}


def timing(rows):
    v={}
    for r in rows:
        if r["method"]=="original":
            continue
        n=int(r["group"][-2:])
        jobs=lines(BASE/r["group"]/r["method"]/"private/robot/model_calls.jsonl")
        clocks=list(clock_rows(r))
        series=[]
        for q,t in zip(jobs[1:],clocks[1:]):
            j=q["input"]
            ids=j.get("question_photos",())
            names=tuple(x["view"] for x in ids)
            if not names or any(not k.startswith("S") for k in names):
                break
            if (not r["passed"] or q.get("error") or
                   not 0<t["write_s"]<=t["seconds"]<=q["wall_seconds"]+1.e-5 or
                   not isfinite(q["wall_seconds"]) or q["wall_seconds"]>45):
                raise ValueError("Ineligible clock")
            prep=q["wall_seconds"]-t["seconds"]
            current=j.get("current_image_id")==ids[-1]["image_id"]
            series.append((names,(q["wall_seconds"],t["write_s"]+max(prep,0.)),
                           t["role"],current,t["admitted"]))
        v[n,r["method"]]=series
    separate=v[95,"flexed"]
    packed=v[95,"srdrone"]
    if (len(separate)!=4 or any(u!=(a,) or role!="sensor" or not current or admitted!=a
         for a,(u,_,role,current,admitted) in zip(SITES,separate))
         or len(packed)!=2 or packed[0][2:]!=("sensor",False,"") or
         packed[1][2]!="confirm" or any(a[0]!=SITES for a in packed)
         or set(packed[1][-1].split())!=set(SITES)):
        raise ValueError("Unexpected issue and confirmation receipt")
    tapes={}
    for label,penalty in zip(BLOCKS[83],(0.,packed[1][1][0])):
        tapes[83,label]=(dict((q,t)for q,t,*_ in separate),packed[0][1],penalty)
    for label,method in zip(BLOCKS[86],("flexed","typefly","srdrone")):
        (keys,clock,role,current,admitted),=v[96,method]
        if (keys!=SITES or role!="sensor" or not current or set(admitted.split())!=set(SITES)):
            raise ValueError("Incompatible campus measurement")
        tapes[86,label]=({},clock,0.)
    return tapes


def setup():
    doc=Path("docs/FLEXED_V8_SERVICE_BURDEN.md")
    if digest(doc)!=LOCK:
        raise ValueError("Changed burden test")
    subset,omitted=transfer.supported()
    data=timing(sources((95,96)))
    base=transfer.fingerprint(subset,omitted)
    return data,sha256("".join((base,LOCK,digest(Path(__file__)),
                    digest(Path(robust.__file__)),digest(Path(paired_choice.__file__)))).encode()).hexdigest()


def confirmation(cam,added):
    """A second reservation *after* the first window closes, before release.

    Preserve the single logical question and do not create a second answer.
    The second reservation is debited before any subsequent decision.
    A gap after the end of service is not eligible for this exact stress.
    """
    ix=[i for i,(_,_,tag,j) in enumerate(cam.env.spans) if tag=="model" and j==cam.calls]
    if len(ix)!=1 or not 0<added<=45. or cam.request_budget.limit<=cam.calls:
        raise ValueError("Not a single funded service")
    i=ix[0]
    a,b,kind,j=cam.env.spans[i]
    if abs(cam.env.now-b)>1.e-6:
        raise ValueError("An unfinished operation outlived the initial response")
    cam.request_budget.limit-=1
    cam.env.spans[i]=(a,b+added,kind,j)
    cam.env.now=b+added
    cam.ends[j]=cam.env.now
    cam.wall_seconds+=added


def agenda():
    for k in BLOCKS:
        for job in transfer.tasks((k,)):
            if job[-2:]!=("ordinary","flexed"):
                continue
            for label in BLOCKS[k]:
                for method in ARMS:
                    yield job,label,method


def cell(job,label,method,tape):
    singles,group,extra=tape
    service=transfer.original
    raw=StageCamera.request
    trace=[]
    def instrument(parent):
        class Timed(parent):
            cursor=()
            question=()
            def request(self,prompt,data,images):
                self.question=tuple(k["view"] for k in data.get("question_photos",()))
                try:
                    return super().request(prompt,data,images)
                finally:
                    self.question=()

            def slot(self):
                if self.calls==1:
                    return super().slot()
                key=tuple(getattr(self.dispatch_signal,"sites",()) or self.question)
                if not key:
                    raise ValueError("Question scope unavailable")
                apply=self.cursor+key==SITES[:len(self.cursor)+len(key)]
                pair=group if apply and key==SITES else singles.get(key) if apply else None
                self.cursor+=key
                saved=self.periods
                if pair:
                    self.periods=pair+pair
                try:
                    end=super().slot()
                    trace.append(dict(keys=key,sourced=bool(pair),extra=0.,
                                      dur=end-self.starts[self.calls],start=self.starts[self.calls]))
                    return end
                finally:
                    self.periods=saved
        return Timed
    def release(cam,prompt,data,images):
        key=tuple(k["view"] for k in data.get("question_photos",()))
        if key==SITES and extra:
            if len(trace)!=1 or trace[0]["keys"]!=SITES or not trace[0]["sourced"]:
                raise ValueError("Not an opening packet")
            confirmation(cam,extra)
            trace[-1]["extra"]=extra
        return raw(cam,prompt,data,images)

    chooser=robust.decide if method=="flexed" else paired_choice.first_batch
    with patch.object(service,"Camera",instrument(service.Camera)), \
         patch.object(service,"Instrument",instrument(service.Instrument)), \
         patch.object(paired_choice,"first_batch",chooser),patch.object(StageCamera,"request",release):
        arm="flexed" if method=="deployed" else method
        r=transfer.cell(job[:-1]+(arm,))
    add=sum(int(x["extra"]>0) for x in trace)
    actual_calls=r.get("calls",0)
    if r["complete"] and (r["observed"]!=[list(x["keys"]) for x in trace] or
            r["calls"]+add>14 or r["elapsed"]>720. or r["travel"]>240 or
            not r["reviewed"] or r["legs"][-1]!="H" or add>1):
        raise ValueError("Unaccounted event")
    return dict(r,arm=method,burden=label,virtual_extra=add,extra_s=sum(x["extra"] for x in trace),
                logical=actual_calls,timed=sum(x["sourced"] for x in trace),
                altered_prefix=sum(not x["sourced"] and x["keys"][0].startswith("S") for x in trace))
def run(path):
    start=perf_counter()
    scopes,version=setup()
    with path.open("x") as output:
        for job,label,method in agenda():
            row=cell(job,label,method,scopes[job[0],label])
            if row["actual_requests"]:
                raise RuntimeError("Actual dispatch prohibited")
            print(json.dumps(dict(row,build=version),allow_nan=False),file=output,flush=True)
    print("offline",digest(path),perf_counter()-start)


def report(path,prefix):
    data=lines(path)
    table,version=setup()
    if (len(data)!=len(list(agenda())) or any(transfer.identity(row)!=job[:-1]+(method,)
            or row["burden"]!=label or row["build"]!=version
            for row,(job,label,method) in zip(data,agenda()))):
        raise ValueError("Changed burden panel")
    print("failures",Counter((r["arm"],r.get("reason")) for r in data if not r["complete"]))
    records=[]
    for n,group in BLOCKS.items():
        for label in group:
            rows=[v for v in data if v["task"]==n and v["burden"]==label]
            keys=[j[:-1]+(m,) for j,k,m in agenda() if j[0]==n and k==label]
            checks=list(controls(rows,schedule=lambda:keys,treatments={"flexed":{},"deployed":{}}))
            if any(x["without_overrun"]>1 for x in checks):
                raise ValueError("Hidden-state sensitivity")
            charged=[dict(v,calls=v["logical"]+v["virtual_extra"]) if v["complete"] else v for v in rows]
            scores=compare(charged,modes=ARMS,reverse=())
            for s in scores:
                if s["clock"]!="all" or s["task"]!=n:
                    continue
                arm=s["arm"]
                entries=[r for r in rows if r["arm"]==arm]
                out=dict(s,burden=label,opening=transfer.ASSIGN[n],
                         confirmation_count=sum(r["virtual_extra"] for r in entries),
                         synthetic_later=sum(r["altered_prefix"] for r in entries),
                         services_with_clock=sum(r["timed"] for r in entries))
                records.append(out)
                if s["weight"]=="design":
                    print(label,arm,s["delivered"],round(s["total_s"],2),s["clipped"],out["synthetic_later"])
    save(prefix,"TABLE",records)
    save(prefix,"CLOCK",[dict(task=k,burden=label,role="-".join(key),seconds=t,write=u,
                 extra_s=extra if key==SITES else 0.)for (k,label),(single,group,extra) in table.items()
                 for key,(t,u) in list(single.items())+[(SITES,group)]])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--read",type=Path)
    args=p.parse_args()
    if args.read:
        report(args.path,args.read)
    else:
        run(args.path)
