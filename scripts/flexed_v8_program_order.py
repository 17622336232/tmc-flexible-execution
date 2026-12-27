"""Classify complete initial controller programs before reading actual outcomes."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
from functools import lru_cache
import json
from scripts.flexed_v8_notice_history import FULL
from scripts.flexed_v8_stage_bank import root,read,digest,lines,layout_checks
from scripts.flexed_v8_mixed_results import filled,problem,GROUPS
from scripts.flexed_v8_bundle_control import sensor,Instrument,execute,engine
from scripts.flexed_v8_program_control import entry
from scripts.flexed_v8_live_slots import study,controls
from scripts.flexed_v8_context_measure import save

LOCK="78d6a9183c83830362edde1fe6e995beeac2182c87fa73fe62ba1bdf98a2905a"
ARMS=("srdrone","typefly")
TERMS=("instruction","transfer","execution_scope","local_photography","motion_budget",
       "max_sends","deadline","per_arm","per_request","model","effort","count","study")
SITES=("S1","S2","S3","S4")
ROLES=("immediate","stream-asc","stream-desc","batch-asc","batch-desc")


@lru_cache(None)
def config(n):
    c=read(root(n)/"registration.json")["config"]
    layout_checks(root(n),c)
    return c


def contracts():
    if digest(Path("docs/FLEXED_V8_PROGRAM_ORDER_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed contract")
    attached=set()
    for k in GROUPS:
        target=study(k)
        if target!=config(k):
            raise ValueError("Missing target")
        for n in FULL:
            source=config(n)
            if source["instruction"]==target["instruction"]:
                if n in attached:
                    raise ValueError("Overlapping instruction")
                attached.add(n)
                yield k,n,tuple(t for t in TERMS if source.get(t)!=target.get(t))


def stimuli(schema):
    """Counterfactual unit tests. The planner sees only the returned subset."""
    for bits in product("01",repeat=len(SITES)):
        v="".join(bits)
        if getattr(schema,"single_target",False) and v.count("1")!=1:
            continue
        if getattr(schema,"collective",False) and "1" not in v:
            continue
        # Check both secondary outcomes at each required Boolean observation.
        two=schema.name("D1") in ("fixture","extinguisher_present")
        for x in product("01",repeat=v.count("1") if two else 0):
            fields=iter(x)
            other="".join(next(fields) if k=="1" else "0" for k in v) if two else ""
            yield v,other


def order(mode,mask):
    questions=[]
    if mode=="immediate":
        for i,z in enumerate(mask,1):
            questions.append(["S%d"%i])
            if z=="1":
                questions.append(["D%d"%i])
        return questions
    if mode=="named":
        hit=mask.index("1")+1
        return [[k] for k in SITES[:hit]]+[["D%d"%hit]]
    if mode not in ROLES:
        raise ValueError("Unknown control")
    front=[list(SITES)] if mode.startswith("batch") else [[k] for k in SITES]
    tail=[["D%d"%i] for i,z in enumerate(mask,1) if z=="1"]
    return front+(tail[::-1] if mode.endswith("desc") else tail)


def modes(schema):
    if getattr(schema,"single_target",False):
        return ("named",)
    if getattr(schema,"collective",False):
        return ROLES[1:]
    return ROLES


def assignment():
    cache=filled()
    scenarios={}
    offers={}
    jobs=[]
    for k,n,diff in contracts():
        if k not in scenarios:
            scenarios[k]=problem(k,cache)
        schema=controls(scenarios[k][0][0])["inspection"]
        for arm in ARMS:
            offers[n,arm]=entry(n,arm,protocol=config)
            for b,f in stimuli(schema):
                jobs.append((k,n,arm,b,f))
    return scenarios,offers,jobs


def exercise(job,scenario,program,interp):
    k,n,a,b,f=job
    seen={}
    active=sensor(Instrument,b,f,seen)
    class Record(active):
        def request(self,prompt,data,images):
            tags.append([v["view"] for v in data.get("question_photos",[])])
            return super().request(prompt,data,images)
    tags=[]
    try:
        opt=(*scenario[:3],{a:program})
        raw=execute(opt,b,"ordinary",a,interp,instrument=Record)
        ok=(raw["complete"] and seen.get("reviewed") and seen["observed"]==tags and
             not raw["thin"] and not raw["missing"] and raw["legs"][-1]=="H")
        status="ok" if ok else raw.get("reason","unfinished")
    except (RuntimeError,ValueError,AssertionError,TimeoutError,KeyError,IndexError) as e:
        ok=False
        status=type(e).__name__+":"+str(e)[:126]
    return dict(template=k,task=n,arm=a,signal=b,fixture=f,checked=bool(ok),
                kind=status,asked=tags,actual_requests=0)


def key(v):
    return tuple(v[k] for k in ("template","task","arm","signal","fixture"))


def run(path,resume):
    scenarios,offers,jobs=assignment()
    print("Registered positions",len(jobs),flush=True)
    rows=lines(path) if resume else []
    if [key(x) for x in rows]!=jobs[:len(rows)]:
        raise ValueError("Wrong job prefix")
    if len(rows)<len(jobs):
        process=engine()
        try:
            with path.open("a" if resume else "x") as f:
                for job in jobs[len(rows):]:
                    r=exercise(job,scenarios[job[0]],offers[job[1:3]],process)
                    print(json.dumps(r,allow_nan=False),file=f,flush=True)
        finally:
            process.close()
    result=list(classify(lines(path)))
    print("digest",digest(path),Counter(x["policy"] for x in result))
    print("missing",sum(x["unknown"] for x in result),flush=True)
    save(path.with_suffix(""),"ROLES",result)


def classify(rows):
    groups=defaultdict(list)
    actual=[]
    for r in rows:
        if r["actual_requests"]:
            raise ValueError("Unexpected remote use")
        groups[r["task"],r["arm"]].append(r)
        actual.append(key(r))
    expected=[]
    output=[]
    for k,n,diff in contracts():
        schema=controls(study(k))["inspection"]
        for arm in ARMS:
            cells=groups[n,arm]
            grid=list(stimuli(schema))
            expected.extend((k,n,arm,b,f) for b,f in grid)
            support=list(modes(schema))
            for x in cells:
                if x["checked"]:
                    support=[s for s in support if order(s,x["signal"])==x["asked"]]
            missing=sum(not x["checked"] for x in cells)
            qualified=support[0] if len(support)==1 and not missing else "other"
            output.append(dict(template=k,task=n,arm=arm,compatible=not diff,terms=" ".join(diff),
                  cases=len(cells),unknown=missing,policy=qualified,consistent=" ".join(support)))
    if expected!=actual:
        raise ValueError("Unverified program coverage")
    return output


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    run(args.path,args.resume)
