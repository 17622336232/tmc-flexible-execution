"""Price previously seen delegations ahead of the next opening, offline only."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from scripts import flexed_v8_catalog_source as past
from scripts.flexed_v8_catalog_source import shifts,lab,prepared,method
from scripts.flexed_v8_slot_series import run,digest,sealed
from scripts.flexed_v8_compare_checks import issued

train = shifts.train
PRESSURES = {80:shifts.REGIMES,87:("base",)}


def target(cut):
    return train.HOME/("earlier%d.jsonl"%cut)


@lru_cache(None)
def software():
    return past.manifest([past.runtime(),digest(Path(__file__)),digest(Path(train.__file__))])


@lru_cache(None)
def sources(cut):
    entries = [(n,j,key) for n,(_,_,j,key) in past.templates(cut).items()]
    return past.manifest([software(),cut,entries,past.training(cut)])


def tasks(cut):
    clocks,work = past.training(cut)
    for n,values in work.items():
        for m in sorted(set(values.values())):
            for i,key in enumerate(clocks):
                for j in range(2):
                    arm = method.ARMS[(i+j)%2]
                    for stress in PRESSURES[cut]:
                        if stress=="base" or stress==shifts.REGIMES[1+method.ARMS.index(arm)]:
                            yield n,m,("0100" if n in lab.sim.CAMPUS else ""),"%s/%s"%(stress,key),arm


def times(cut, stress, key, group, previous):
    if all(k.startswith("D") for k in group):
        return train.original_charge(None,"ordinary",group,previous)
    _, singles, group4 = past.training(cut)[0][key]
    offset = sum(k[0]=="S" for g in previous for k in g)
    if len(group) not in (1,4) or tuple(group) != past.PREFIX[offset:offset+len(group)]:
        raise ValueError("Different primary sequence")
    duration,write = group4 if len(group)==4 else singles[offset]
    return shifts.shift(duration,write,stress,group)


def evaluate(cut, job):
    n,_,_,phase,arm = job
    body,signal,number,_ = past.templates(cut)[n]
    if number>cut:
        raise ValueError("New answer reached training")
    def timer(task,name,group,previous):
        if name != phase or task != n:
            raise ValueError("Wrong service")
        return times(cut,*name.split("/"),group,previous)
    select = prepared.opener(software(),fixed=arm)
    def apply(*args,profile=None,intervention=None,**kw):
        if profile or intervention:
            raise ValueError("No assigned policy")
        return select(*args,**kw)
    def lookup(k):
        if k != n:
            raise ValueError("No shared opening signal")
        return signal
    with patch.object(lab.sim,"parameters",lambda _:{n:body}),patch.object(lab.sim,"signal",lookup), \
            patch.object(method,"quote",apply), past.without_opening_clock():
        r = train.execute(job,timer)
    return dict(r,prior_opening=number)


def select_row(stress, arm):
    return stress if stress==shifts.REGIMES[1+method.ARMS.index(arm)] else "base"


@lru_cache(None)
def fit(cut):
    records,timing = sealed(target(cut),list(tasks(cut)),sources(cut))
    cells = {}
    for r in records:
        n = r["task"]
        if r["prior_opening"] != past.previous(cut,n)[0] or r["prior_opening"]>cut:
            raise ValueError("An opening cannot price itself")
        if r["complete"]:
            issued(r)
            for i, (g,d,u,h) in enumerate(r["clock_receipts"]):
                if (d,u,h) != times(cut,*r["phase"].split("/"),g,r["observed"][:i]):
                    raise ValueError("Unverified history")
        key = n,r["mask"],r["phase"],r["arm"]
        if key in cells:
            raise ValueError("Repeated calibration")
        cells[key] = r
    signals,work = past.training(cut)
    blocks = defaultdict(list)
    for k,(b,_,_) in signals.items():
        blocks[b].append(k)
    compiled,rows = {},[]
    for stress in PRESSURES[cut]:
        items = []
        # Bind the entire historical service record, not just the task or
        # contextual name. A differently fitted menu has a separate key.
        clock = {k: ([shifts.shift(d,u,stress,("S",))[:2] for d,u in stream],
                     shifts.shift(*four,stress,past.PREFIX)[:2])
                 for k,(_,stream,four) in signals.items()}
        observed = past.manifest([sources(cut),clock])
        for n,duties in work.items():
            def query(m,k,a):
                return cells[n,m,select_row(stress,a)+"/"+k,a]
            def cost(m,b,a):
                return train.costs(query(m,k,a) for k in blocks[b])
            sample = [query(m,k,a) for m in sorted(set(duties.values())) for k in signals for a in method.ARMS]
            keys = {(x["initial"]["signature"],x["initial"]["price_key"]) for x in sample
                    if x["initial"].get("price_key")}
            if len(keys)!=1:
                raise ValueError("Uncontrolled training contract")
            (intent,key), = keys
            opt = past.templates(cut)[n][0][1]["flexed"].settings["policy"]
            pairs = [(i,b,cost(m,b,"stream"),cost(m,b,"survey")) for i,m in duties.items() for b in blocks]
            estimate = method.fit(intent,pairs,minimum=opt["min_rows"],resamples=opt["resamples"])
            provenance = past.manifest([observed,intent,key,[(r["arm"],r["phase"],r["mask"],
                        r["complete"],r.get("elapsed"),r["initial"].get("program")) for r in sample]])
            meta = prepared.Manifest(observed,provenance,software())
            items.append(prepared.pack(key,meta,estimate))
            verdict = method.vote(estimate,intent,opt,instrument=past.SENSOR)
            rows.append(dict(cut=cut,source=past.previous(cut,n)[0],task=n,history=stress,
                layouts=len(duties),timing_sources=len(blocks),samples=len(sample),
                failed=sum(not x["complete"] for x in sample),
                assignment_off=sum(x["initial"].get("program")!=x["arm"] for x in sample),
                selected=verdict["selected"],bound=verdict["scores"]["survey"]["gain_s"],
                risk=verdict["scores"]["survey"]["risk_delta"]))
        compiled[stress] = prepared.snapshot(items)
    if len({m.observed for m in compiled.values()})!=len(compiled):
        raise ValueError("Clock contract collision")
    return compiled,rows,timing


if __name__=="__main__":
    from functools import partial
    from time import perf_counter
    p = ArgumentParser()
    p.add_argument("cut", type=int,choices=tuple(PRESSURES))
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--report",type=Path)
    a = p.parse_args()
    if a.report:
        t = perf_counter()
        _,rows,clock = fit(a.cut)
        print("load_validate_fit_s",round(perf_counter()-t,3))
        for r in rows:
            print(r["source"],r["history"],r["selected"],r["assignment_off"],r["failed"])
        train.save(a.report,"COSTS",rows)
        train.save(a.report,"TIME",clock)
    else:
        run(target(a.cut),lambda:tasks(a.cut),partial(evaluate,a.cut),lambda:sources(a.cut),a.workers)
