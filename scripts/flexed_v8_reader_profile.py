"""Check which historical camera the real first-width decision consumes."""
from argparse import ArgumentParser
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from research.flexed_v8 import paired_choice,panel_timing
from research.flexed_v8.paired_support import supported
from research.flexed_v8.scalar_read import enabled
from research.flexed_v8.repaired_reference import canonical
from research.flexed_v8.connection import SimulatedOpening
from scripts.flexed_v8_scalar_bank import ROOT,read
from scripts.flexed_v8_terminal_window import cameras
from scripts.flexed_v8_integrated import digest,save,parameters,GROUPS
from scripts.flexed_v8_integrated_trials import trial,signal

LOCK="c0a83c66804f6badb25fce7101ebfddb8a2a94dc0ee6b4bb097f7410932e52e6"


@lru_cache(None)
def profile():
    bank=cameras()
    source=ROOT/"registration.json"
    if (digest(Path("docs/FLEXED_V8_READER_PROTOCOL.md"))!=LOCK or
          bank["source"]!=digest(source) or bank["count"]!=37):
        raise ValueError("Original camera calibration only")
    record=read(source)
    rows=[]
    for item in bank["series"]:
        n=int(item["block"].split("-")[1])
        issued=[q for q in record["jobs"] if q["block"]==n and q["section"]=="S"]
        singles=[x for q in issued if q["width"]==1 for x in q["items"]]
        all_four,=[q["items"] for q in issued if q["width"]==4]
        if (len(singles)!=4 or [x["digest"] for x in singles]!=[x["digest"] for x in all_four]
            or [x["question"] for x in singles]!=[x["question"] for x in all_four]
            or any(x["question"]["field"]!=item["field"] for x in all_four)):
            raise ValueError("Mismatched source, role or visit sequence")
        rows.append(dict(item,order=tuple(x["question"]["view"] for x in all_four)))
    return dict(bank,series=rows)


@lru_cache(None)
def prepared(cut,projected=False,empty=False):
    data=parameters(cut)
    if not projected:
        if empty:
            raise ValueError("Invalid control")
        return data
    bank=profile()
    shapes=supported(bank,4)
    if len(shapes)!=2:
        raise ValueError("Only the two qualified roles")
    out={}
    for n,(cfg,menus,offer,clock,stops,papers) in data.items():
        local={}
        for label,v in menus.items():
            if label=="original":
                local[label]=v
                continue
            flags=dict(v.settings["policy"],scalar_shapes=shapes)
            history=dict(v.history,scalar_bank=bank)
            if empty:
                history["first_streams"]=dict(order=("S1","S2","S3","S4"),series=(),network=None)
            local[label]=replace(v,settings=dict(v.settings,policy=flags),history=history)
        out[n]=cfg,local,offer,clock,stops,papers
    return out


class StopBeforeReading(Exception):
    pass


def quote(n,cut,projected=False,level="ordinary"):
    table=prepared(cut,projected,level=="no-base")
    start=paired_choice.first_batch
    out=dict(task=n,history_cut=cut,test=level,requested=projected)
    def hook(stack,r):
        def record(*args,**kw):
            plan,frame,schema,costs,options,scope=args
            q=start(*args,**kw)
            field=schema.name(plan.order[0])
            source=panel_timing.comparison_series(plan,costs.prior)
            panel=[t for t in source if t["field"]==field]
            actual=enabled(r,field)
            target=costs.prior.get("camera_shapes",{}).get(field)
            compatible=sum(t.get("shape")==target for t in panel)
            chosen=q.get("scores",{}).get("together",{})
            out.update(field=field,compact=actual,panels=len(panel),matching=compatible,
                    paired=q.get("blocks"),width=4 if q["selected"]=="together" else 1,
                    reason=q["why"],signal=q.get("connection",{}).get("reason"),
                    gain_s=chosen.get("gain_s"),risk=chosen.get("risk_delta"),
                    proof=all(q.get(k,{}).get("ok") for k in ("proof","reference","stream")),
                    observed=len(r.ledger.facts),source_id=canonical([
                    (x["block"],x.get("shape"),x["each"],x["together"]) for x in panel]),
                    cpu_ms=q["compute_s"]*1000)
            raise StopBeforeReading()
        stack.enter_context(patch.object(paired_choice,"first_batch",record))
    with patch("scripts.flexed_v8_integrated_trials.signal",return_value=(
                SimulatedOpening(.01) if level=="other-opening" else signal(n))):
        try:
            trial((n,"1000","0110" if n in (82,84,86) else "","ordinary","flexed"),
                   None,observe=hook,table=table)
        except StopBeforeReading:
            return out
    raise ValueError("First observation was not isolated")


def cases():
    for cut in (80,87):
        for n in GROUPS:
            baseline=quote(n,cut)
            target=quote(n,cut,True)
            yield baseline
            yield target
            if target["compact"]:
                for level in ("no-base","other-opening"):
                    yield quote(n,cut,True,level)


def run(prefix):
    prefix.parent.mkdir(parents=True,exist_ok=True)
    rows=list(cases())
    save(prefix,"PROFILE",[{k:v for k,v in r.items() if k not in ("source_id","cpu_ms")} for r in rows])
    save(prefix,"COST",[dict(task=r["task"],cut=r["history_cut"],probe=r["test"],
           sensor=r["requested"],cpu_ms=r["cpu_ms"]) for r in rows])
    print(len(rows),"mismatched",sum(v["matching"]!=v["panels"] for v in rows))
    for v in rows:
        if v["compact"] and v["test"]=="ordinary":
            print(v["history_cut"],v["task"],v["panels"],v["matching"],v["reason"],v["gain_s"])
    for v in rows:
        if v["width"]==4 and not v["proof"] or v["observed"]:
            raise ValueError("Unsupported issue")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    run(p.parse_args().prefix)
