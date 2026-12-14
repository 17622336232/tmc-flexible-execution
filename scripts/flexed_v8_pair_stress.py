"""Price transportability checks on two frozen rolling snapshots.

Separate ask position from actual instrument identity. Independently
reconstruct the paired formula from events, then stress sparse supports,
image count and the setup and timing of an added recovery question.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean

from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import State
from research.flexed_v8.landed_order import choose
from scripts.flexed_v8_double_reads import clocks
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_packet_replay import verified
from scripts.flexed_v8_diagnostics import write


def annotate(h):
    out=[]
    for row in h["read_pairs"]:
        d=BASE/row["layout"]/row["block"]
        files=verified(d)
        def sealed(name):
            f=files("private/robot/"+name+".jsonl")
            if digest(f)!=h["sources"][str(f)]:
                raise ValueError("Mixed read history")
            return lines(f)
        first=row["call"]
        service=sealed("model_calls")
        log=sealed("scheduler")
        prior,=[r for r in log if r["event"]=="receipt" and r["call"]==first-1]
        block=service[first-1:first-1+len(row["times"])]
        observed=[x["input"]["geometry"]["station"] for x in block]
        other,=[k for k in prior["remaining"] if k!=observed[0]]
        if (observed[0] not in prior["remaining"] or not other.startswith("D") or
                observed!=[observed[0],other][:len(observed)] or not len(block)==len(row["times"]) or
                row["images"]!=[len(q["image_sha256"]) for q in block]
                or row["times"]!=[q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"] for q in block]):
            raise ValueError("Changed historical pair identity")
        out.append(dict(row,observed=observed,other=other))
    return out


def folded(buckets,adverse,fee):
    """An additional wholly adverse layout after each whole-layout deletion."""
    return min(mean([mean(v) for key,v in buckets.items() if key!=omit]+[adverse])
                for omit in [None]+sorted(buckets))-3*fee


def quantify(rows,quote,photos,opt,suggested,other,shape=(),*,direction=False):
    groups=defaultdict(lambda:defaultdict(list))
    subset=[]
    all_first=[]
    photo_low=min(photos)
    photo_high=max(photos)
    fee=opt["compute_ms"]/1000.
    identities={suggested,other}
    for row in rows:
        if shape and tuple(row["images"])!=tuple(shape[:len(row["images"])]):
            continue
        same=set((row["observed"][0],row["other"]))==identities
        if direction and not same:
            continue
        subset.append(row)
        g=row["layout"]
        if row["status"]!="complete":
            # Every in-scope interruption remains charged on both sides.
            for label in ("slot","exchange","archived","any_origin","mapped"):
                groups[label][g].append(0.)
            continue
        a,b=row["times"]
        all_first.append(a)
        def difference(first,second):
            # Give all available inter-ID travel credit to the reference.
            baseline=quote["reference_floor"]+photo_low+first+second-first
            baseline=max(first+second,baseline)
            actual=quote["transfer_high"]+photo_high+first+second
            credit=min(quote["credited_leg"],max(0.,second-2*fee))
            return quote["access_and_return"]+baseline-actual+credit
        def same_slot(t):
            return (quote["access_and_return"]+max(0.,quote["reference_floor"]+photo_low-t)
                -quote["transfer_high"]-photo_high+min(quote["credited_leg"],max(0.,t-2*fee)))
        ab=difference(a,b)
        ba=difference(b,a)
        groups["slot"][g].append(same_slot(a))
        groups["exchange"][g].append(ab)
        groups["archived"][g].append(min(same_slot(a),ab))
        groups["any_origin"][g].append(min(same_slot(a),same_slot(b),ab,ba))
        # Map by device only within an observed match of *both* instruments.
        # Otherwise leave both possible assignments in the adverse set.
        assigned=(ab if row["observed"][0]==suggested else ba) if same else min(ab,ba)
        groups["mapped"][g].append(min(same_slot(a),assigned))
    complete=[v for v in subset if v["status"]=="complete"]
    exact=[v for v in complete if set(v["observed"])==identities]
    valid_layouts={v["layout"] for v in complete}
    result=dict(shape=shape,exact_only=direction,total=len(subset),layouts=len({v["layout"] for v in subset}),
          interruptions=len(subset)-len(complete),distinct_complete=len(valid_layouts),
          usable=len(valid_layouts)>=max(4,opt["min_rows"]),exact=len(exact),
          exact_layouts=len({v["layout"] for v in exact}),
          exact_orders=dict(Counter(">".join(v["observed"]) for v in exact)))
    if not complete:
        return result
    extra=quote["extra_layout_s"]
    result["values"]={k:folded(v,extra,fee) for k,v in groups.items()}
    result["repair"]={}
    for label,amount in (("none",0.),("one_typical",mean(photos)+mean(all_first)),
                           ("one_full",opt["photo_bound"]+opt["service_bound"])):
        result["repair"][label]={k:folded(groups[k],extra-amount,fee) for k in ("archived","any_origin")}
    return result


def study(group,path):
    reg=BASE/group/"registration.json"
    cfg=read(reg)
    policy=dict(cfg["config"]["policy"],price_future_order=True,pair_read_clocks=True,
                price_directed_parts=False,uniform_pair_policy=True)
    h=read(path)
    if (any(str(BASE/group)+"/" in k for k in h["sources"]) or
            any(row["layout"]>=group for row in h["read_pairs"])):
        raise ValueError("Future source")
    old=Path(cfg["config"]["history"])
    if digest(old)!=cfg["files"][str(old)]:
        raise ValueError("Prior registration differs")
    if path!=old and h["sources"].get(str(old))!=digest(old):
        raise ValueError("History is outside registered pool")
    sites=tuple("S%d"%i for i in range(1,7))
    g=dict(cfg["goals"],H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
    s=State(sites,{k:k in ("S3","S6") for k in sites},"S4",0.,683.,11,4,212.)
    quote=choose(s,"D3",g,h,policy,"flexed")["price"]
    if "credited_leg" not in quote:
        raise ValueError("Not an archived conditional forecast")
    rows=annotate(h)
    if len(rows)!=len(h["two_released"]):
        raise ValueError("Missing earlier observations")
    def price(shape=(),exact=False):
        return quantify(rows,quote,h["photos"],policy,"D3","D6",shape,direction=exact)
    estimates=dict(pooled=price(),three=price((3,3)),four=price((3,4)),
                   actual_pair=price(exact=True),pair_three=price((3,3),True))
    if abs(estimates["pooled"]["values"]["archived"]-quote["gain_s"])>1e-8:
        raise ValueError("Formula reconstruction changed")
    return dict(before=group,history=digest(path),positions=rows,estimates=estimates,
         cost_inputs={k:v for k,v in quote.items() if k not in ("grouped","sensitivities")})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("before17",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    cfg=read(BASE/"row-dev18"/"registration.json")["config"]
    results=[study("row-dev17",a.before17),study("row-dev18",Path(cfg["history"]))]
    write(a.out,dict(program=digest(Path(__file__)),results=results,
         scope="Controlled S4 cut with D3 suggested and D6 also granted. Unmeasured repair and reversal costs "
               "are sensitivity assumptions. Do not reuse this experiment as an unseen effect."))
    for r in results:
        for label,v in r["estimates"].items():
            print(r["before"],label,v["total"],v["distinct_complete"],v["exact"],v["exact_layouts"],
              {name:round(value,3) for name,value in v.get("values",{}).items()})
        print(r["estimates"]["pooled"]["repair"])
