"""V8 lower bound when a separate *additional* reader has no accepted answer.

An adverse comparison of empirical windows, not a qualification. With no
identified mixture the implementation continues to decline the intervention.
"""
from argparse import ArgumentParser
from dataclasses import replace
from math import fsum
from pathlib import Path
from unittest.mock import patch
from research.flexed_v8 import paired_choice,panel_timing as pt
from research.flexed_v8.experience import Sample,windows,layout_stress
from scripts.flexed_v8_reader_profile import prepared,trial,StopBeforeReading,save,LOCK,digest
from scripts.flexed_v8_forward_history import index
from scripts.flexed_v8_integrated import lines,root


def observed():
    if digest(Path("docs/FLEXED_V8_READER_PROTOCOL.md"))!=LOCK:
        raise ValueError("Different scope")
    table=prepared(87)
    record={}
    original=paired_choice.first_batch
    def before(*args,**kw):
        q=original(*args,**kw)
        record.update(args=args,choice=q,kw=kw)
        raise StopBeforeReading()
    with patch.object(paired_choice,"first_batch",before):
        try:
            trial((82,"0000","0110","ordinary","flexed"),None,table=table)
        except StopBeforeReading:
            return record
    raise ValueError("No observed first offer")


def basis():
    experiment=observed()
    plan,f,schema,costs,opt,scope=experiment["args"]
    subject=pt.group_kind(plan,schema)
    h=list(pt.comparison_series(plan,costs.prior))
    if (experiment["choice"]["why"]!="incomplete-transport-support" or
              experiment["choice"]["connection"]["reason"]!="few-complete-streams" or
              not pt.checks(plan,schema,opt,scope,f) or experiment["kw"].get("delayed")):
        raise ValueError("Unexpected activation")
    standard=[]
    affected=[]
    for row in h:
        if row["field"]!=subject or not row["together"]:
            standard.append(row)
            continue
        uncertain=[x for x in row["each"] if pt.typed(x) and x["status"]=="unresolved"]
        if not uncertain:
            standard.append(row)
            continue
        single,=uncertain
        linked=[x for x in row["each"] if x not in uncertain]
        joint,=row["together"]
        good,=[x for x in linked if pt.typed(x)]
        if (row["disagreement"] or not pt.typed(joint) or not pt.valid_shape(joint,1,opt["service_bound"])
           or not pt.valid_shape(good,4,opt["service_bound"]) or joint["values"]!=good["values"]
           or pt.releases(plan,schema,joint["values"]) or single["values"]
           or len(single["duration"])!=1 or single["observations"][0]["outcome"]):
            raise ValueError("No independent complete support for an empty tail")
        affected.append((row["block"],single,joint,good))
        standard.append(dict(row,each=linked))
    block,missing,alternative,witness=affected[0]
    if len(affected)!=1 or index(block)!=82:
        raise ValueError("Only the previously registered interrupted reference")
    jobs=lines(root(82)/"typefly/private/robot/model_calls.jsonl")
    failed=jobs[2]
    if (jobs[1]["return_monotonic_seconds"]-jobs[1]["dispatched_monotonic_seconds"]
        !=missing["duration"][0] or not failed.get("error") or failed["error"]["code"]!="timeout"
        or failed["image_sha256"]!=jobs[1]["image_sha256"]):
        raise ValueError("The separate timeout was not verified")
    # Do not send this subset to the controller. Price the complete support
    # directly with the original functions. No failure is discarded below.
    values,proof=pt.historical_pairs(standard,subject,opt["min_rows"],uniform=True)
    if proof["blocks"]!=4 or proof["incomplete_reference"] or len(values)!=4:
        raise ValueError("Insufficient matched support")
    answer=experiment["choice"]
    if not all(answer.get(k,{}).get("ok") for k in ("reference","stream","proof")):
        raise ValueError("Missing joint plan")
    cal=pt.Calendar(plan,schema,f,costs,dict(opt,strict_tail_support=True,support_groups=True),0.)
    worlds=list(plan.active_bits({}))
    sweep,_=pt.order_for_both(plan,cal,worlds,replace(f,seconds=f.seconds-opt["compute_ms"]*.001),
                                       {},float("inf"))
    other=replace(sweep,batch=True)
    by={}
    for w in worlds:
        k=sum(w[q] for q in plan.order)
        adj,risk=pt.policies(plan,sweep,other,cal,w)
        old=by.get(k,(adj,0.))
        by[k]=min(old[0],adj),max(old[1],risk)
    if min(x for x,_ in by.values())<0:
        raise ValueError("Extra cost beyond group time for an unknown result")
    legs=tuple(answer["front_legs"])
    prices=[]
    for b,x,y,mass in values:
        count=pt.releases(plan,schema,y["values"])
        if count!=pt.releases(plan,schema,x["values"]):
            raise ValueError("Different releases")
        # Keep any less favourable certified continuation.
        gain=pt.difference(pt.direct_sample(x,plan,schema,opt,None),y,legs,*by[count])[0]
        prices.append(Sample(str(index(b)),b,max(sum(x["duration"]),sum(y["duration"])),
                               (gain,),weight=mass))
    adverse=Sample("unreceived",block,f.seconds,(-sum(alternative["duration"]),))
    if (not opt.get("matched_direct_prefix") or not answer["forward_possible"]
            or answer["backup_stress"] or plan.collective):
        raise ValueError("This comparison prices the matched direct prefix")
    # Give immediate reinspection a zero-time lower bound after the
    # first early release also in the wider, unpaired stress.
    screened=[dict(row,each=[pt.direct_sample(x,plan,schema,opt,None) for x in row["each"]])
              if row["field"]==subject else row for row in standard]
    wider,stats=pt.transport_window(screened,subject,plan,schema,legs,by,opt)
    if (not wider or stats.get("wide_fallback")!="unmatched-release-count" or
                stats["recovered_references"]!=2):
        raise ValueError("No adverse comparison for the wider population")
    # The clean and original recovered pressures both include the clean
    # comparison of this one layout with every other grouping clock. Remove
    # that contribution proportionally and add a one-sided adverse bound.
    spread=[]
    for row in standard:
        if row["field"]!=subject:
            continue
        same=[v for v in row["together"] if pt.typed(v)]
        if not same:
            continue
        old=new=0.
        for y in same:
            d=min(a for a,_ in by.values())
            failure=max(l for _,l in by.values())
            old+=pt.difference(pt.direct_sample(witness,plan,schema,opt,None),y,legs,d,failure)[0]
            new+=min(0.,d)-sum(y["duration"])
        spread.append((new-old)/len(same))
    a,b=stats["transfer_layouts"]
    if len(spread)!=b:
        raise ValueError("Changed transport panel")
    return (prices,adverse,min(stats["clean_stress_s"],stats["augmented_stress_s"]),
              fsum(spread)/(a*b),opt)


def mean(seq):
    return fsum(v.outcome[0]*v.weight for v in seq)/fsum(v.weight for v in seq)


def stress(clean,uncertain,wide,change,options,p):
    if not 0<=p<=1 or len({s.block for s in clean})<options["min_rows"]:
        raise ValueError("Unsupported mass or incomplete history")
    group=windows(clean,n=options["resamples"],minimum=options["min_rows"])
    group["orbit"]=layout_stress(group)
    minimum=min(wide,min(map(mean,group.values())))
    values=[replace(u,weight=u.weight*(1.-p)) if u.block==uncertain.block else u for u in clean]
    # No interpretation of a missing answer as a legitimate completion.
    # Horizon is used solely for adverse rank. The comparison gives the
    # incumbent zero service time, not a 45 s timeout advantage.
    if p>0:
        values.append(replace(uncertain,weight=p))
    if p==1.:
        # The old full sample remains in the separate support test. Keep
        # its place in the slow pressure while applying zero weight.
        seq=[v for v in values if v.weight]
        gr=windows(seq,n=options["resamples"],minimum=options["min_rows"])
        gr["orbit"]=layout_stress(gr)
        gr["slow-with-interruption"]=sorted(values,key=lambda v:-v.duration)[:2]
    else:
        gr=windows(values,n=options["resamples"],minimum=options["min_rows"])
        gr["orbit"]=layout_stress(gr)
    all_values={k:mean(v) for k,v in gr.items()}
    all_values.update(all_layouts=wide+p*change,clean=minimum)
    smallest=min(all_values,key=all_values.get)
    gain=all_values[smallest]-options["compute_ms"]*.001
    return dict(interruption_mass=p,complete_layouts=len(clean),complete_bound_s=minimum,
            empirical_s=all_values["empirical"],slow_s=all_values["slow"],
            worst_layout_s=all_values["orbit"],wider_s=all_values["all_layouts"],
            worst=smallest,net_s=gain,time_test=gain>options["margin"],activated=False)


def run(prefix):
    args=basis()
    data=[stress(*args,k/100) for k in range(101)]
    save(prefix,"PRESSURE",data)
    lo,hi=.5,1.
    for _ in range(48):
        p=(lo+hi)/2
        if stress(*args,p)["time_test"]:
            lo=p
        else:
            hi=p
    print("time-only edge",lo,hi)
    for k in (0,50,52,100):
        print(k,data[k]["net_s"],data[k]["worst"],data[k]["wider_s"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    run(p.parse_args().prefix)
