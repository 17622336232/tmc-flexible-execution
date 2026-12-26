"""How much slack remains for a one-target search?

Enumerate fixed, nonanticipating single-reader policies. These are event
models only. A policy is chosen ONCE for all placements and clock settings.
The per-clock optimum is explicitly labelled clairvoyant sensitivity.
"""
from argparse import ArgumentParser
from itertools import product,permutations
from statistics import mean
from pathlib import Path
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import distance
from research.flexed_v8.referee import lines
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_joint_control import NAMES
from scripts.flexed_v8_stage_control import PHASES


def enumeration(order):
    if len(order)!=len(set(order)) or not order:
        raise ValueError("Invalid public roster")
    return (''.join(a) for a in product(*(["WPG"]*(len(order)-1)+["WP"])))


def cost(order,policy,target,periods,goals):
    """Begin at H, pay entry and every required image, read and return.

    P flies for this identity's conditional detail during the first answer.
    G flies to the next primary. W waits. Each subsequent action sees the
    first answer only after its true completion. The early photograph can
    be wasted. No speculative return home. Uniform placement does not
    confer a right to skip the last confirmation.
    """
    if len(order)!=len(policy) or target not in order or policy[-1]=="G":
        raise ValueError("Unsupported program")
    service,write=periods[:2]
    def leg(a,b):
        return distance(goals[a],goals[b])+(2. if b=="H" else 1.2) if a!=b else 0.
    t=.27+6.
    at="H"
    ready=False
    for i,(current,mode) in enumerate(zip(order,policy)):
        if not ready:
            t+=leg(at,current)+.27
        at=current
        ready=False
        detail="D"+current[1:]
        if mode=="W" or write>=service:
            t+=service
        else:
            toward=detail if mode=="P" else order[i+1]
            finish=write+leg(current,toward)
            ready=finish<service-1.e-8
            t+=max(service,finish+.27*int(ready))
            at=toward
        # The camera reply is now visible. Never use target to decide
        # where to fly or take a picture on the pre-receipt side.
        if current==target:
            return t+leg(at,detail)+.27*int(not ready or at!=detail)+service+leg(detail,"H")
        ready=ready and mode=="G"
    raise ValueError("Uncovered identity")


def directly_group(order,target,periods,goals):
    def leg(a,b):
        return distance(goals[a],goals[b])+(2. if b=="H" else 1.2)
    last="D"+target[1:]
    return (.27+6.+sum(leg(a,b)+.27 for a,b in zip(("H",)+order,order))+
            periods[2]+leg(order[-1],last)+.27+periods[0]+leg(last,"H"))


def sweep(data):
    goals=dict(stations("campus",4),H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
    observed=[v for v in data if NAMES[v["group"]]=="named"]
    if len(observed)!=80 or not all(v["complete"] for v in observed):
        raise ValueError("Missing initial-program controls")
    arms={(r["profile"],"S"+str(r["case"].index("1")+1),r["arm"]):r for r in observed}
    order=("S1","S2","S3","S4")
    pool=list(enumeration(order))
    def average(route,rule,settings):
        return mean(cost(route,rule,key,PHASES[p],goals) for p in settings for key in order)
    fixed=min(pool,key=lambda rule:average(order,rule,PHASES))
    free=[((order[0],)+rest,rule) for rest in permutations(order[1:]) for rule in pool]
    alternative=min(free,key=lambda pair:average(*pair,PHASES))
    for profile in ["all",*PHASES]:
        use=[profile] if profile!="all" else list(PHASES)
        def measured(arm,k="elapsed"):
            return mean(arms[p,item,arm][k] for item in order for p in use)
        wait=average(order,"W"*len(order),use)
        # This arm asks in order with no streaming. Its trace is an
        # independent check of the movement and service recurrences.
        for p in use:
            for item in order:
                if abs(arms[p,item,"srdrone"]["elapsed"]-cost(order,"WWWW",item,PHASES[p],goals))>2.e-6:
                    raise ValueError("Mismatched external recurrence")
        clock_known=min(pool,key=lambda rule:average(order,rule,use))
        yield dict(profile=profile,placements=len(use)*len(order),policies=len(pool),
                   permitted_orders=len(free)//len(pool),fixed=fixed,independent_order=" ".join(alternative[0]),
                   alternate_policy=alternative[1],best_for_clock=clock_known,
                   **{k:round(v,6) for k,v in dict(wait_s=wait,typefly_s=measured("typefly"),
                     ideal_stream_s=measured("typefly","best_first_s"),flexed_s=measured("supported-pair"),
                     best_fixed_s=average(order,fixed,use),best_order_s=average(*alternative,use),
                     known_clock_s=average(order,clock_known,use),
                     full_sweep_s=mean(directly_group(order,target,PHASES[p],goals)
                                       for p in use for target in order)).items()})


def alternatives(bank):
    """All suggested orders, including distant starts, with no selected target."""
    from scripts.flexed_v8_program_control import candidate,entry,prior,read,BANK,masks
    from scripts.flexed_v8_search_history import history
    from copy import deepcopy
    for n,name in NAMES.items():
        if name!="named":
            continue
        h=prior(n,read(BANK))
        h["identity_bank"]=history()
        for order in permutations(("S1","S2","S3","S4")):
            # Preserve the unique natural offer separately. Other permutations
            # are factorial stress tests and carry no claim of a GPT response.
            original=order==("S1","S2","S3","S4")
            given=deepcopy(entry(n,"flexed"))
            if not original:
                given["work"]["sweep"]=list(order)
                given["action"]["goal"]=order[0]
            for bits,p in product(masks(n),PHASES):
                observed={}
                for active in (False,True):
                    changes=[]
                    def trace(events,model):
                        for e in events:
                            if e.get("stage")=="pending" and e.get("field")=="identity_match":
                                changes.append(dict(decision=e["selected"],place=e["at"],
                                                    price=e.get("calibration"),age=e.get("elapsed")))
                    r=candidate(n,"supported-pair",bits,p,given,h,bank,watch=trace,
                                options=dict(independent_follow=True,finite_search=active,
                                             strict_search_history=True))
                    observed["finite" if active else "rank"]=dict(r,path=changes)
                yield dict(template=n,natural_offer=original,order=list(order),profile=p,
                           target=bits.index(True)+1,**observed)


def summarize(rows):
    keys={(tuple(x["order"]),x["profile"],x["target"]) for x in rows}
    if len(keys)!=len(rows) or keys!=set(product(permutations(("S1","S2","S3","S4")),PHASES,range(1,5))):
        raise ValueError("Incomplete placement, starting order or clock")
    for name,subset in [("natural",lambda x:x["natural_offer"]),("other",lambda x:not x["natural_offer"]),
                        ("all",lambda x:True)]:
        for period in ("all",*PHASES):
            selected=[x for x in rows if subset(x) and (period=="all" or period==x["profile"])]
            delta=[x["rank"]["elapsed"]-x["finite"]["elapsed"] for x in selected]
            yield dict(offers=name,profile=period,n=len(selected),wins=sum(x>1.e-5 for x in delta),
                       losses=sum(x< -1.e-5 for x in delta),gain_s=round(mean(delta),6),
                       min_gain_s=round(min(delta),6),max_gain_s=round(max(delta),6),
                       with_cpu_gain_s=round(mean(delta)+mean(x["rank"]["cpu_ms"]-x["finite"]["cpu_ms"]
                                                       for x in selected)*.001,6),
                       **{f"{method}_{key}":round(mean(x[method][key] for x in selected),6)
                          for method in ("rank","finite") for key in ("elapsed","wait","travel","shots","P","G")},
                       expired=sum(x[m]["expired"] for x in selected for m in ("rank","finite")))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("programs",type=Path)
    p.add_argument("--table",type=Path)
    p.add_argument("--orders",type=Path)
    p.add_argument("--bank",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    out=list(sweep(lines(args.programs)))
    if args.orders:
        import json
        if not args.read:
            from scripts.flexed_v8_scalar_bank import checked
            with args.orders.open("x") as f:
                for row in alternatives(checked(args.bank)):
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
        data=list(summarize(lines(args.orders)))
        for r in data[::6]:
            print(*(r[k] for k in ("offers","n","wins","losses","gain_s","with_cpu_gain_s","expired")))
        if args.table:
            save_table(args.table,data)
        raise SystemExit
    if args.table:
        save_table(args.table,out)
    for v in out:
        print(v["profile"],v["fixed"],v["alternate_policy"],v["best_for_clock"],
              v["typefly_s"],v["flexed_s"],v["best_fixed_s"],v["best_order_s"],v["full_sweep_s"])
