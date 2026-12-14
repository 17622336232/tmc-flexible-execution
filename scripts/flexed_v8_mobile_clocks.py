"""Transfer measured *durations* by first judgment, never pictures or answers.

Keep original actions, idle/preparation costs and extra model jobs. A merged
two-fact job is one indivisible role. No replacement of a failed response.
This is a clock sensitivity check on fixed traces only.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from itertools import combinations

from research.flexed_v8.referee import lines,read
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data,overlap_at


def roles(receipts,jobs,required):
    found=set()
    names={}
    for e in receipts:
        if e["event"]!="receipt":
            continue
        index=e["call"]
        if index in names or index<1 or index>len(jobs):
            raise ValueError("Bad response index")
        items=set(e["accepted"])-found
        if index==1 and items:
            raise ValueError("Entry not comparable")
        names[index]="entry" if index==1 else "+".join(sorted(items)) if items else None
        found.update(items)
    if found!=set(required) or set(names)!={i for _,_,_,i in jobs}:
        raise ValueError("Incomplete clock alignment")
    return names


def contracted_time(actual,deps,first_indices,seconds):
    """Optimistic critical path after joining disjoint adjacent reads.

    Replacing two jobs by one keeps every real camera dependency of both.
    A positive receipt that releases the other photograph creates a cycle
    and cannot be grouped. This relaxation is not an executable policy.
    """
    mapping={k:k for k in actual}
    chosen=set()
    for i in first_indices:
        if i<=1 or i in chosen or i+1 in chosen:
            raise ValueError("Only disjoint later jobs")
        a,b=("job",i),("job",i+1)
        if a not in actual or b not in actual:
            raise ValueError("Missing question")
        mapping[b]=a
        chosen.update((i,i+1))
    edges={k:set() for k in set(mapping.values())}
    length={}
    for k,node in mapping.items():
        edges[node].update(mapping[p] for p in deps[k] if mapping[p]!=node)
        length[node]=seconds if k[0]=="job" and k[1] in chosen else actual[k][1]-actual[k][0]
    ends={}
    while edges:
        ready=[v for v,e in edges.items() if all(p in ends for p in e)]
        if not ready:
            return None
        for v in ready:
            ends[v]=length[v]+max((ends[p] for p in edges.pop(v)),default=0.)
    return max(ends.values())


def adjacent_options(jobs,receipts,roles_by_index,actual,deps,base):
    released={e["call"]:e for e in receipts if e["event"]=="receipt"}
    eligible=[]
    denied=[]
    for i in range(2,len(jobs)):
        pair=[roles_by_index[k] for k in (i,i+1)]
        if any(not v or "+" in v for v in pair):
            continue
        work=released[i-1].get("offer",[])
        def offered(k):
            return k in work if k.startswith("S") else k in released[i-1].get("remaining",[])
        if not work or not all(map(offered,pair)):
            denied.append(dict(start=i,fields=pair,reason="unannounced-or-unreleased"))
        elif contracted_time(actual,deps,(i,),0.) is None:
            denied.append(dict(start=i,fields=pair,reason="dependency-cycle"))
        else:
            eligible.append(i)
    candidates=[]
    for n in range(1,len(eligible)+1):
        for selected in combinations(eligible,n):
            if any(b-a==1 for a,b in zip(selected,selected[1:])):
                continue
            prices={}
            for sec in (0.,3.5,6.,7.,9.):
                t=contracted_time(actual,deps,selected,sec)
                if t is None:
                    break
                prices[str(sec)]=base-t
            else:
                candidates.append(dict(starts=list(selected),changes_s=prices,
                    pairs=[[roles_by_index[i],roles_by_index[i+1]] for i in selected]))
    return dict(rejected=denied,eligible=eligible,variants=candidates,
                note="Same flight and camera order. No future results sent. Idealized grouping and complete answers.")


def critical_path(folder,g,jobs,body):
    """Relax optional ordering on the same shots, flight and requests.

    No scheduler is told a future judgment. This is a post-seal bound that
    may be unattainable. Keep both resource orders, real sensor before send,
    S released before D, and full evidence before the first home leg.
    """
    robot=folder/"private/robot"
    questions=lines(robot/"model_calls.jsonl")
    events=lines(folder/"private/flight/flight.jsonl")
    pictures=[r for r in events if r["event"]=="camera_end"]
    receipts=lines(robot/"scheduler.jsonl")
    granted={}
    for r in receipts:
        if r["event"]=="receipt":
            for name in r["accepted"]:
                granted.setdefault(name,r["call"])
    needed=set(v["call"] for v in g["evidence"].values())
    source={}
    i=0
    deps={}
    actual={}
    nodes=[]
    for j,(a,b,k,v) in enumerate(body,1):
        node=("body",j)
        req=[("body",j-1)] if j>1 else []
        if k=="photo":
            pic=pictures[i]
            i+=1
            if v!=pic["key"] or pic["t"]!=b:
                raise ValueError("Camera chronology")
            source[pic["name"]]=node
        if v.startswith("D"):
            req.append(("job",granted["S"+v[1:]]))
        if k=="move" and g["method"]!="typefly" and not any(x[2]=="move" for x in body[:j-1]):
            req.append(("job",1))
        if k=="move" and (v=="H" or v.startswith("home-leg-")):
            req.extend(("job",n) for n in sorted(needed))
        actual[node]=(a,b)
        deps[node]=req
        nodes.append(node)
    for a,b,_,idx in jobs:
        node=("job",idx)
        data=questions[idx-1]["input"]
        ids=[v["image_id"] for v in data.get("recent_images",[])]
        if data.get("current_image_id"):
            ids.append(data["current_image_id"])
        req=[("job",idx-1)] if idx>1 else []
        for pic in ids:
            req.append(source[read(robot/(pic+".json"))["exposure"]])
        actual[node]=(a,b)
        deps[node]=req
        nodes.append(node)
    def earliest(charge_first_setup):
        finish={}
        parent={}
        for node in sorted(nodes,key=lambda v:actual[v][0]):
            a,b=actual[node]
            for p in deps[node]:
                if p not in finish or actual[p][1]>a+1e-5:
                    raise ValueError(("Precedence not observed",node,p))
            top=max(deps[node],key=finish.get,default=None)
            parent[node]=top
            finish[node]=finish.get(top,0.)+(b-a)
            if charge_first_setup and node==("job",1):
                finish[node]+=sum(questions[0].get("preparation_seconds",{}).values())
        top=max(nodes,key=finish.get)
        chain=[]
        key=top
        while key:
            chain.append(key)
            key=parent[key]
        return finish[top],list(reversed(chain))
    floor,path=earliest(False)
    with_setup,_=earliest(True)
    if floor>g["elapsed_s"]+.001 or with_setup>g["elapsed_s"]+.01:
        raise ValueError("Bound exceeded observed time")
    if abs(contracted_time(actual,deps,(),0.)-floor)>.00001:
        raise ValueError("Different unconstrained time reconstruction")
    merged=None
    if g["method"]=="flexed":
        merged=adjacent_options(jobs,receipts,roles(receipts,jobs,g["evidence"]),actual,deps,floor)
    return dict(ideal_s=floor,with_entry_setup_s=with_setup,max_extra_s=g["elapsed_s"]-floor,merged=merged,
                max_extra_same_entry_s=g["elapsed_s"]-with_setup,chain=path)


def model(folder,cfg):
    row=audit(folder,cfg)
    if not row["passed"]:
        return dict(name=folder.name,reason="failed",charged_s=row["restricted_s"])
    jobs,body,opened=clock_data(folder)
    g=read(folder/"grade.json")
    names=roles(lines(folder/"private/robot/scheduler.jsonl"),jobs,g["evidence"])
    durations={names[i]:b-a for a,b,_,i in jobs if names[i]}
    other=sum(b-a for a,b,_,i in jobs if not names[i])
    item=dict(name=folder.name,action=body,services=jobs,roles=names,durations=durations,
              bound=critical_path(folder,g,jobs,body),
              extra_s=other,gross=row["elapsed_s"]-row["wait_s"],limit=cfg["deadline"])
    same=transfer(item,durations)
    if opened or abs(same["seconds"]-row["elapsed_s"])>1e-5 or abs(same["overlap"]-row["overlap_s"])>1e-5:
        raise ValueError("Original clocks did not reproduce")
    return item


def transfer(recipient,donor):
    if set(recipient["durations"])!=set(donor):
        raise ValueError("Different grouping of first-time judgments")
    busy=overlap=0.
    for a,b,kind,i in recipient["services"]:
        role=recipient["roles"][i]
        seconds=donor[role] if role else b-a
        if seconds<=0:
            raise ValueError("Nonpositive service")
        # Only keep actions committed during the original request. Never add
        # later work just because a transferred service interval is longer.
        shared=overlap_at([(a,b,kind,i)],recipient["action"],recipient["name"],seconds)
        if shared>seconds+1e-6:
            raise ValueError("Over-counted shared service")
        busy+=seconds
        overlap+=shared
    raw=recipient["gross"]+busy-overlap
    return dict(seconds=min(raw,recipient["limit"]),service=busy,overlap=overlap,
                blocking=busy-overlap,capped=raw>recipient["limit"])


def partial_action(folder,arm,matched):
    """Conditional timing check on one actually consumed, camera-free leg.

    Keep the observed launch delay, service role, travel durations and
    later controls. Removing this overlap is not a second live execution.
    """
    journal=lines(folder/arm["name"]/"private/robot/scheduler.jsonl")
    resumed=[e for e in journal if e["event"]=="transit-continued"]
    if not resumed:
        return None
    if len(resumed)!=1:
        raise ValueError("Expected one remaining detail")
    ev=resumed[0]
    step=ev["step"]
    role=arm["roles"][step]
    if not role or not role.startswith("D") or "+" in role:
        raise ValueError("Expected an independent detail role")
    jobs=[job for job in arm["services"] if job[3]==step]
    a,z,_,_=jobs[0]
    leg=next(q for q in arm["action"] if q[0]>=a)
    if leg[2:]!=("move","via-"+ev["via"]) or not a<=leg[0]<z:
        return dict(intervention=False,why="no verified overlap")
    if any(q[0]<z and q[1]>a and q!=leg for q in arm["action"]):
        raise ValueError("A second action overlaps this service")
    reference=next((item for item in matched if item["name"]=="without-transit"),None)
    def order(x):
        return [r[2:] for r in x["action"]]
    same=bool(reference and order(arm)==order(reference))
    rows=[]
    for donor in matched:
        timing=donor["durations"]
        shared=overlap_at(jobs,[leg],arm["name"],timing[role])
        duration=transfer(arm,timing)["seconds"]
        obs=dict(donor=donor["name"],shared_s=shared,shifted_s=duration+shared,seconds=duration)
        if same:
            ref=transfer(reference,timing)["seconds"]
            obs.update(reference_s=ref,advantage_s=ref-duration,
                       other_difference_s=ref-duration-shared)
        rows.append(obs)
    return dict(intervention=True,index=step,via=ev["via"],target=ev["target"],
                observed_overlap=overlap_at(jobs,[leg],arm["name"]),launch_lag=leg[0]-a,
                same_body_order=same,rows=rows,
                scope="Shift only the consumed movement to after the reply. Hold everything else fixed. Donors supply service times only.")


def examine(folder):
    cfg=read(folder/"registration.json")["config"]
    arms=[]
    excluded=[]
    for name in cfg["order"]:
        ep=folder/name
        if not ep.exists():
            excluded.append(dict(name=name,reason="unstarted"))
            continue
        if not (ep/"digests.json").is_file():
            raise RuntimeError("Unsettled experimental position")
        arm=model(ep,cfg)
        if arm.get("reason"):
            excluded.append(arm)
        else:
            arms.append(arm)
    new=next((r for r in arms if r["name"]=="flexed"),None)
    pairs=[]
    partial=None
    if new:
        reference_roles=set(new["durations"])
        matched=[]
        for arm in arms:
            if set(arm["durations"])==reference_roles:
                matched.append(arm)
            else:
                excluded.append(dict(name=arm["name"],reason="joint-job-mismatch"))
        partial=partial_action(folder,new,matched)
        for ref in matched:
            if ref is new:
                continue
            rows=[]
            for donor in matched:
                timing=donor["durations"]
                a=transfer(new,timing)
                b=transfer(ref,timing)
                rows.append(dict(donor=donor["name"],new=a,ref=b,saved_s=b["seconds"]-a["seconds"],
                                 fraction=1-a["seconds"]/b["seconds"]))
            differences=[v["saved_s"] for v in rows]
            fractions=[v["fraction"] for v in rows]
            pairs.append(dict(ref=ref["name"],elapsed_min=min(differences),elapsed_max=max(differences),
                    low=min(fractions),high=max(fractions),median=median(fractions),reference_extra=ref["extra_s"],
                    new_extra=new["extra_s"],fixed=rows))
    return dict(group=folder.name,registration=digest(folder/"registration.json"),excluded=excluded,comparisons=pairs,partial=partial,
                supported=bool(new),successful_clocks=[dict(name=q["name"],durations=q["durations"],
                extra=q["extra_s"],bound=q["bound"]) for q in arms])


def main():
    parser=ArgumentParser()
    parser.add_argument("groups",nargs="+")
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    rows=[examine(BASE/k) for k in args.groups]
    write(args.out,dict(program=digest(Path(__file__)),rows=rows,
             scope="Development clock sensitivity only. No new images, judgments, successes or recovery of failed arms."))
    for group in rows:
        for pair in group["comparisons"]:
            print(group["group"],pair["ref"],len(pair["fixed"]),
                  *(round(pair[k],2) for k in ("elapsed_min","elapsed_max")),
                  *(round(100*pair[k],2) for k in ("low","high")))


if __name__=="__main__":
    main()
