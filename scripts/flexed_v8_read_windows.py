"""Post-seal wall-clock sensitivity for same-order delivered close-ups.

The common boundary requires both answers and the *next* actual exposure.
On a joint question the third shutter waits for returned permission.
Intermediate estimates never borrow a new visual answer.
"""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data
from scripts.flexed_v8_mobile_integrity import timing_and_adoption


def price(solo,paired,body,common=None):
    a,b,p=(solo["first"],solo["second"],paired["joint"]) if common is None else (common,)*3
    x,y,z=(body[k] for k in ("across","onward","shutter"))
    if (any(not isfinite(t) or t<0 for row in (body,solo,paired) for t in row.values())
            or not all(isfinite(q) and q>0 for q in (a,b,p,x)) or bool(y)!=bool(z)):
        raise ValueError("Nonpositive clock or absent onward exposure")
    first=solo["prepare"]+max(a,solo["departure"]+x)
    follow=(solo["next_leg"]+y+solo["to_shutter"]+z) if y else 0.
    singles=first+solo["between"]+max(b,follow)
    advance=paired["departure"]+y if y else 0.
    base=paired["prepare"]+x+paired["between"]+paired["to_shutter"]+z
    joint=base+max(p,advance)
    threshold=singles-base
    return dict(single_s=singles,pair_s=joint,gain_s=singles-joint,pair_service_s=p,
                break_even_s=threshold if threshold>advance else None,
                pair_without_advance_s=base+p+y)


def extract(ep):
    cfg=read(ep.parent/"registration.json")["config"]
    row=audit(ep,cfg)
    if not row["passed"]:
        raise ValueError("No matched end state")
    g=read(ep/"grade.json")
    attribution=timing_and_adoption(ep,cfg,g)
    jobs,body,_=clock_data(ep)
    calls={n:(a,b) for a,b,_,n in jobs}
    evidence={k:v for k,v in g["evidence"].items() if k.startswith("D")}
    path=sorted(evidence,key=lambda k:evidence[k]["camera"])
    front=max(v["returned"] for k,v in g["evidence"].items() if k.startswith("S"))
    if path and front>evidence[path[0]]["camera"]:
        raise ValueError("All existing fields must be released at the cut")
    photos={}
    moves={}
    for k,v in evidence.items():
        photos[k],=[(a,b) for a,b,kind,name in body if kind=="photo" and name==k and a==v["camera"]]
        moves[k],=[(a,b) for a,b,kind,name in body if kind=="move" and name==k]
    admitted={q["step"] for q in attribution["detail_pairs"] if q.get("both_delivered")}
    onward={z["step"] for z in attribution["id_legs"] if z["delivered"]}
    return dict(path=path,calls=calls,photos=photos,moves=moves,ev=evidence,legal=admitted,
                onward=onward,front=front,seal=digest(ep/"digests.json"))


def window(trace,index,combined):
    path,ev,photos,moves,calls=(trace[k] for k in ("path","ev","photos","moves","calls"))
    a,b=path[index:index+2]
    c=path[index+2] if len(path)>index+2 else None
    i,j=ev[a]["call"],ev[b]["call"]
    if (combined and (i!=j or j not in trace["legal"]) or not combined and j!=i+1
            or c and ev[c]["call"]<=j):
        raise ValueError("Incomparable request structure")
    u,v=calls[i]
    w,z=calls[j]
    left=max([photos[a][1],trace["front"]]+[ev[k]["returned"] for k in path[:index]])
    finish=max(photos[c][1],z) if c else z
    x0=moves[b][0]
    x=photos[b][1]-x0
    y0,y1=moves[c] if c else (0.,0.)
    if combined:
        if c and (not w<=y0<z or photos[c][0]<z or j not in trace["onward"]):
            raise ValueError("No actual continuous authorized movement")
        plan=dict(prepare=x0-left,between=w-photos[b][1],joint=z-w,
                  departure=y0-w if c else 0.,to_shutter=photos[c][0]-max(y1,z) if c else 0.)
    else:
        if not u<=x0<v or c and not w<=y0<z:
            raise ValueError("Separate reader did not actually use both opportunities")
        plan=dict(prepare=u-left,departure=x0-u,first=v-u,second=z-w,between=w-max(v,photos[b][1]),
                  next_leg=y0-w if c else 0.,to_shutter=photos[c][0]-y1 if c else 0.)
    body=dict(across=x,onward=y1-y0,shutter=photos[c][1]-photos[c][0] if c else 0.)
    return dict(plan=plan,body=body,elapsed=finish-left,left=left,finish=finish)


def compare(group,reader,grouper):
    root=BASE/group
    l,r=extract(root/reader),extract(root/grouper)
    if l["path"]!=r["path"]:
        raise ValueError("Do not compare the time of two different paths")
    rows=[]
    for index,k in enumerate(r["path"][:-1]):
        if r["ev"][k]["call"] not in r["legal"]:
            continue
        if r["ev"][k]["call"]!=r["ev"][r["path"][index+1]]["call"]:
            continue
        s=window(l,index,False)
        p=window(r,index,True)
        stresses={}
        for name,measured in ((reader,s),(grouper,p)):
            estimates={str(t):price(s["plan"],p["plan"],measured["body"],t) for t in (None,3.5,6.,9.)}
            own="single_s" if name==reader else "pair_s"
            if abs(estimates["None"][own]-measured["elapsed"])>1e-5:
                raise ValueError("Did not close the observed interval")
            stresses[name]=estimates
        rows.append(dict(stations=r["path"][index:index+2],next=(r["path"][index+2:] or [None])[0],
                         separated=s,combined=p,stress=stresses))
    scenarios={}
    for name in (reader,grouper):
        cells=[]
        for row in rows:
            joint=row["combined"]["plan"]
            singles=row["separated"]["plan"]
            clock=row["stress"][name]["6.0"]
            eight=price(dict(singles,first=6.,second=6.),dict(joint,joint=8.),
                        (row["combined"] if name==grouper else row["separated"])["body"])
            cells.append(dict(same6=clock["gain_s"],
                       no_pair_motion=clock["single_s"]-clock["pair_without_advance_s"],
                       expensive_pair=eight["gain_s"]))
        scenarios[name]={k:sum(x[k] for x in cells) for k in ("same6","no_pair_motion","expensive_pair")}
    return dict(group=group,read=reader,combined=grouper,archives=[l["seal"],r["seal"]],windows=rows,
                fixed_scenarios=scenarios)


def study():
    return dict(source=digest(Path(__file__)),
        records=[compare("row-pressure04","flexed","early-group"),
                 compare("row-pressure05","fixed-separate","without-history")],
        scope="Matched local period, not a randomized treatment. Only direct, actually paired and jointly "
              "delivered same-order inspections with real interim motion are included. Two measured vehicle "
              "clocks and fixed service sensitivities keep indivisible jobs. Not a change of prior.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    data=study()
    write(p.parse_args().out,data)
    for row in data["records"]:
        for cut in row["windows"]:
            print(row["group"],cut["stations"],[(round(v["None"]["gain_s"],3),
                round(v["6.0"]["gain_s"],3)) for v in cut["stress"].values()])
