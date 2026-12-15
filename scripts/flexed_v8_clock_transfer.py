"""Analyze exactly which counterfactual segments have observed clock support.

A separate sensitivity run may borrow **durations only** from older layouts
at identical public stations. Never import observations, facts or image
bytes from another layout, never use future service times to select moves.
The same-layout arm remains unavailable if even one required leg is absent.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from research.flexed_v8.history import digest
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_generalization import ARM
from scripts.flexed_v8_material_protocol import BASE,history_path
from scripts.flexed_v8_mobile_analysis import clock_data
from scripts.flexed_v8_same_material import combine_prefix,paired_execution,Unsupported


def legs_before(n,cfg):
    canonical=read(BASE/cfg["id"]/"registration.json")["goals"]
    scene=cfg["transfer"]["scene"]
    data=defaultdict(list)
    for group in range(1,n):
        d=BASE/("row-cross%02d"%group)
        manifest=d/"registration.json"
        if not manifest.exists():
            continue
        reg=read(manifest)
        if (reg["config"].get("transfer",{}).get("scene")!=scene
                or reg["goals"]!=canonical or reg["config"]["study"]!="development"):
            continue
        for method in ARM:
            ep=d/method
            if not (ep/"digests.json").is_file():
                continue
            path=ep/"private/flight/flight.jsonl"
            if (read(ep/"start.json")["registration"]!=digest(manifest)
                    or digest(path)!=read(ep/"digests.json")[str(path.relative_to(ep))]):
                raise ValueError("Changed calibration trace")
            # Do not condition on evidence correctness. Only a completed
            # physical trajectory is a usable clock for this sensitivity.
            log=lines(path)
            if any(v["event"]=="move_failure" for v in log):
                continue
            moves=clock_data(ep)[1]
            total=0.
            previous="H"
            for a,b,kind,dest in moves:
                if kind!="move":
                    continue
                total+=b-a
                if dest.startswith(("via-","home-leg-")):
                    continue
                data["move",previous,dest].append((group,method,total))
                previous=dest
                total=0.
    return data


class Transfer:
    def __init__(self,meter,pool,statistic):
        self.base,self.pool,self.statistic=meter,pool,statistic
        self.frames=meter.frames
        self.gaps={}
        self.missing=None

    def __call__(self,kind,src,dst):
        k=kind,src,dst
        if k in self.base.costs:
            return self.base(*k)
        samples=self.pool.get(k,())
        if kind!="move" or not samples:
            self.missing="unmeasured-"+kind
            raise Unsupported(self.missing)
        name="-".join(k)
        lengths=[v[2] for v in samples]
        self.gaps[name]=dict(n=len(samples),groups=len({v[0] for v in samples}),
                             low=min(lengths),center=median(lengths),high=max(lengths))
        if self.statistic=="none":
            self.missing="same-layout-gap"
            raise Unsupported(self.missing)
        return self.gaps[name][self.statistic]


def audit(n,donor):
    tape=combine_prefix(n,donor)
    cfg=tape.cfg
    original=tape.clock
    pool=legs_before(n,cfg)
    h=dict(read(cfg["history"]),two_views=read(history_path(cfg)))
    result=[]
    for mode in ("full","wait","hold-P","hold-G","old-order"):
        for stat in ("none","low","center","high"):
            clock=Transfer(original,pool,stat)
            tape.clock=clock
            try:
                v=paired_execution(n,h,tape,mode)
                entry=dict(v,status="conditional")
            except Unsupported as exc:
                entry=dict(status=clock.missing or str(exc))
            result.append(dict(entry,group=n,mode=mode,clock=stat,gaps=clock.gaps))
            if stat=="none" and not clock.gaps:
                break
    return result


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("n",type=int)
    p.add_argument("donor",choices=ARM)
    p.add_argument("file",type=Path)
    a=p.parse_args()
    data=audit(a.n,a.donor)
    write(a.file,data)
    for v in data:
        print(v["mode"],v["clock"],v["status"],v.get("elapsed"),list(v["gaps"]))
