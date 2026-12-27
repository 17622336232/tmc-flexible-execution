"""Invalidate one simulated custody binding. Never alter archived evidence."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch
from research.flexed_v8.observed_work import ObservedWork
from scripts.flexed_v8_custody_control import execute
from scripts.flexed_v8_retained_record import save
from scripts.flexed_v8_custody_missions import checked,lines

FIELDS=("token","digest","started","site","epoch")


def fault(n,when,field):
    marker={}
    def install(stack,robot):
        original=ObservedWork.reprice_released
        def changed(work,at,task):
            if work.saved and work.group==(when,):
                source,item=work.saved
                if source.site!="D4" or marker:
                    raise ValueError("Different holder")
                marker.update(step=work.loop.step,first=source.token)
                changed=source.started-1 if field=="started" else "D2" if field=="site" else "invalid"
                work.saved=replace(source,**{field:changed}),item
            return original(work,at,task)
        stack.enter_context(patch.object(ObservedWork,"reprice_released",changed))
    def inspect(body,cam,report,events,summary):
        from scripts.flexed_v8_stage_control import verified_exposures
        end={v["object_id"]:v["evidence_image_id"] for v in report["records"]}
        replacements=verified_exposures(body,end,cam.asked)
        marker.update(last=replacements["D4"])
        if body.frames[marker["last"]]["received"]<=cam.ends[marker["step"]]:
            raise ValueError("Replacement taken before invalidation")
    r=execute(n,1,"long","retain",observe=install,inspect=inspect)
    if (not marker.get("first") or marker["last"]==marker["first"] or not r["complete"]
            or r["motions"].count("D4")!=2 or r["sources"] or r["goals"].count("D4")!=1):
        raise ValueError("Invalid custody was used")
    return dict(group=n,stage=when,fault=field,held=r["kept"],redone=True,delivered=r["complete"],
             clock=r["elapsed"],movement=r["travel"],wait=r["wait"],calls=r["calls"],photos=r["shots"],
             clipped=r["clipped"])


def verify(path):
    data=checked(lines(path))
    episodes=[n for (n,s,t,a),r in data.items() if r["kept"] and a=="retain" and s and t=="long"]
    if len(episodes)!=2:
        raise ValueError("Not the two realized branches")
    for n in episodes:
        negative=data[n,0,"long","retain"]
        if "D4" in negative["goals"] or negative["sources"] or negative["kept"]:
            raise ValueError("Negative evidence escaped")
    return [fault(n,k,f) for n,k,f in product(episodes,("S4","D3"),FIELDS)]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("prefix",type=Path)
    cfg=p.parse_args()
    rows=verify(cfg.source)
    save(cfg.prefix,"FAULTS",rows)
    print(len(rows),sum(v["redone"] for v in rows),sum(v["delivered"] for v in rows))
