"""Symmetric closed-library comparison. Identifier matching never changes a reading."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json

from experiments.task_attack.model import observation_attachment
from scripts.flexed_v8_profile_library import (ClosedCamera,Unsupported,exact,tables,root,run_case,
                  t,save,read,lines,robot,digest,profile,library,review,verified_exposures,canonical,shown_ids)
from scripts.flexed_v8_terminal_window import Routes
from scripts.flexed_v8_program_control import entry,paper

PLAN="2a455ba6500bdf2c088eac715e172c9c607a6a782ef9b59e57643a0f3e9dd4b0"
FIRST="9ba5f6ec8ee24196cc9975864eae90c3129340efd9e0fac9f76e18b27593d5b9"
ALL=("flexed","fixed-four","srdrone","typefly","each-without-P","four-without-P")


class Binding:
    def __init__(self):
        self.used=set()
        self.sent=set()
        self.adjusted=0
        self.local_to_source={}

    def restore(self,submitted):
        original=deepcopy(submitted)
        if (len(original)!=len(self.used) or
                {r["evidence_image_id"] for r in original}!=self.used):
            raise ValueError("Unreported or unknown local token")
        for r in original:
            r["evidence_image_id"]=self.local_to_source[r["evidence_image_id"]]
        return original

    def __call__(self,job,prompt,data,images):
        original=job["input"]
        current=deepcopy(data)
        if (any(d.get("current_image_id") for d in (original,current)) or
             any(set(d)!={"question_photos","instrument","recent_images"} for d in (original,current))):
            raise Unsupported("different-role")
        local=shown_ids(current)
        old=shown_ids(original)
        for ids,payload in ((local,current),(old,original)):
            if (len(ids)!=len(images) or len(set(ids))!=len(ids) or not ids or
                   not all(type(k) is str and k for k in ids) or
                   ids!=[q["image_id"] for q in payload["question_photos"]] or
                   ids!=[q["image_id"] for q in payload["recent_images"]]):
                raise Unsupported("non-bijective")
        if self.used.intersection(local) or self.sent.intersection(old):
            raise Unsupported("duplicate-token")
        converted=[]
        for i,(a,b,pic) in enumerate(zip(local,old,images)):
            if pic!=observation_attachment(a,pic["data"],current=False):
                raise Unsupported("different-attachment")
            for field in ("question_photos","recent_images"):
                current[field][i]["image_id"]=b
            converted.append(observation_attachment(b,pic["data"],current=False))
        reply=exact(job,prompt,current,converted)
        rows=reply["records"]
        if (len(rows)!=len(old) or set(reply)!={"records"} or
             set(r["evidence_image_id"] for r in rows)!=set(old)):
            raise Unsupported("no-complete-source")
        for r in rows:
            k=old.index(r["evidence_image_id"])
            if r["object_id"]!=current["question_photos"][k]["view"]:
                raise Unsupported("different-station")
            r["evidence_image_id"]=local[k]
        self.adjusted+=sum(a!=b for a,b in zip(local,old))
        self.used.update(local)
        self.sent.update(old)
        self.local_to_source.update(zip(local,old))
        return reply


def cfg(n):
    return read(root(n)/"registration.json")["config"]


def recorded(n,method,engine,link):
    config,menu,_,clocks,stops,_=tables()[0][83]
    selected=menu[method]
    authority=cfg(n)
    budgets=("deadline","motion_budget","per_arm","per_request")
    if (any(authority[z]!=config[z] for z in budgets) or
        not authority["execution_scope"]["combine"] or not authority["local_photography"]):
        raise ValueError("Different original mandate")
    plan=entry(n,method,protocol=cfg)
    device=Routes(clocks,"warehouse",stops)
    used=[]
    class Measured(ClosedCamera):
        def __init__(self,body,*args,**kw):
            super().__init__(n,body,config,method=method,binding=link)
            self.facts=[]
            used.append(self)

        def request(self,prompt,data,images):
            if self.dispatch_signal:
                raise ValueError("Unexpected asynchronous change in the original interpreter")
            reply=super().request(prompt,data,images)
            self.facts.extend(deepcopy(reply["records"]))
            return reply

        def required(self,delivered,records):
            verified_exposures(self.env,delivered,self.asked)
            existing=[r for i in self.index for r in self.known[tuple(
                u["question"]["view"] for u in library()[i]["items"])][1]["output"]["records"]]
            if (self.calls!=1+len(self.index) or len(self.asked)!=len(records) or
                sorted(map(canonical,records))!=sorted(map(canonical,self.facts)) or
                sorted(map(canonical,link.restore(records)))!=sorted(map(canonical,existing)) or
                len(self.index)!=len(set(self.index)) or device.open):
                raise ValueError("Lost evidence")
    result=dict(panel=n,arm=method,supported=False,why="",elapsed_s=None,wait_s=None,travel_s=None,
                calls=None,shots=None,fields=None,adopted=None,compute_ms=None,clipped=None)
    try:
        outcome=paper(n,method,(),"ordinary",plan,engine,selected.history,profile(),
                   install=device.install,instrument=Measured,protocol=cfg,
                   rules=lambda _:deepcopy(selected.settings))
        if not outcome["complete"]:
            raise Unsupported(outcome["reason"])
        result.update(supported=True,elapsed_s=outcome["elapsed"],wait_s=outcome["wait"],
                  travel_s=outcome["travel"],calls=outcome["calls"],shots=outcome["shots"],
                  fields=len(used[0].asked),adopted=0)
    except Unsupported as exc:
        result.update(why=str(exc))
    cam,=used
    result.update(received=len(cam.index),asks=" ".join("-".join(k) for k in cam.packets),
      physical=" ".join(b for a,b in device.legs),early="",
      unsupported=bool(device.stats["sparse"] or device.stats["fallbacks"]),actual_calls=0)
    return dict(public=result,receipts=cam.index)


def jobs():
    for j,n in enumerate(tables()[1]):
        for k in range(len(ALL)):
            yield n,ALL[(j+k)%len(ALL)]


def initial(path):
    if digest(Path("docs/FLEXED_V8_PROFILE_BINDING.md"))!=PLAN or digest(path)!=FIRST:
        raise ValueError("Changed prior intervention")
    return {(r["public"]["panel"],r["public"]["arm"]):r for r in lines(path)}


def paired(n,a,first,engine):
    link=Binding()
    before=first.get((n,a))
    same=before is not None and before["public"]["why"]!="changed-packet"
    if same:
        item=deepcopy(before)
    elif a in ("srdrone","typefly"):
        item=recorded(n,a,engine,link)
    else:
        how="fixed-four" if a in ("fixed-four","four-without-P") else "flexed"
        item=run_case(n,how,binding=link,material=a in ("flexed","fixed-four"))
    item["public"].update(arm=a,used_preceding=same,identifiers_changed=link.adjusted)
    return item


def compare(records):
    from scripts.flexed_v8_sensor_report import sealed
    from research.flexed_v8.inspection_referee import expected
    agenda=list(jobs())
    if [(x["public"]["panel"],x["public"]["arm"]) for x in records]!=agenda:
        raise ValueError("Incomplete design")
    results=[]
    for row,item in zip(review(records),records):
        ep=root(row["panel"])/"srdrone"
        name="simulation/private/truth.json"
        truth=ep/name
        if read(ep/"digests.json")[name]!=digest(truth):
            raise ValueError("Independent check changed")
        should=expected(cfg(row["panel"]),read(truth)["devices"])
        submitted={}
        for i in item["receipts"]:
            actual=sealed(library()[i],i)["values"]
            if set(submitted)&set(actual) or library()[i]["block"]!=row["panel"]:
                raise ValueError("Repeated or cross-panel evidence")
            submitted.update(actual)
        results.append(dict(row,required=len(should),complete_report=(
                row["source_delivery"] and canonical(should)==canonical(submitted))))
    return results


def run(first,path,resume):
    before=initial(first)
    schedule=list(jobs())
    prior=lines(path) if resume else []
    if [(r["public"]["panel"],r["public"]["arm"]) for r in prior]!=schedule[:len(prior)]:
        raise ValueError("Changed order")
    if len(prior)<len(schedule):
        engine=t.engine()
        try:
            with path.open("a" if resume else "x") as output:
                for n,method in schedule[len(prior):]:
                    item=paired(n,method,before,engine)
                    print(json.dumps(item,allow_nan=False),file=output,flush=True)
        finally:
            engine.close()
    out=compare(lines(path))
    for row in out:
        print(row["panel"],row["arm"],row["why"] or round(row["elapsed_s"],3),
              row["identifiers_changed"],row["complete_report"])
    save(path.with_suffix(""),"BINDING",out)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("first",type=Path)
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    run(a.first,a.path,a.resume)
