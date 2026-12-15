"""Private, explicitly counterfactual playback of a normal offer and camera reads.

Donor controls must have bound singleton returns in this same task. Use
only the pre-existing photo bytes and the observation that was attached to
those bytes. Never supply a value on a missing image. Travel is modeled,
not measured here. The grader and service are never present in execution.
"""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8.mobile_baselines import read_instruction
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_material_ablation import run
from scripts.flexed_v8_material_control import MODES
from scripts.flexed_v8_material_protocol import CLOCK,RELATION_GROUPS,controls,trial,files,ARM,BASE


class Unsupported(Exception):
    """Unavailable material or incompatible request. Never synthesize a score."""


def verified_run(cfg,method):
    path=BASE/cfg["id"]
    ep=path/method
    if not (ep/"digests.json").is_file():
        raise Unsupported("unsealed")
    reg=path/"registration.json"
    if read(reg)["config"]!=cfg or read(ep/"start.json")["registration"]!=digest(reg):
        raise ValueError("Unexpected version")
    files(cfg,read(reg))
    for key,expected in read(ep/"digests.json").items():
        if digest(ep/key)!=expected:
            raise ValueError("Changed log or image")
    p=ep/"private/robot"
    calls=lines(p/"model_calls.jsonl")
    for q in calls:
        if (q["model"]!=cfg["model"] or q["reasoning_effort"]!=cfg["effort"]
                or q["input"].get("authorized_task")!=cfg["instruction"]):
            raise ValueError("Incompatible deployment")
    return p,calls


def seconds(job):
    return job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"]


def pixels(root,job,view):
    ids=shown_ids(job["input"])
    if len(ids)!=1 or len(job["image_sha256"])!=1:
        raise Unsupported("not-single-image")
    meta=read(root/(ids[0]+".json"))
    data=(root/(ids[0]+".jpg")).read_bytes()
    if (not meta["key"]==view or meta["image_id"]!=ids[0] or
            meta["sha256"]!=job["image_sha256"][0] or sha256(data).hexdigest()!=meta["sha256"]
            or meta["received"]>job["dispatched_monotonic_seconds"]):
        raise ValueError("Image binding")
    return data


class Recording:
    def __init__(self,n,donor):
        self.cfg=cfg=trial(n)
        self.schema=controls(cfg)["inspection"]
        source,ordinary=verified_run(cfg,"flexed")
        if not ordinary or not (ordinary[0].get("output") or {}).get("work"):
            raise Unsupported("no-opening-offer")
        self.start=ordinary[0]
        self.first=pixels(source,self.start,"H")
        root,calls=verified_run(cfg,donor)
        receipts={r["call"]:r for r in lines(root/"scheduler.jsonl") if r["event"]=="receipt"}
        self.material={}
        self.sensors={}
        for i,job in enumerate(calls,1):
            q=job["input"].get("question_photos")
            if not q:
                continue
            if len(q)!=1:
                raise Unsupported("different-question-width")
            if job.get("error"):
                raise Unsupported("service-failure")
            key=q[0]["view"]
            if key in self.material:
                raise Unsupported("repeated-question")
            records=(job.get("output") or {}).get("records") or []
            if (len(records)!=1 or key not in receipts.get(i,{}).get("accepted",[])
                    or job["instructions_sha256"]!=sha256(read_instruction(self.schema).encode()).hexdigest()
                    or records[0].get("evidence_image_id")!=q[0]["image_id"]
                    or q[0]["field"]!=self.schema.name(key) or records[0].get("object_id")!=key):
                raise Unsupported("incompatible-or-unresolved")
            self.material[key]=pixels(root,job,key)
            self.sensors[key]=(seconds(job),records[0])
        if not self.material:
            raise Unsupported("no-dedicated-sensors")

    def __call__(self,body):
        return Playback(body,self)


class Playback:
    def __init__(self,body,tape):
        from types import SimpleNamespace
        self.env=body
        self._tape=tape
        self.env.pixels=self.pixels
        self.calls=0
        self.request_budget=SimpleNamespace(limit=14)
        self.wall_seconds=0.
        self.dispatch_signal=None
        self.asked=[]
        self.held=None
        self.used=set()

    def pixels(self,k):
        if k=="H":
            return self._tape.first
        if k not in self._tape.material:
            raise Unsupported("absent-photo")
        return self._tape.material[k]

    def slot(self,k=None):
        k=k or self.env.active
        start=self.env.now
        self.held=k
        if k=="H":
            dt=seconds(self._tape.start)
        elif k in self._tape.sensors and k not in self.used:
            dt=self._tape.sensors[k][0]
        else:
            raise Unsupported("unobserved-service")
        self.wall_seconds+=dt
        self.env.spans.append((start,start+dt,"model",self.calls))
        return start+dt

    def request(self,prompt,data,images):
        q=data.get("question_photos") or []
        if not self.calls:
            if (data["authorized_task"]!=self._tape.cfg["instruction"] or q or
                    len(images)!=1 or images[0]["data"]!=self._tape.first):
                raise ValueError("Different opening input")
            self.calls=1
            self.env.now=self.slot("H")
            return deepcopy(self._tape.start["output"])
        if not q:
            raise Unsupported("ordinary-handoff")
        if len(q)!=1:
            raise Unsupported("new-width")
        key=q[0]["view"]
        if self.dispatch_signal is None:
            self.calls+=1
            self.env.now=self.slot(key)
        pic=q[0]["image_id"]
        if key in self.used or self.held!=key or key not in self._tape.sensors:
            raise Unsupported("changed-inference")
        at=next(a for a,_,job,call in self.env.spans if job=="model" and call==self.calls)
        if (len(images)!=1 or images[0]["data"]!=self.pixels(key) or shown_ids(data)!=[pic]
                or read(self.env.root/(pic+".json"))["received"]>at
                or q[0]["field"]!=self._tape.schema.name(key)):
            raise ValueError("Unbound historical inference")
        self.used.add(key)
        self.asked.append((key,pic))
        # Rename only the exposure handle of the virtual flight. Preserve
        # the original pixels, requested field, object and reported facts.
        row=deepcopy(self._tape.sensors[key][1])
        row["evidence_image_id"]=pic
        return dict(records=[row])

    def required(self,delivered,submitted):
        if set(delivered)!=set(self._tape.sensors):
            raise Unsupported("different-final-fields")
        if any(r["facts"]!=self._tape.sensors[r["object_id"]][1]["facts"] for r in submitted):
            raise ValueError("Changed measurement")
        return set(delivered)


def audit(n):
    cfg=trial(n)
    history=dict(read(cfg["history"]),two_views=read(CLOCK))
    rows=[]
    for donor in ARM:
        try:
            tape=Recording(n,donor)
        except Unsupported as error:
            rows.append(dict(group=n,source=donor,status=str(error)))
            continue
        for mode in (*MODES,"protected","local-rate"):
            extra=mode in ("protected","local-rate")
            try:
                result=run(n,(),0.,"full" if extra else mode,history,recording=tape,extras=dict(
                           protect_next_wait=extra,observed_rate=mode=="local-rate"))
                rows.append(dict(result,group=n,source=donor,mode=mode,status="conditional"))
            except Unsupported as error:
                rows.append(dict(group=n,source=donor,mode=mode,status=str(error)))
    return rows


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("group",type=int,choices=RELATION_GROUPS)
    ap.add_argument("file",type=Path)
    args=ap.parse_args()
    results=audit(args.group)
    write(args.file,results)
    for item in results:
        print(item["source"],item.get("mode",""),item["status"],item.get("elapsed"),item.get("calls"))
