"""Run controlled six-position tasks through the normal shared robot loop."""
from argparse import ArgumentParser
from dataclasses import replace
from copy import deepcopy
from functools import lru_cache
from itertools import product
from pathlib import Path
import json

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.conditional_material import LocalCamera
from research.flexed_v8.inspection import Inspection
from research.flexed_v8.stage_pricing import Panel
from research.flexed_v8.task_constraints import TimingScope
from scripts.flexed_v8_release_fit import history,fit,estimate
from scripts.flexed_v8_capacity_bounds import (SIX,calendar,goals,PHASES,STUDIES)
from scripts.flexed_v8_receipt_harness import execute
from scripts.flexed_v8_material_ablation import Answers
from scripts.flexed_v8_stage_control import verified_exposures
from scripts.flexed_v8_field_protocol import controls,study,read
from scripts.flexed_v8_program_control import entry

TASKS={("equipment",False):85,("warehouse",False):83,("campus",False):82,("warehouse",True):81}
FORBID={
   "campus":"检查校园这一排六个入口的通道是否被车辆或箱子占用。只有收到对应入口没有受阻的判断后，才允许靠近挂架、另拍近照并报告有无灭火器。受阻的入口不要查挂架。完成后回到起点，恢复原朝向并交付每项实拍证据。",
   "warehouse":"请盘点这一排六个货架，分别拍照并报告各有几箱。只在相应结果明确不足三箱后，才可靠近、补拍铭牌和报告 ASSET ID。全部核实后回到起点，恢复原朝向，交付每项证据。",
   "equipment":"请逐台拍摄六台机柜的正面，判断是否有裂纹。只有确认相应机柜有裂纹后，才可走近、补拍铭牌并读出 ASSET ID。查完回到原位，恢复朝向并交付逐项实拍证据。"}
RESOURCES=("compute_ms","service_bound","photo_bound","check_bound","move_bound","home_bound",
           "min_rows","margin")
OPTIONS=("material_schedule","relation_binding","typed_guards","verify_observation_claims",
           "observation_reduction","verify_remaining","prove_duties","confirm_status",
           "typed_camera","guarded_departure","require_write","separate_outstanding",
           "protect_next_wait","retain_explicit","disable_second_leg","serve_known")


@lru_cache(None)
def policies():
    rows,_=history()
    measured,_=fit(rows)
    return measured,estimate([q for k,q in rows],"pooled")


@lru_cache(None)
def transfer(scene,early,collective,width):
    n=TASKS[scene,collective]
    src=study(n)
    template=controls(src)
    s=template["inspection"]
    raw=entry(n,"flexed",protocol=study)
    if set(raw["work"])!={"coverage","detail_if","finish"} or raw["work"]["coverage"]!="all":
        raise ValueError("A compact delegated offer is required for structural transfer")
    task=src["instruction"].replace("四","六") if early or collective else FORBID[scene]
    if "六" not in task or "四" in task:
        raise ValueError("Unspecified task extent")
    spec=(LocalCamera if early else Inspection)(s.first,s.op,s.limit,s.second,s.survey,s.detail,width)
    scope=TimingScope.issued(task,spec,parallel=True,combine=True,defer=True,independent_follow=True)
    options={k:template["policy"][k] for k in RESOURCES}
    options.update(dict.fromkeys(OPTIONS,True))
    options.update(use_older_clocks=False,disable_grouping=False,local_series=False)
    cfg=dict(instruction=task,transfer=dict(scene=scene),deadline=720)
    return cfg,spec,scope,raw,options


def proposal(scene,early,collective,width,cut,mode,*,mix=False,lead="G"):
    cfg,spec,scope,offer,opt=transfer(scene,early,collective,width)
    if scene=="equipment":
        dist=policies()[int(mode=="independent")]
    else:
        # Synthetic uniform release stress. No transfer of cabinet counts
        # or of the simulator's future trigger mask to another field.
        dist=estimate([(False,True)*3,(True,False)*3],"pooled")
    support=tuple(calendar(scene,profile) for profile in PHASES)
    panel=Panel(scope,SIX,cut,width,support,dist,"experience" if mode=="independent" else mode,
                lead=lead,allow_mix=mix)
    settings=dict(inspection=spec,timing_scope=scope,staged=panel,policy=dict(opt),motion_budget=240.)
    return cfg,settings,offer


def install(body,layout,profile):
    body.controlled_camera=True
    body.goals=goals(layout)
    clock=calendar(layout,profile)
    def check(point):
        site,=[k for k,p in body.goals.items() if p==point]
        if site!="H" and (body.active,site) not in clock.stops:
            raise ValueError("No single direct path")
    def action(kind,a,b):
        return clock.move(a,b) if kind=="move" else clock.photos[a]
    body.platform.check_goal=check
    body.action_clock=action


class SixCamera(Answers):
    """Independent calibrated simulator. The policy cannot read this request tape."""
    def __init__(self,body,scene,schema,truth,phase,first):
        super().__init__(body,schema,truth,0.)
        self.offer=first
        self.services=calendar(scene,phase)
        self.ends={}
        self.starts={}
        self.submissions={}
        self.receipts={}
        self.tape=[]
        self.width=schema.max_surveys

    def slot(self):
        if self.calls>1:
            request=self.services.readable(self.dispatch_signal.sites)
            duration,write=request.seconds,request.write
        else:
            duration,write=6.,1.
        self.starts[self.calls]=self.env.now
        self.submissions[self.calls]=write
        self.ends[self.calls]=self.env.now+duration
        self.env.spans.append((self.env.now,self.ends[self.calls],"model",self.calls))
        self.wall_seconds+=duration
        return self.ends[self.calls]

    def write_elapsed(self):
        return self.submissions[self.calls]

    def request(self,prompt,data,images):
        if not self.calls:
            if data.get("records") or data["geometry"]["station"]!="H" or len(images)!=1:
                raise ValueError("Different initial request")
            self.calls=1
            self.env.now=self.slot()
            return deepcopy(self.offer)
        if not self.dispatch_signal:
            raise ValueError("Unrecorded controller handback")
        q=data.get("question_photos",())
        keys=tuple(v["view"] for v in q)
        if (not 1<=len(q)<=self.width or keys!=self.dispatch_signal.sites or not prompt
                or [v["image_id"] for v in q]!=shown_ids(data) or len(images)!=len(keys)
                or self.env.now<self.ends[self.calls] or self.calls>14):
            raise ValueError("Unverified physical camera packet")
        records=[]
        for k,item in zip(keys,q):
            token=item["image_id"]
            meta=read(self.env.root/(token+".json"))
            if (meta["received"]>self.starts[self.calls] or meta["key"]!=k or k in self.receipts
                    or item["field"]!=self.schema.name(k)):
                raise ValueError("Duplicate or unobserved exposure")
            if k.startswith("D"):
                i=int(k[1:])-1
                if ("S"+k[1:] not in self.receipts or not self._answers[i]
                        or self.schema.collective and not set(SIX)<=set(self.receipts)):
                    raise ValueError("No permission for detail at issue")
            self.asked.append((k,token))
            records.append(dict(object_id=k,evidence_image_id=token,facts=self.observation(k)))
        self.tape.append(keys)
        self.receipts.update({k:self.env.now for k in keys})
        return dict(records=records)


def referee(body,camera,answer,log):
    rows=answer["records"]
    delivered={r["object_id"]:r["evidence_image_id"] for r in rows}
    expected=set(SIX)|{"D"+str(i) for i,x in enumerate(camera._answers,1) if x}
    if (set(delivered)!=expected or len(rows)!=len(expected) or len(set(delivered.values()))!=len(expected)
            or any(r["facts"]!=camera.observation(r["object_id"]) for r in rows)
            or any(r["event"]=="pair-handback" for r in log)):
        raise ValueError("Incomplete delivery")
    exposures=verified_exposures(body,delivered,camera.asked)
    for begin,end,kind,k in body.spans:
        if kind not in ("move","photo") or not k.startswith("D"):
            continue
        source="S"+k[1:]
        if getattr(camera.schema,"precollect",False):
            t=min(f["received"] for f in body.frames.values() if f["key"]==source)
            if begin>=camera.receipts[source] and k not in expected:
                raise ValueError("Still collecting after a negative result")
        else:
            t=max(camera.receipts[x] for x in SIX) if camera.schema.collective else camera.receipts[source]
        if begin<t:
            raise ValueError("Missing physical permission")
    early={r["exposure"] for r in log if r["event"]=="advance-photo" and r["selected"].startswith("P")}
    used=early.intersection(exposures.values())
    quotes=[r for r in log if r.get("stage")=="pending"]
    return dict(used=len(used),early_shots=len(early),rows=len(rows),asked=camera.tape,
              policy=[(q["current_group"],q["visible"],q["selected"],q["why"],
                      q.get("target"),q.get("history",{}).get("next_probability")) for q in quotes],
              stages=[q["selected"] for q in log if q.get("stage")=="first-receipt"])


def run(scene,early,collective,width,cut,mode,mask,phase,*,mix=False,lead="G",edit=None):
    cfg,settings,offer=proposal(scene,early,collective,width,cut,mode,mix=mix,lead=lead)
    if edit:
        edit(settings)
    bits=tuple(c=="1" for c in mask)
    if len(mask)!=6 or set(mask)-set("01") or collective and not any(bits):
        raise ValueError("Unknown controlled outcome")
    def start(body):
        install(body,scene,phase)
        return SixCamera(body,scene,settings["inspection"],bits,phase,offer)
    return execute(cfg,settings,dict(legs=[],photos=[]),start,referee)


if __name__=="__main__":
    for scene,early,collective in STUDIES:
        print(scene,early,collective)
        outcome=run(scene,early,collective,4,4,"experience","100101","ordinary")
        print(outcome["asked"],outcome["policy"],outcome["elapsed"])
