"""Prospective changes of the common camera and scheduling on a closed loop.

Each comparison branch receives identical synthetic arguments. These checks
diagnose policy sensitivity, not accuracy, service speed or natural success.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean
import json

from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_joint_control import NAMES
from scripts.flexed_v8_joint_protocol import GROUPS,BANK
from scripts.flexed_v8_stage_control import StageCamera,prior,masks,run,PHASES
from scripts.flexed_v8_material_protocol import controls,trial
from research.flexed_v8.referee import read

# Durations for an extra two-image *detail* reading, kept separate from
# the four-image first pass. The tail profile gives it no speed advantage.
DUOS={"short":(4.6,1.),"ordinary":(5.6,1.25),"group-tail":(10.5,1.5),
      "long":(9.8,2.4),"no-window":(6.,6.)}
VARIANTS=("unchanged","all-fields","supported","supported-pair")


class Camera(StageCamera):
    def __init__(self,*args,duo,**kwargs):
        super().__init__(*args,**kwargs)
        self.duo=duo
        self.ends={}
        self.sent={}

    def slot(self):
        old=self.periods
        if getattr(self.dispatch_signal,"width",1)==2:
            self.periods=old[:2]+self.duo
        try:
            t=super().slot()
            self.ends[self.calls]=t
            return t
        finally:
            self.periods=old

    def request(self,prompt,data,images):
        if "instrument" in data:
            from scripts.flexed_v8_sensor_projection import packet
            msg,payload=packet(self.schema,data["question_photos"])
            if (prompt!=msg or payload!=data or
                    any(not item["label"].startswith("HISTORICAL ") for item in images)):
                raise ValueError("Calibrated packet changed")
        result=super().request(prompt,data,images)
        if "instrument" in data:
            self.sent[self.calls]=data
        for q in data.get("question_photos",()):
            self.returned[q["view"]]=self.ends[self.calls]
        return result


def evaluate(n,bits,profile,arm,h,bank,*,options=None,watch=None,mode="full",camera_class=Camera):
    from research.flexed_v8.scalar_history import matched
    from scripts.flexed_v8_sensor_projection import digest_json
    if arm not in VARIANTS:
        raise ValueError("Unregistered combination")
    cfg=controls(trial(n))
    opt=dict(disable_grouping=False,scalar_camera=arm!="unchanged",measured_details=arm=="supported-pair")
    if arm.startswith("supported"):
        opt.update(scalar_shapes=matched(bank,cfg["policy"]["min_rows"]))
    if options:
        opt.update(options)
    trace=[]
    periods=PHASES[profile]
    emulators=[]
    def camera(body):
        v=camera_class(body,cfg["inspection"],bits,periods,duo=DUOS[profile])
        emulators.append(v)
        return v
    r=run(n,bits,periods[0],mode,dict(h,scalar_bank=bank),extras=opt,recording=camera,
          upload=periods[1],omit_order=True,examine=trace.extend)
    model,=emulators
    if watch:
        watch(trace,model)
    choices=[e for e in trace if e.get("stage")=="detail-grouping"]
    if len(choices)>1:
        raise ValueError("More than one final pair")
    full=next((e for e in trace if e.get("stage")=="grouping"),{})
    duo=choices[0] if choices else {}
    checks=[e for e in trace if e["event"]=="camera-contract"]
    if len(checks)!=len(model.sent) or any(e["local_digest"]!=digest_json(e["local"])
            or e["external_digest"]!=digest_json(model.sent[e["call"]]) for e in checks):
        raise ValueError("Lost permission envelope")
    if ((model.widths[0]==4)!=bool(full.get("changed")) or
            (2 in model.widths)!=(duo.get("selected")=="together")
            or any(e["event"]=="invalid-camera-contract" for e in trace)):
        raise ValueError("Unexecuted or ambiguous measurement change")
    if profile=="no-window" and (r["P"] or r["G"]):
        raise ValueError("Future duration used after the service")
    return dict(r,profile=profile,task=NAMES[n],variant=arm,combined=model.widths[0]==4,
                combined_why=full.get("why","unchanged"),duo=2 in model.widths,
                detail_why=duo.get("why","not-applicable"),projected=len(checks),
                total_s=round(r["elapsed"]+r["cpu_ms"]*.001,6))


def generate(bank):
    clocks=read(BANK)
    for n in GROUPS:
        h=prior(n,clocks)
        for mask,p,arm in product(masks(n),PHASES,VARIANTS):
            yield evaluate(n,mask,p,arm,h,bank)


def aggregate(rows):
    store={(r["scope"],r["case"],r["profile"],r["variant"]):r for r in rows}
    expected={(n,"".join(str(int(b)) for b in mask),p,a) for n in GROUPS
              for mask,p,a in product(masks(n),PHASES,VARIANTS)}
    if len(store)!=len(rows) or set(store)!=expected:
        raise ValueError("Incomplete comparison")
    for n,a in product(GROUPS,VARIANTS):
        current=[r for r in rows if r["variant"]==a and r["scope"]==n and not r["expired"]]
        if len({r["combined"] for r in current})>1:
            raise ValueError("Future-conditioned first choice")
    scopes=[("all","all")]+[("task",x) for x in NAMES.values()]+[("profile",p) for p in PHASES]
    for field,k in scopes:
        for a in VARIANTS:
            sub=[r for r in rows if r["variant"]==a and (field=="all" or r[field]==k)]
            vs="supported" if a=="supported-pair" else "unchanged"
            ref=[store[r["scope"],r["case"],r["profile"],vs] for r in sub]
            dif=[q["elapsed"]-r["elapsed"] for q,r in zip(ref,sub)]
            yield dict(scope=field,group=k,arm=a,reference=vs,n=len(sub),
                       event_gain_s=round(mean(dif),6),including_cpu_s=round(mean(
                           q["total_s"]-r["total_s"] for q,r in zip(ref,sub)),6),
                       wins=sum(x>1.e-5 for x in dif),losses=sum(x< -1.e-5 for x in dif),
                       **{s:sum(r[s] for r in sub) for s in ("combined","duo","projected","checks","expired","P","G")},
                       **{s:round(mean(r[s] for r in sub),6) for s in ("calls","wait","elapsed","total_s","cpu_ms")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("bank",type=Path)
    p.add_argument("ledger",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--table",type=Path)
    opt=p.parse_args()
    from scripts.flexed_v8_scalar_bank import checked
    b=checked(opt.bank)
    if not opt.read:
        with opt.ledger.open("x") as s:
            for row in generate(b):
                print(json.dumps(row,allow_nan=False),file=s,flush=True)
    rows=[json.loads(line) for line in opt.ledger.read_text().splitlines()]
    table=list(aggregate(rows))
    for r in table[:len(VARIANTS)]:
        print(*(r[k] for k in ("arm","n","wins","losses","including_cpu_s","combined","duo","expired")))
    print(Counter(r["detail_why"] for r in rows if r["variant"]=="supported-pair"))
    if opt.table:
        save_table(opt.table,table)
