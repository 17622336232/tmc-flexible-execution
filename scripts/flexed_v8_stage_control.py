"""Complete event tests on the original executor. No online or physical requests.

The deliberately different service clocks are hypotheses. They are not drawn
from these scenarios' actual outcomes. The robot knows the issued camera
contract and past logs, never the simulator's clock setting or answer mask.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
from itertools import product
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.referee import read
from scripts.flexed_v8_material_protocol import controls,trial,PAIRS,history_path
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_material_ablation import Answers,masks,run
from scripts.flexed_v8_stage_bank import BANK,TEMPLATES


# Single response, upload, four-photo response, upload. Each call has one
# service slot, and the ratio is deliberately adverse in the third profile.
PHASES={"short":(3.4,.95,5.4,1.05),"ordinary":(4.5,1.2,6.5,1.3),
        "group-tail":(4.5,1.2,11.,1.3),"long":(9.25,2.3,10.,2.45),
        "no-window":(5.,5.,6.5,6.5)}
VERSIONS={"prior":{},"camera":dict(typed_camera=True),
          "matched":dict(typed_camera=True,phase_pricing=True),
          "aligned":dict(typed_camera=True,phase_pricing=True,frame_rejoin=True),
          "return":dict(typed_camera=True,phase_pricing=True,frame_rejoin=True,stage_cost=True),
          "conditional":dict(typed_camera=True,phase_pricing=True,frame_rejoin=True,stage_cost=True,phase_history=True),
          "calendar":dict(typed_camera=True,phase_pricing=True,frame_rejoin=True,stage_cost=True,program_calendar=True),
          "sensors":dict(typed_camera=True,phase_pricing=True,frame_rejoin=True,stage_cost=True,program_calendar=True,
                         phase_history=True),
          "separate":dict(typed_camera=True,phase_pricing=True,disable_grouping=True)}
VERSIONS.update(arrival=dict(VERSIONS["calendar"],arrival_exchange=True),
                measured=dict(VERSIONS["sensors"],arrival_exchange=True))
VERSIONS.update(panel=dict(VERSIONS["arrival"],phase_history=True,panel_only=True),
                outcome=dict(VERSIONS["arrival"],phase_history=True,panel_only=True,panel_outcomes=True))


def prior(n,bank):
    cfg=trial(n)
    return dict(read(cfg["history"]),two_views=read(history_path(cfg)),series=read(PAIRS),
                stage_series=bank["series"],stage_bank=bank)


def verified_exposures(env,delivered,asked):
    """Join report to the actual shutter through the issued image identifier."""
    final={}
    for k,image in delivered.items():
        if (k,image) not in asked:
            raise ValueError("Unasked source in report")
        meta=read(env.root/(image+".json"))
        name=meta["exposure"]
        src=env.frames.get(name)
        if (not src or src["key"]!=k or src["epoch"]!=env.epoch or
                any(src[z]!=meta[z] for z in ("epoch","key","received","sha256")) or
                sha256((env.root/(name+".jpg")).read_bytes()).hexdigest()!=src["sha256"]):
            raise ValueError("Wrong exposure or untraceable photo in report")
        final[k]=name
    return final


class StageCamera(Answers):
    def __init__(self,body,camera,bits,periods):
        super().__init__(body,camera,tuple(bits),periods[0])
        self.periods=periods
        self.submissions={}
        self.widths=[]
        self.starts={}
        self.accepted={}
        self.returned={}

    def slot(self):
        width=getattr(self.dispatch_signal,"width",1)
        dur,setup=self.periods[(2 if width>1 else 0):][:2]
        if self.calls==1:
            dur,setup=6.,1.
        self.starts[self.calls]=self.env.now
        self.submissions[self.calls]=setup
        self.wall_seconds+=dur
        self.env.spans.append((self.env.now,self.env.now+dur,"model",self.calls))
        return self.env.now+dur

    def write_elapsed(self):
        return self.submissions[self.calls]

    def request(self,prompt,data,images):
        if self.dispatch_signal is None and not self.calls:
            return super().request(prompt,data,images)
        questions=data.get("question_photos") or ()
        if not questions or not prompt:
            raise ValueError("Handback or extra request in an undamaged control")
        # A live escrow can occupy the only retention slot. The controller
        # can still read a freshly authorised view, without concurrent motion.
        if self.dispatch_signal is None:
            self.calls+=1
            if len(questions)!=1:
                raise ValueError("Unsupported synchronous group")
            self.env.now=self.slot()
        if self.calls>self.request_budget.limit:
            raise ValueError("Unbudgeted request")
        ids=shown_ids(data)
        if not (len(questions)==getattr(self.dispatch_signal,"width",1)==len(images)==len(ids)>0
                and ids==[q["image_id"] for q in questions] and len(set(ids))==len(ids)):
            raise ValueError("Question count or source mismatch")
        self.widths.append(len(ids))
        rows=[]
        for q,image in zip(questions,images):
            k=q["view"]
            i=q["image_id"]
            meta=read(self.env.root/(i+".json"))
            if (meta["key"]!=k or meta["received"]>self.starts[self.calls] or
                    meta["sha256"]!=sha256(image["data"]).hexdigest() or k in self.accepted):
                raise ValueError("Wrong, duplicate or premature observation")
            if k[0]=="D" and not getattr(self.schema,"pair_sources",False):
                prior="S"+k[1:]
                if prior not in self.accepted or not self._answers[int(k[1:])-1]:
                    raise ValueError("Unreleased semantic question")
                if self.schema.collective and len([s for s in self.accepted if s.startswith("S")])!=4:
                    raise ValueError("Missing whole-row barrier")
            self.asked.append((k,i))
            rows.append(dict(object_id=k,facts=self.observation(k),evidence_image_id=i))
        self.accepted.update({r["object_id"]:self.env.now for r in rows})
        self.returned.update({r["object_id"]:self.starts[self.calls]+self.periods[2 if len(ids)>1 else 0]
                              for r in rows})
        return dict(records=rows)

    def required(self,delivered,records):
        # Only the post-run verifier can see both the whole answer mask and the report.
        self.final_exposures=verified_exposures(self.env,delivered,self.asked)
        spec=self.schema
        present=set(delivered)
        if getattr(spec,"single_target",False):
            i=self._answers.index(True)+1
            need={"S"+str(i),"D"+str(i)}
        else:
            need={"S%d"%i for i in range(1,5)}
            need.update("D"+str(i+1) for i,b in enumerate(self._answers) if b)
        if not need<=present or any(r["facts"]!=self.observation(r["object_id"]) for r in records):
            raise ValueError("Missing required fact or altered answer")
        for start,_,kind,k in self.env.spans:
            if kind not in ("photo","move"):
                continue
            if k.startswith("D") and not getattr(spec,"pair_sources",False):
                key="S"+k[1:]
                if getattr(spec,"precollect",False):
                    ready=min(f["received"] for f in self.env.frames.values() if f["key"]==key)
                    if not self._answers[int(k[1:])-1] and start>=self.returned[key]+1e-7:
                        raise ValueError("Started an action after disqualification")
                elif spec.collective:
                    ready=max(self.accepted["S%d"%i] for i in range(1,5))
                else:
                    ready=self.accepted[key]
                if ready>start:
                    raise ValueError("Premature approach or shutter")
        return need


def cell(n,bits,profile,version,h,*,mode="full",changes=None,examine=None):
    opts=dict(disable_grouping=False)
    opts.update(VERSIONS[version])
    if changes:
        opts.update(changes)
    events=[]
    periods=PHASES[profile]
    box=[]
    def camera(body):
        model=StageCamera(body,controls(trial(n))["inspection"],bits,periods)
        box.append(model)
        return model
    row=run(n,bits,periods[0],mode,h,extras=opts,recording=camera,upload=periods[1],
            omit_order=True,examine=events.extend)
    e=next((e for e in events if e.get("stage")=="grouping"),{})
    if e and bool(e["changed"])!=(box[0].widths[0]>1):
        raise ValueError("Unexecuted choice of reading width")
    if examine:
        examine(events,box[0])
    return dict(row,version=version,profile=profile,width=box[0].widths[0],gate=e.get("why","disabled"),
                projected_s=round(e.get("scores",{}).get("together",{}).get("gain_s",0.),6),
                measured_total_s=round(row["elapsed"]+row["cpu_ms"]*.001,6))


def grid(versions):
    bank=read(BANK)
    for task,n in TEMPLATES:
        h=prior(n,bank)
        for bits,profile in product(masks(n),PHASES):
            for version in versions:
                try:
                    item=dict(cell(n,bits,profile,version,h),task=task)
                except Exception as e:
                    raise RuntimeError((task,n,bits,profile,version)) from e
                yield item


def comparison(data,versions):
    expected={(n,"".join(str(int(x)) for x in mask),profile,v)
              for name,n in TEMPLATES for mask in masks(n) for profile in PHASES for v in versions}
    items={(r["scope"],r["case"],r["profile"],r["version"]):r for r in data}
    if len(items)!=len(data) or set(items)!=expected:
        raise ValueError("Incomplete comparison")
    for task,n in TEMPLATES:
        for profile in PHASES:
            for version in versions:
                rows=[r for r in data if (r["scope"],r["profile"],r["version"])==(n,profile,version)]
                old=[items[n,r["case"],profile,versions[0]] for r in rows]
                delta=[x["elapsed"]-y["elapsed"] for x,y in zip(old,rows)]
                if len({r["width"] for r in rows if not r["expired"]})>1:
                    raise ValueError("Early knowledge of future readings")
                yield dict(task=task,profile=profile,version=version,cases=len(rows),
                           **{k:sum(r[k] for r in rows) for k in ("P","G","W","expired")},
                           combined=sum(r["width"]>1 for r in rows),
                           **{k:round(mean(r[k] for r in rows),5) for k in
                              ("elapsed","calls","wait","overlap","travel","shots","cpu_ms","measured_total_s")},
                           faster=sum(v>1e-5 for v in delta),slower=sum(v< -1e-5 for v in delta),
                           gain_s=round(mean(delta),6))


if __name__=="__main__":
    arg=ArgumentParser()
    arg.add_argument("file",type=Path)
    arg.add_argument("--read",action="store_true")
    arg.add_argument("--reference",type=Path,help="Already measured control series")
    arg.add_argument("--table",type=Path)
    arg.add_argument("--versions",nargs="+",choices=list(VERSIONS),default=["prior","matched"])
    opt=arg.parse_args()
    if opt.reference and not opt.read:
        arg.error("Use --read with --reference to compare two preserved files")
    if opt.read:
        raw=([r for r in read(opt.reference) if r["version"]==opt.versions[0]]+
             [r for r in read(opt.file) if r["version"] in opt.versions[1:]]
             if opt.reference else read(opt.file))
    else:
        import json
        raw=[]
        with opt.file.with_suffix(".events.jsonl").open("x") as log:
            for row in grid(opt.versions):
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
                raw.append(row)
        write(opt.file,raw)
    for v in opt.versions:
        a=[r for r in raw if r["version"]==v]
        print(v,len(a),round(mean(r["measured_total_s"] for r in a),4),
              Counter(r["width"] for r in a),sum(r["expired"] for r in a))
    table=list(comparison(raw,opt.versions))
    if opt.table:
        save_table(opt.table,table)
