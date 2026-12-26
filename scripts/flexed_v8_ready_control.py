"""One conditional mechanism, not a fresh service speed measurement.

The controller acts on a *synthetic* survey history and the fixed
historical scalar-camera history for labels. Each run gets an explicit
future survey clock in the simulator only. Pair clocks are stressed on
all four in-sample historical panels. No image, answer or permission is
transferred from an older mission. The camera verifies the actuation
history, issue time, image digest and the receipt for every prerequisite.
"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from research.flexed_v8 import material_execution,ready_pair
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_field_protocol import SUBMISSIONS,SUB_HASH
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_scalar_control import Camera,evaluate,PHASES
from scripts.flexed_v8_stage_control import masks
from scripts.flexed_v8_stage_control import prior,BANK


def archive():
    if digest(SUBMISSIONS)!=SUB_HASH:
        raise ValueError("Camera archive changed")
    b=read(SUBMISSIONS)
    items=b["detail"]
    sig={r["shape"] for r in items}
    if len(sig)!=1 or len(items)!=4 or len({r["block"] for r in items})!=4:
        raise ValueError("Unmatched label timing")
    return dict(series=[],detail=items,services=[j for j in b["services"] if j["shape"] in sig])


def play(history,bank,panel,mask,service,enabled,*,forecast=True,examine=None,
         survey=None,settings=None):
    """Bind delay by the jobs actually issued, never by a hidden label."""
    method=material_execution.MaterialWork.during
    info={}
    class Timed(Camera):
        issued=()
        used=0
        fronts=0
        def slot(self):
            if self.calls>1 and self.issued and survey and all(k.startswith("S") for k in self.issued):
                a,b=survey
                batch=len(self.issued)==4
                group=b if batch else a
                index=0 if batch else self.fronts
                duration=group["duration"][index],group["write_s"][index]
                self.fronts+=len(self.issued)
                before=self.periods
                try:
                    self.periods=duration+duration
                    return super().slot()
                finally:
                    self.periods=before
            if self.calls<2 or not self.issued or not all(k.startswith("D") for k in self.issued):
                return super().slot()
            # Assign the next observed service in this panel. Reuse the
            # clocks cyclically if more than two labels are required.
            if len(self.issued)==2:
                d=panel["together"][0]
            elif len(self.issued)==1:
                d=panel["each"][self.used%2]
            else:
                raise ValueError("Only one or two labels supported")
            self.used+=len(self.issued)
            before=self.periods,self.duo
            duration=d["duration"],d["write_s"]
            try:
                self.periods=duration+duration
                self.duo=duration
                return super().slot()
            finally:
                self.periods,self.duo=before
    def request(work,ask,model,*a,**k):
        model.issued=work.group
        try:
            return method(work,ask,model,*a,**k)
        finally:
            model.issued=()
    def observe(log,model):
        offers=[v for v in log if v.get("estimator")=="two-released-photos"]
        grouped=[v for v in offers if v["selected"]=="together"]
        consumed=[v for v in log if v["event"]=="consumed-material"]
        if grouped:
            if len(grouped)!=1 or not grouped[0]["proof"]["ok"] or not grouped[0]["reference"]["ok"]:
                raise ValueError("Missing paired certificate")
            sites=tuple(grouped[0]["sites"])
            sequence=tuple(k for k,_ in model.asked)
            if (len(sites)!=2 or sequence[-2:]!=sites or model.widths[-1]!=2
                    or len(set(sequence))!=len(sequence)
                    or not any(v["site"]==sites[0] and v["photo"]==model.asked[-2][1] for v in consumed)):
                raise ValueError("Lost the first exposure")
        info.update(retained=len(consumed),ready=len(offers),accepted=len(grouped),
                    checked=sum(bool(x.get("terminal_pairs")) for x in log),
                    price=sum(any(p["minimum_s"] is not None for p in x.get("terminal_pairs",())) for x in log),
                    repriced=sum(x.get("changed_cells",0)>0 for x in log),
                    launches=" ".join(str(v["step"])+"-"+v["site"] for v in log if v["event"]=="advance"),
                    initial=model.widths[0],issued=len(model.asked),admitted=len(model.final_exposures))
        if examine:
            examine(log,model)
    old=ready_pair.forecast
    with patch.object(material_execution.MaterialWork,"during",request),\
         patch.object(ready_pair,"forecast",old if forecast else lambda *a:None),\
         patch.dict(PHASES,{"ordinary":(service,1.,10.,1.)}),\
         patch("scripts.flexed_v8_material_protocol.mission_costs",lambda cfg,h:h):
        result=evaluate(76,mask,"ordinary","supported-pair",history,bank,
                        options=dict(settings or {},ready_pair=enabled,staged_quotes=True),
                        watch=observe,camera_class=Timed)
    return dict(elapsed_s=result["elapsed"],wait_s=result["wait"],motion_s=result["travel"],
                cpu_ms=result["cpu_ms"],expired=result["expired"],calls=result["calls"],
                P=result["P"],G=result["G"],**info)


def surface(h):
    """Specified favorable *history*, varying actual positives including none."""
    samples=[dict(status="complete",field="box_count",n=1,outcome=[1],block="artificial-%02d"%i,
                    duration=15.,write_s=1.) for i in range(4)]
    return dict(h,two_views=samples,series=[],stage_series=[])


def controls(bank,h):
    for mask,late,(idx,panel) in product(masks(76),(1.,4.5,9.25,14.),enumerate(bank["detail"],1)):
        for arm,active,fore in (("previous",False,False),("release-only",True,False),("joint",True,True)):
            yield dict(mask="".join(str(int(x)) for x in mask),service_s=late,panel=idx,arm=arm,
                       **play(h,bank,panel,mask,late,active,forecast=fore))


def empirical(bank,archive_bank):
    """Matched first-pass service clocks, held out of first-pass pricing.

    Keep missing and censored panels in training for *other* traces.
    No unobserved fourth answer for a timed-out prefix. Same in-sample
    label clocks as above, so this is still a development sensitivity.
    """
    from research.flexed_v8.panel_timing import historical_pairs,valid_shape
    from scripts.flexed_v8_joint_protocol import OPTIONS
    rows,audit=historical_pairs(archive_bank["series"],"box_count",4,uniform=True)
    if audit.get("reject") or not rows:
        raise ValueError("No empirical sweep panels")
    for i,(key,a,b,_) in enumerate(rows,1):
        if not (valid_shape(a,4,45.) and valid_shape(b,1,45.)):
            yield dict(sweep=i,mask="",panel="",arm="",why="unsupported-"+a["status"])
            continue
        left={k:[v for v in archive_bank[k] if v["block"]!=key] for k in ("series","legs")}
        h=prior(76,left)
        h.update(two_views=[],series=[])
        for mask,(idx,panel),enabled in product(masks(76),enumerate(bank["detail"],1),(False,True)):
            r=play(h,bank,panel,mask,4.5,enabled,survey=(a,b),settings=dict(OPTIONS,panel_only=False))
            yield dict(sweep=i,mask="".join(str(int(x)) for x in mask),panel=idx,
                       arm="joint" if enabled else "previous",why="",**r)


def summarize(data):
    def key(r):
        return r["mask"],r["service_s"],r["panel"]
    index={(key(r),r["arm"]):r for r in data}
    if len(index)!=len(data) or len(data)!=16*4*4*3:
        raise ValueError("Missing or duplicated stress point")
    for arm in ("previous","release-only","joint"):
        rows=[r for r in data if r["arm"]==arm]
        diff=[index[key(r),"previous"]["elapsed_s"]-r["elapsed_s"] for r in rows]
        print(arm,len(rows),"s",round(mean(r["elapsed_s"] for r in rows),4),
              "early",sum(r["price"] for r in rows),"used",sum(r["accepted"] for r in rows),
              "expirations",sum(r["expired"] for r in rows),"wins/losses",
              sum(v>.0001 for v in diff),sum(v<-.0001 for v in diff),
              "net",round(mean(diff),5),"range",min(diff),max(diff))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--table",type=Path)
    p.add_argument("--history",action="store_true")
    opt=p.parse_args()
    if opt.history:
        from collections import Counter
        rows=list(empirical(archive(),read(BANK)))
        keys=tuple(dict.fromkeys(k for r in rows for k in r))
        rows=[{k:r.get(k,"") for k in keys} for r in rows]
        print("unsupported",[r["why"] for r in rows if r["why"]])
        for arm in ("previous","joint"):
            sub=[r for r in rows if r["arm"]==arm]
            print(arm,len(sub),Counter(r["initial"] for r in sub),
                  "s",round(mean(r["elapsed_s"] for r in sub),4),"ready",sum(r["accepted"] for r in sub),
                  "expired",sum(r["expired"] for r in sub))
    else:
        rows=list(controls(archive(),surface(prior(76,read(BANK)))))
        summarize(rows)
    if opt.table:
        save_table(opt.table,rows)
