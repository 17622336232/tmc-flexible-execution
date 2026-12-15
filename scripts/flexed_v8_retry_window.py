"""Offline checks for an early ordinary move funded by a possible later re-read."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import monotonic,sleep
from unittest.mock import patch

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import State
from research.flexed_v8.inbound import capacity
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_repair_loop import HISTORY,Row
from scripts.flexed_v8_sweep_lab import Respond,trial

CONFIG=Path("config/flexed_v8_mobile_23.json")


def enumerate_costs(opt,n=5):
    """Independent fixed policy costing with one camera and one service.

    Sensors are acquired only after their movement and release. The
    checker charges the terminal instruction and home confirmation even
    when a particular outcome could avoid one or both.
    """
    m,p,a,c,h=(opt[k+"_bound"] for k in ("move","photo","service","check","home"))
    hop=m+c
    order=tuple("S%d"%i for i in range(1,n+1))
    state=State(order,{},"S1",0.,709.51,12,2,235.,retry_window=True)
    before=capacity(replace(state,retry_window=False),"S2",opt)
    after=capacity(state,"S2",opt)
    rows=[]
    for bits in product((False,True),repeat=n):
        details=tuple(i for i in range(n,0,-1) if bits[i-1])
        for missing in (None,)+order+tuple("D%d"%j for j in details):
            # The first face is photographed, its inquiry is paid.
            t=0.
            legs=sends=0
            for i,k in enumerate(order):
                more=int(i+1<n)
                t+=max(a,more*(hop+p))+c
                sends+=int(i>0)
                legs+=more
                if k==missing:
                    t+=more*hop+p+c+a+c+more*(hop+p)
                    sends+=1
                    legs+=2*more
            # A complete record-only turn and an independent final report.
            t+=p+a+2*c
            sends+=1
            if details:
                jumps=n-details[0]+1
                t+=jumps*hop+p
                legs+=jumps
            for j,k in enumerate(details):
                count=k-details[j+1]+1 if j+1<len(details) else 0
                travel=count*hop+p if count else 0.
                if count==2:
                    t+=max(a,travel)+c
                else:
                    t+=a+c+travel
                legs+=count
                sends+=1
                if "D%d"%k==missing:
                    sends+=1
                    if count==2:
                        # Full departure then a fresh return. The interrupted
                        # first hop cannot have cost more than full departure.
                        t+=2*hop+p+c+max(a,travel)+c
                        legs+=4
                    else:
                        t+=p+a+2*c
            t+=h+p+a+2*c
            sends+=1
            motion=m*legs+h
            rows.append(dict(bits="".join(map(str,map(int,bits))),missing=missing,
                             seconds=t,sends=sends,motion=motion))
    maxima={key:max(v[key] for v in rows) for key in ("seconds","motion","sends")}
    covered=all(maxima[k]<=after[k]+1.e-8 for k in maxima)
    return dict(old=before,new=after,covered=covered,maxima=maxima,count=len(rows),cases=rows)


class TwoLeg(Row):
    """A directly blocked close-up reachable through a previously seen front."""
    interrupt=False

    def __init__(self,root):
        super().__init__(root)
        self.platform.check_goal=self.check
        self.paused=False

    def check(self,p):
        if self.active in ("D4","D5") and p==self.goals[{"D4":"D5","D5":"D4"}[self.active]]:
            exc=ValueError("Use the observed front")
            exc.code="goal_unobserved"
            exc.evidence={"map_query_reason":"not_known_free"}
            raise exc

    def move(self,k,*,single=False,waypoint=None):
        if waypoint:
            if self.visited.get(k)!=waypoint or not single:
                raise ValueError("Unexpected intermediate stop")
            self.route.append("via-"+k)
            self.active=k
            if self.interrupt and not self.paused and k=="S4":
                self.paused=True
                sleep(.12)
            return
        if not single and (self.active,k) in (("D4","D5"),("D5","D4")):
            via="S"+k[1:]
            self.move(via,single=True,waypoint=self.visited[via])
        self.check(self.goals[k])
        super().move(k,single=single)
        if k.startswith("S"):
            self.visited[k]=self.goals[k]


class Recheck(Respond):
    event="observe"
    local=False
    def __init__(self,*a):
        super().__init__(*a)
        if not self.local:
            self.scope.pop("on_record")
        self.scope.update(on_order="any_released")
        self.extra=False

    def request(self,prompt,data,images):
        where=data["geometry"]["station"]
        if self.extra:
            if where!="S5" or where not in self.done or self.calls>=self.request_budget.limit:
                raise ValueError("Unaccounted action-only followup")
            self.extra=False
            self.requests.append(data);self.issued.append([])
            self.calls+=1
            return dict(action=dict(type="move",goal="D5"))
        delay=self.delay
        # Fast terminal reply, before any opportunity to depart.
        if where=="S5":
            self.delay=0.
        resp=super().request(prompt,data,images)
        self.delay=delay
        if where=="S5" and resp["action"].get("goal")=="D5":
            self.extra=True
            resp["action"]=dict(type="record")
        if where=="D5" and where not in self.done:
            if self.event=="cancel":
                resp["work"]=dict(self.scope,on_owed="cancel")
            if self.event in ("observe","record","partial"):
                resp["action"]=dict(type="observe" if self.event=="partial" else self.event)
        return resp

def tightened():
    class Tight(control.RowRobot):
        first_read=True
        def observe(self):
            if self.active()=="D5":
                # Synthetic remaining time, not a measurement or an increase.
                budget=398.5 if self.first_read else 325.5
                self._end=min(self._end,monotonic()+budget)
                self.first_read=False
            return super().observe()
    return Tight


def pressure(opt,event="observe",method="prefetch",*,enabled=True,history=None):
    with patch.object(control,"RowRobot",tightened()):
        class TestActor(Recheck):
            pass
        class Transfer(TwoLeg):
            interrupt=event=="partial"
        TestActor.event=event
        scene=history if history is not None else dict(HISTORY,adjacent_surveys=[])
        result=trial(scene,(True,)*5,missed=("D5",),method=method,delay=.065,flight_type=Transfer,
                     actor_type=TestActor,**dict(opt,recover_while_reading=enabled))
    kept={k:result[k] for k in ("complete","questions","order","dispatches","advances","later","records")}
    kept.update(method=method,intervention=event,enabled=enabled,
                proof=[q for q in result["packet_events"] if q["event"]=="selection"
                       and (q.get("at")=="D5" or q.get("at")=="S1")])
    return kept

def front_loss(opt,site,action,*,history=None,method="prefetch"):
    if not site in ("S1","S2","S3","S4","S5") or action not in ("observe","record","follow"):
        raise ValueError("Unrecognized omission")
    class Missing(Recheck):
        def request(self,prompt,data,images):
            reply=super().request(prompt,data,images)
            if data["geometry"]["station"]==site and site not in self.done and action!="follow":
                reply["action"]=dict(type=action)
            return reply
    source=history if history is not None else dict(HISTORY,adjacent_surveys=[])
    r=trial(source,(True,)*5,missed=(site,),method=method,delay=.055,
            flight_type=TwoLeg,actor_type=Missing,**opt)
    q=r["questions"]
    pos=q.index([site])
    if q[pos+1]!=[site]:
        raise ValueError("Missing front was not reacquired immediately")
    return dict(method=method,field=site,action=action,complete=r["complete"],order=r["order"],
                attempts=r["dispatches"],questions=q,steps=r["advances"])


def redirect(opt,partial,missing,*,history=None,method="prefetch"):
    """A still valid, previously released D is requested immediately."""
    class Override(Recheck):
        changed=False
        def request(self,prompt,data,images):
            here=data["geometry"]["station"]
            reply=super().request(prompt,data,images)
            if not self.changed and here=="D5":
                self.changed=True
                reply.update(action=dict(type="move",goal="D3",immediate=True),
                             work=dict(self.scope,on_order="cancel"))
            return reply
    class Transfer(TwoLeg):
        interrupt=partial
    source=history if history is not None else dict(HISTORY,adjacent_surveys=[])
    with patch.object(control,"RowRobot",tightened()):
        result=trial(source,(True,)*5,missed=("D5",) if missing else (),method=method,delay=.065,
                     flight_type=Transfer,actor_type=Override,**opt)
    questions=result["questions"]
    j=questions.index(["D5"])
    return dict(partial=partial,missing=missing,method=method,questions=questions,
                obeyed=questions[j+1]==["D3"],complete=result["complete"],order=result["order"],
                advances=result["advances"],dispatches=result["dispatches"])


def rapid(opt,*,method="prefetch",history=None):
    class Fast(Recheck):
        def request(self,prompt,data,images):
            here=data["geometry"]["station"]
            first=here=="D5" and "D5" not in self.tried
            pending=self.delay
            if first:
                self.delay=0.
            reply=super().request(prompt,data,images)
            self.delay=pending
            if first:
                reply.update(action=dict(type="move",goal="D4"))
            return reply
    source=history if history is not None else dict(HISTORY,adjacent_surveys=[])
    with patch.object(control,"RowRobot",tightened()):
        r=trial(source,(True,)*5,missed=("D5",),method=method,delay=.065,
                flight_type=TwoLeg,actor_type=Fast,**opt)
    q=r["questions"]
    return dict(method=method,questions=q,at_origin=q[q.index(["D5"])+1]==["D5"],
                route=r["order"],complete=r["complete"],advances=r["advances"],later=r["later"])


def contrast(root,manifest,history):
    """Strictly hold the initial permission and every non-clock prompt fixed."""
    from scripts.flexed_v8_mobile_analysis import audit,clock_data
    from scripts.flexed_v8_prefix_choices import first
    from scripts.flexed_v8_loop_contrast import replay
    original=manifest["config"]
    cfg=dict(original,policy=dict(original["policy"],recover_while_reading=True))
    frozen=Path(original["history"])
    if (digest(frozen)!=manifest["files"][str(frozen)] or
            any(v["group"]>=root.name for v in history["ordered_fronts"])):
        raise ValueError("A later history cannot price an earlier task")
    starts={}
    for who in ("early-group","flexed","without-history"):
        if who in original["order"] and (root/who/"digests.json").exists():
            starts[who]=[first(root/who,manifest,history,recover=on) for on in (False,True)]
    if len({t[0].get("system") for t in starts.values() if t[0]["supported"]})>1:
        raise ValueError("Different instructions")
    result=dict(permissions=starts,supported=False)
    folder=root/"flexed"
    if not audit(folder,original)["passed"]:
        return dict(result,why="initial-task-failed")
    pairs={m:[replay(folder,variant,history,m) for variant in (original,cfg)]
           for m in ("flexed","prefetch")}
    result.update(replay=pairs)
    if not all(v["supported"] for pair in pairs.values() for v in pair):
        return dict(result,why="unmatched-controller")
    old,new=pairs["flexed"]
    common=("calls","heard","fields","path","postponed")
    if cfg["policy"].get("adjust_live_services") and cfg["policy"].get("dispatch_clock"):
        common+=("feedback_calls",)
    if any(v[k]!=old[k] for rows in pairs.values() for v in rows for k in common):
        return dict(result,why="changed-work")
    if any(q["slack_s"]<=0 or q["available_sends"]<0 or q["available_motion"]<=0
           for pair in pairs.values() for v in pair for q in v["balances"]):
        return dict(result,why="insufficient-reserve")
    log=lines(folder/"private/robot/scheduler.jsonl")
    jobs,body,unfinished=clock_data(folder)
    tape=lines(folder/"private/robot/model_calls.jsonl")
    if (unfinished or old["advances"]!=[(e["step"],e["site"]) for e in log if e["event"]=="advance"]
            or any(v["advances"]!=w["advances"] for v,w in zip(pairs["prefetch"],pairs["flexed"]))):
        return dict(result,why="different-advances")
    if old["advances"]==new["advances"]:
        return dict(result,supported=True,upper_s=0.,why="unchanged")
    added=[e for e in new["advances"] if e not in old["advances"]]
    if len(added)!=1 or new["advances"]!=added+old["advances"]:
        return dict(result,why="multiple-changes")
    i,site=added[0]
    action=tape[i-1]["output"].get("action",{})
    if (i!=2 or site not in starts["flexed"][0]["order"] or action.get("type")!="move"
            or action.get("goal")!=site or action.get("immediate")):
        return dict(result,why="not-confirmed")
    start,end,_,_=jobs[i-1]
    acts=[q for q in body if start<q[0]<jobs[i][0]]
    if ([(q[2],q[3]) for q in acts]!=[("move",site),("photo",site)]
            or acts[0][0]<end or acts[1][1]>=jobs[i][0]):
        return dict(result,why="unmatched-action")
    # Move only the fully measured segment. There is no independent
    # observation of a new clock, a different motion or a new response.
    duration=acts[1][1]-acts[0][0]
    if duration+cfg["policy"]["compute_ms"]/1000.>=end-start:
        return dict(result,why="response-may-cross-shutter")
    actual=read(folder/"grade.json")["elapsed_s"]
    return dict(result,supported=True,why="one-earlier-move",actual_s=actual,
                upper_s=duration,conditional_s=actual-duration,question=i,service_s=end-start)


def run(group=None,*,budget_only=False):
    from scripts.flexed_v8_mobile_analysis import BASE
    manifest=read(BASE/group/"registration.json") if group else None
    cfg=manifest["config"] if group else read(CONFIG)
    # Pressure cases always use the five-front contract with an extra
    # terminal instruction. An older signed dialogue retains its own
    # configuration, including any missing prerequisites for the change.
    opt=dict(read(CONFIG)["policy"],recover_while_reading=True)
    paths=[CONFIG,Path(__file__),Path("scripts/flexed_v8_prefix_choices.py"),
           Path("scripts/flexed_v8_loop_contrast.py"),Path("scripts/flexed_v8_sweep_lab.py"),
           *sorted(Path("research/flexed_v8").glob("*.py"))]
    seals={str(p):digest(p) for p in paths}
    out=dict(files=seals,control_config=str(CONFIG),
             scope="Offline, static row. One missing ordinary answer and one instruction. "
             "Success in the controlled loop and fixed-dialogue sensitivity are not new live successes.",
             enumeration=enumerate_costs(opt))
    history=read(cfg["history"]) if group else None
    if group:
        out.update(group=group,sealed=contrast(BASE/group,manifest,history))
    if not budget_only:
        out["control"]=[pressure(opt,e,k,enabled=on,history=history)
                        for k in ("flexed","prefetch") for e,on in
                        (("observe",False),("observe",True),("record",True),("partial",True),("cancel",True))]
        out["immediate_loss"]=[rapid(opt,method=k,history=history) for k in ("prefetch","flexed")]
        out["redirects"]=[redirect(opt,half,missing,method=k,history=history)
                          for k in ("prefetch","flexed") for half,missing in product((True,False),repeat=2)]
        out["front_losses"]=[front_loss(opt,site,action,method=k,history=history)
                             for k in ("prefetch","flexed") for site in ("S1","S2","S3","S4","S5")
                             for action in ("observe","record","follow")]
    out.update(changed=[k for k,v in seals.items() if digest(Path(k))!=v])
    return out


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--sealed",choices=("row-dev22","row-dev23"))
    parser.add_argument("--budget-only",action="store_true")
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    result=run(args.sealed,budget_only=args.budget_only)
    write(args.out,result)
    checks=result["enumeration"]
    print("Covers",checks["covered"],checks["count"],checks["maxima"])
    if args.sealed:
        print("Fixed dialogue",result["sealed"]["why"],result["sealed"].get("upper_s"))
    if "control" in result:
        print("Controlled completed",sum(v["complete"] for v in result["control"]),"/",len(result["control"]))
        print("Immediate front retries",sum(v["complete"] for v in result["front_losses"]),
              "/",len(result["front_losses"]))
    if (not checks["covered"] or result["changed"]
            or any(not r["complete"] or not r.get("obeyed",True) or not r.get("at_origin",True)
                   for k in ("control","front_losses","redirects","immediate_loss") for r in result.get(k,[]))):
        raise SystemExit("Failed coverage or changed source")
