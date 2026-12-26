"""Reveal one existing movement boundary on an already obligatory route.

No real calls. Both bodies traverse the identical measured route and pay
for the whole trip. Only the time of issuing the first leg can change.
The simulated map implements first_observed() by its usual public query.
"""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from itertools import product
import json
from pathlib import Path
from statistics import median,mean

from research.flexed_v8.mobile import distance
from scripts.flexed_v8_component_clocks import ROOT,lines
from scripts.flexed_v8_calibrated_follow import verified,key,save_table
from scripts.flexed_v8_window_clocks import platform
from scripts.flexed_v8_width_control import (Calendar,replay,entry,study,prior,read,BANK,PHASES,
                                                  GROUPS,SOURCES,masks)
from scripts.flexed_v8_preference_control import observed

ENABLE=dict(required_transit=True,stall_reserve_s=121.)


def shares(records):
    """All four original independent worlds must agree on the transit point."""
    buckets=defaultdict(dict)
    for name,r in records.items():
        start="H"
        previous=None
        for e in lines(ROOT/name/"private/robot/flight.jsonl"):
            if e["event"]=="move_start":
                before=e["t"]
            if e["event"]!="move_end":
                continue
            k=e["key"]
            flight=e["t"]-before
            if k.startswith("via-"):
                if previous:
                    raise ValueError("Only one recorded intermediate waypoint is supported")
                previous=(k[4:],flight)
            elif not k.startswith("home-leg-"):
                if previous and start.startswith("D") and k.startswith("D"):
                    bucket=buckets[r["scene"],start,k]
                    if name in bucket:
                        raise ValueError("Only one joint clock per layout")
                    via,part=previous
                    bucket[name]=(via,part,flight)
                start=k
                previous=None
    for (scene,a,b),rows in sorted(buckets.items()):
        labels={k for k,_,_ in rows.values()}
        if (len(rows)!=4 or len(labels)!=1 or
                any(min(u,v)<=0 for k,u,v in rows.values())):
            raise ValueError("No common path")
        fractions=[u/(u+v) for k,u,v in rows.values()]
        yield dict(scene=scene,source=a,target=b,via=next(iter(labels)),layouts=len(rows),
                first_s=median(u for _,u,v in rows.values()),rest_s=median(v for _,u,v in rows.values()),
                low=min(fractions),center=median(fractions),high=max(fractions))


class Unobserved(ValueError):
    code="goal_unobserved"
    evidence={"map_query_reason":"not_known_free"}


class Routes(Calendar):
    def __init__(self,clocks,scene,boundaries,stat="center"):
        super().__init__(clocks,scene)
        self.open=None
        self.completed=[]
        self.admission={}
        self.stat=stat
        for r in boundaries:
            if r["scene"]!=scene:
                continue
            old=self.index["move",r["source"],r["target"]]
            if old["layouts"]<4 or not old["indirect"] or not 0.<r[stat]<1.:
                raise ValueError("Changing a direct trip or using a foreign time")
            self.admission[r["source"],r["target"]]=r
        if not self.admission:
            raise ValueError("No measured stopping point")

    def install(self,env):
        super().install(env)
        direct,normal=env.platform.check_goal,env.move
        env.visited={}
        def query(point):
            site,=[k for k,v in env.goals.items() if point==v]
            if (env.active,site) in self.admission:
                raise Unobserved("Underlying route needs one observed stop")
            # Only at a D origin with the whole survey actually visited.
            # A nearer S would precede the measured first_observed choice.
            if site in env.visited and len(env.visited)==4:
                for (a,b),path in self.admission.items():
                    if a==env.active and distance(point,env.goals[b])<distance(env.goals[path["via"]],env.goals[b]):
                        raise Unobserved("No recorded direct admission")
            return direct(point)
        def move(k,*,single=False,waypoint=None):
            if waypoint is not None:
                if not single or env.visited.get(k)!=waypoint or self.open:
                    raise ValueError("Unverified intermediate movement")
                query(waypoint)
                a=env.active
                path,=[v for (src,_),v in self.admission.items() if src==a and v["via"]==k]
                b=path["target"]
                total=env.action_clock("move",a,b)
                part=total*path[self.stat]
                self.open=(a,b,k,total,part,env.now)
                duration=part
            elif self.open:
                a,b,via,total,part,start=self.open
                if single or k!=b or env.active!=via:
                    raise ValueError("The confirmed destination or next action changed")
                duration=total-part
                self.completed.append((a,via,b,part,duration,start,env.now))
                self.open=None
            else:
                normal(k,single=single)
                if k.startswith("S"):
                    env.visited[k]=env.goals[k]
                return
            start=env.now
            env.active=k
            env.motion+=duration
            env.now+=duration
            env.spans.append((start,env.now,"move",k))
        env.move=move
        env.platform.check_goal=query


def trial(n,bits,p,program,h,physical,stops,method,stat="center",*,extra=None):
    body=Routes(physical,study(n)["transfer"]["scene"],stops,stat)
    events={}
    def verify(log,cam):
        obs=observed(log,cam)
        route=[e for e in log if e.get("intermediate_for") and e["event"]=="advance"]
        choices=[e for e in log if e.get("via_target") and e["event"]=="selection"]
        if body.open or len(route)!=len(body.completed):
            raise ValueError("Unfinished prefix")
        for r,(a,k,b,first,rest,start,next_time) in zip(route,body.completed):
            step=r["step"]
            named=lambda e:e["event"]=="advance-photo" and e["step"]==step
            if (not r["origin"]==a or not r["site"]==k or b!=r["intermediate_for"]
                    or not r["local_write"]<=start==r["t"]<cam.ends[step]<=next_time
                    or any(named(e) for e in log) or b not in cam.final_exposures
                    or cam.env.frames[cam.final_exposures[b]]["camera_begin"]<next_time+rest-.000001):
                raise ValueError("Invalid route, late dispatch, early shutter or unsourced report")
        events.update(route=body.legs,walks=len(route),checks=len(choices),reasons=[v["why"] for v in choices],
                   questions=obs["ordered_questions"],adopted=obs["adopted"],images=sorted(cam.final_exposures),
                   covered=sum(min(r[3],cam.ends[e["step"]]-r[-2]) for r,e in zip(body.completed,route)),
                   protected=[v.get("via_score",{}) for v in choices],
                   withheld=sum(v.get("why")=="changed-or-unavailable" for v in log))
    options=dict(extra or {})
    if method=="prefix":
        options.update(ENABLE)
    result=replay(n,bits,p,"frozen-flexed",program,h,body,watch=verify,experiment=options)
    return dict(group=n,mask="".join(str(int(b)) for b in bits),phase=p,stat=stat,method=method,
                **events,sparse=body.stats["sparse"],missing=body.stats["fallbacks"],**result)


def pairs(tasks=GROUPS):
    full=platform()
    stops=list(shares(verified()))
    previous=read(BANK)
    for n in tasks:
        offer=entry(n,"flexed",protocol=study)
        old=SOURCES[GROUPS.index(n)]
        h=prior(old,previous)
        for mask,p in product(masks(old),PHASES):
            for method in ("current","prefix"):
                yield trial(n,mask,p,offer,h,full,stops,method)
        print("verified",n,flush=True)


def compare(rows):
    book={(r["group"],r["mask"],r["phase"],r["method"]):r for r in rows}
    want={(n,"".join(str(int(v)) for v in bits),phase,name)
          for n,s in zip(GROUPS,SOURCES) for bits,phase,name in product(masks(s),PHASES,("current","prefix"))}
    if len(book)!=len(rows) or set(book)!=want:
        raise ValueError("Missing or duplicate experimental position")
    for (n,m,p,a),x in book.items():
        if a!="current":
            continue
        y=book[n,m,p,"prefix"]
        unchanged=all(x[k]==y[k] for k in ("route","questions","adopted","images","calls","shots"))
        if (x["walks"] or any(not v["complete"] or not v["calls"]<=14 or v["travel"]>240.
                    or v["elapsed"]>720. or v["sparse"] or v["missing"] for v in (x,y))):
            raise ValueError("Scope or timing support changed")
        saved=x["elapsed"]-y["elapsed"]
        explained=(unchanged and abs(x["travel"]-y["travel"])<.00001 and
                   abs(saved-y["covered"])<.00001 and abs(x["wait"]-y["wait"]-saved)<.00001)
        if p=="no-window" and y["walks"]:
            raise ValueError("No usable post-write interval")
        yield dict(n=n,m=m,p=p,base=x["elapsed"],active=y["elapsed"],checks=y["checks"],
                moves=y["walks"],gain=saved,overlap=y["covered"],old_cpu=x["cpu_ms"],new_cpu=y["cpu_ms"],
                equal=int(unchanged),explained=int(explained),old_over=x["expired"],new_over=y["expired"])


def table(pairs,history):
    from scripts.flexed_v8_width_distribution import weight,PREVIOUS
    prior={k:weight(history,seq) for k,seq in (("prior",PREVIOUS),("first",SOURCES),("second",GROUPS))}
    for tag in ("balanced",*prior):
        for n in (*GROUPS,"all"):
            data=[r for r in pairs if n=="all" or n==r["n"]]
            counts=Counter(r["n"] for r in data)
            def mass(r):
                task=r["n"]
                if tag=="balanced":
                    return 1./counts[task]
                outcomes=prior[tag][task]
                return outcomes.count(r["m"])/(len(outcomes)*len(PHASES))
            if abs(sum(mass(r) for r in data)-len(counts))>.00001:
                raise ValueError("Missing weighted task")
            ok=[r for r in data if mass(r)>0.]
            mean_of=lambda k:round(sum(mass(r)*r[k] for r in ok)/len(counts),6)
            yield dict(distribution=tag,task=n,positions=len(ok),mean_s=mean_of("base"),
                 enabled_s=mean_of("active"),saved_s=mean_of("gain"),checks=mean_of("checks"),
                 advanced=mean_of("moves"),observed_overlap_s=mean_of("overlap"),
                 net_s=round(mean_of("gain")+.001*(mean_of("old_cpu")-mean_of("new_cpu")),6),
                 changed=sum(r["moves"] for r in ok),unequal=sum(1-r["equal"] for r in ok),
                 unexplained=sum(1-r["explained"] for r in ok),old_over=sum(r["old_over"] for r in ok),
                 new_over=sum(r["new_over"] for r in ok),loss_s=max(0.,round(max(-r["gain"] for r in ok),6)))


if __name__=="__main__":
    from scripts.flexed_v8_width_distribution import observations
    p=ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("table",type=Path)
    p.add_argument("--read",action="store_true")
    a=p.parse_args()
    if not a.read:
        with a.data.open("x",encoding="utf-8") as f:
            for r in pairs():
                print(json.dumps(r,allow_nan=False),file=f)
    rows=list(compare([json.loads(l) for l in a.data.read_text().splitlines()]))
    totals=list(table(rows,list(observations())))
    save_table(a.table,totals)
    print(len(rows),sum(v["moves"] for v in rows),sum(not v["explained"] for v in rows))
    for v in totals:
        if v["task"]=="all":
            print(v)
