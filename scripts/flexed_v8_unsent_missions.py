"""One fixed, exogenous clock for all clients; no model or simulator network."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
from time import process_time
import json
from research.flexed_v8.field_changes import LostTask
from research.flexed_v8.baselines import SkillError
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_revisit_missions import grade,engine,save,write_json
from scripts.flexed_v8_revisit_loop import TASKS,template,Body,Sensor,operate,prior,digest
from scripts.flexed_v8_unsent_bound import EVENTS,locked

LOCK="ba888efd682f839dd3ac4ea9d514d83590a912dbc4c9ed5fc310746c4e611de4"
METHODS=("response","common","srdrone","typefly","eager","always-join","experience")
FAULTS=(("unchanged",None),("side",9),("side",14),("side",19))
COLUMNS=("block","form","event","at","method","prior","pair_time","slots","omission")


class Server(Sensor):
    """Server latency is a property of the actual submitted job only."""
    group=1

    def slot(self):
        if self.calls>self.request_budget.limit:
            self.calls-=1
            raise LostTask("Exhausted camera service slots")
        t=self.env.now
        duration=self.pair if self.group==2 else 6.
        self.sets[self.calls]=(t,t+duration)
        self.writes.append(t+self.write_elapsed())
        self.wall_seconds+=duration
        self.env.spans.append((t,t+duration,"model",self.calls))
        return t+duration

    def request(self,prompt,data,images):
        size=max(1,len(data.get("question_photos",[])))
        if self.dispatch_signal is None:
            self.group=size
        elif self.group!=size:
            raise ValueError("Incorrect in-flight workload")
        reply=super().request(prompt,data,images)
        self.checked[-1].update(queries=data.get("question_photos",[]),arity=size)
        return reply


def profile(known):
    h=prior()
    if known=="archive":
        return h
    if known not in (6,12):
        raise ValueError("Unregistered prior")
    singles=[dict(key="s-%d-%d"%(j,n),n=n,phase="continuation",duration=6.,
                  block="controlled-%d"%j,ok=True,status="complete")
             for j in range(3) for n in range(2,5)]
    groups=[dict(n=n,views=["左侧","右侧"],seconds=float(known),complete=True,
                 block="controlled-%d"%j) for j in range(3) for n in (3,4)]
    return dict(h,medium=singles,joint_history=groups)


def scheduled():
    for known,actual in (("archive",6),(6,6),(12,12),(6,12),(12,6)):
        for n,name in TASKS:
            for event,at in EVENTS:
                for method in METHODS if known in ("archive",actual) else ("experience",):
                    yield n,name,event,at,method,known,actual,6,"none"
    for slots,omit in ((4,"none"),(6,"first"),(6,"last")):
        for n,name in TASKS:
            for event,at in FAULTS:
                for method in METHODS:
                    yield n,name,event,at,method,6,6,slots,omit


def trial(root,key,machine):
    i,name,event,at,arm,historical,seconds,slots,omit=key
    cfg,case,b=template(i,name)
    folder=root/"private/robot"
    folder.mkdir(parents=True,exist_ok=False)
    env=Body(b,event,None)
    env.continuous_camera=True
    if at is not None:
        env.cut=env.start+at
    camera=Server(b,folder,env,arm,"steady")
    camera.request_budget.limit=slots
    camera.pair=seconds
    if omit!="none":
        camera.omit_once=b.names[b.views[int(omit=="last")]]
    mode={"eager":"eager","always-join":"always-join","experience":"adaptive"}.get(arm)
    options=dict(cfg["policy"],unsent_mode=mode)
    hist=profile(historical)
    started=process_time()
    error=""
    try:
        report=operate(env,camera,b.task,folder,arm,options,hist,machine,b.lead)
    except (LostTask,SkillError) as ex:
        error=str(ex)
        report=dict(outcome="incomplete",records=[],summary=error)
    cpu=(process_time()-started)*1000.
    env.now=max([env.now]+[t for s,t in camera.sets.values()])
    env.pulse()
    write_json(folder/"delivered.json",report)
    write_json(folder/"clock.json",dict(spans=env.spans,notice=env.cut,observed=env.revision_observed,
            until=env.now,updates=env.valid_from,events=camera.checked,writes=camera.writes,omissions=camera.removed))
    row=grade(root,env,camera,report,case)
    trace=lines(folder/"flex.jsonl")
    decisions=[r for r in trace if r["event"]=="unsent-price"]
    questions=[q for q in camera.checked if q["arity"]==2]
    citations=[r for r in report.get("records",[]) if any(r in q["read"] for q in questions)]
    if (row["stale"] or camera.calls>slots or row["calls"]!=camera.calls or
            len(camera.checked)!=len(camera.sets) or row["strict"] and row["errors"]):
        raise ValueError("Clock, source or resource invariant")
    row.update(dict(zip(COLUMNS,key)),cpu_ms=cpu,house=case["house"],stop=error,actual_requests=0,
          missed=len(camera.removed),path=" ".join(env.views),paired=len(questions),cited=len(citations),
          decision=" ".join(r["selected"] for r in decisions),
          authority=" ".join(str(r.get("supported_pair","-")) for r in decisions),
          shutter_age=env.revision_observed-env.cut if env.revision_observed is not None else None,
          advanced=sum(x["event"]=="during-service" for x in trace),
          postponed=sum(x["event"]=="defer-unsent" for x in trace),
          first_price=decisions[0]["selected"] if decisions else "none")
    write_json(root/"grade.json",row)
    return row


def group(row):
    if row["slots"]!=6:
        return "limited"
    if row["omission"]!="none":
        return "omit-"+row["omission"]
    return str(row["prior"])+"-on-"+str(row["pair_time"])


def report(rows):
    data=defaultdict(list)
    for v in rows:
        data[group(v),v["method"]].append(v)
    for (tier,arm),vs in data.items():
        good=[r for r in vs if r["strict"]]
        yield dict(tier=tier,method=arm,total=len(vs),success=len(good),
                   changed=sum(v["observed_change"] for v in vs),
                   complete=sum(v["engine_accept"] for v in vs),
                   advanced=sum(v["advanced"] for v in vs),joined=sum(v["paired"] for v in vs),
                   adopted=sum(v["cited"] for v in vs),strict_adopted=sum(v["cited"] for v in good),
                   elapsed_success=mean(v["elapsed"] for v in good) if good else None,
                   **{k:mean(v[k] for v in vs) for k in
                      ("capped","wait_s","physical_s","calls","pictures","decision_ms","cpu_ms")})


def launch(path,resume):
    locked()
    if digest(Path("docs/FLEXED_V8_UNSENT_MATRIX.md"))!=LOCK:
        raise ValueError("Changed comparison")
    path.mkdir(parents=True,exist_ok=resume)
    log=path/"results.jsonl"
    order=list(scheduled())
    if len(order)!=1348 or len(set(order))!=len(order):
        raise ValueError("Unexpected size")
    prior_rows=lines(log) if resume else []
    def job(r):
        return tuple(r[k] for k in COLUMNS)
    if [job(r) for r in prior_rows]!=order[:len(prior_rows)]:
        raise ValueError("Different experiment")
    if len(prior_rows)<len(order):
        machine=engine()
        try:
            with log.open("a" if resume else "x") as f:
                for j,key in enumerate(order[len(prior_rows):],len(prior_rows)):
                    p=path/("%04d"%j)
                    if (p/"grade.json").is_file():
                        r=read(p/"grade.json")
                    elif p.exists():
                        # The first interpreter interrupted after an unresolved
                        # result. Retain its entire prefix. Only reconstruct a
                        # failure if the same prefix and stop are witnessed.
                        interrupted=p/"private/robot"
                        if not (interrupted/"baseline.jsonl").is_file():
                            raise ValueError("Retain and inspect partial position")
                        repeat=p/"reconstructed-stop"
                        r=trial(repeat,key,machine)
                        if r["strict"] or r["engine_accept"] or not r["stop"]:
                            raise ValueError("Cannot replace an interrupted failure")
                        for source in (interrupted/"baseline.jsonl",*interrupted.glob("*.jpg"),
                                       *interrupted.glob("*.json")):
                            if digest(source)!=digest(repeat/"private/robot"/source.name):
                                raise ValueError("Stopped result did not replay exactly")
                        write_json(p/"grade.json",r)
                    else:
                        r=trial(p,key,machine)
                    if job(r)!=key:
                        raise ValueError("Stale checkpoint")
                    print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=f,flush=True)
        finally:
            machine.close()
    rows=lines(log)
    summary=list(report(rows))
    save(path/"study","SUMMARY",summary)
    print(len(rows),digest(log))
    for g in summary:
        if g["method"]=="experience" or g["tier"]=="6-on-6":
            print(g["tier"],g["method"],g["success"],g["complete"],g["advanced"],
                  g["joined"],g["strict_adopted"],round(g["capped"],3))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("path",type=Path)
    ap.add_argument("--resume",action="store_true")
    opt=ap.parse_args()
    launch(opt.path,opt.resume)
