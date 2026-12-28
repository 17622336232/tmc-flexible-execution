"""Controlled suffix engine. Feedback crosses the boundary only after receipt."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from research.flexed_v8 import mixed_work
from scripts import flexed_v8_receipt_compression as policy
from scripts import flexed_v8_slot_series as series
from scripts.flexed_v8_slot_series import probe,digest
from scripts.flexed_v8_clock_probe import sim,chrono

LOCK="cf8ca957f06ca565e84472cc9fe4778cb22ecb1edeef97c61704af630c484eaf"
MODES=("responsive","frozen","always")


@lru_cache(None)
def support():
    histories=[v[1]["flexed"].history["first_streams"]["series"] for v in sim.parameters(80).values()]
    if len(histories)!=7 or any(h!=histories[0] for h in histories):
        raise ValueError("Inconsistent history before the first evaluation")
    chrono.before(80,histories[0])
    return policy.calibration(histories[0])


def signature():
    if digest(Path("docs/FLEXED_V8_RECEIPT_COMPRESSION.md"))!=LOCK:
        raise ValueError("Changed protocol")
    return sha256((LOCK+series.signature()+digest(Path(policy.__file__))+digest(Path(__file__))).encode()).hexdigest()


def charge(task,name,group,prior):
    width=len(group)
    primary=all(k.startswith("S") for k in group)
    if width in (2,3) and primary:
        if name in sim.PHASES:
            return (*sim.PHASES[name][2:],0)
        if name in probe.CONDITIONS:
            base=sim.PHASES["ordinary"][2:]
            unpaid=sum(k[0]=="S" for past in prior for k in past)
            trigger=(name=="repeated" or name=="first" and not unpaid or
                     name=="fourth" and width+unpaid==4)
            return base[0]+probe.EXTRA*trigger,base[1],int(trigger)
        role,times,merged=probe.timings()[name]
        if role!=task:
            raise ValueError("Wrong empirical clock")
        return (*merged,0)
    if name in sim.PHASES:
        from scripts.flexed_v8_scalar_control import DUOS
        bounds=sim.PHASES[name]
        t,u=DUOS[name] if width==2 else bounds[:2] if width==1 else bounds[2:]
        return t,u,0
    return probe.clock(name,task,group,prior)


def sensor(parent,n,phase,ticks,history):
    class Local(parent):
        def request(self,prompt,data,images):
            questions=data.get("question_photos",())
            self.input_sites=tuple(p["view"] for p in questions)
            try:
                v=super().request(prompt,data,images)
                step=self.calls
                if (len(questions)==1 and questions[0]["view"].startswith("S")
                    and questions[0]["image_id"]==data.get("current_image_id")
                    and step in self.ends and self.env.now>=self.ends[step]):
                    q=questions[0]
                    begin=self.starts[step]
                    history.append(policy.Receipt(q["view"],q["image_id"],begin,
                                      begin+self.submissions[step],self.ends[step]))
                return v
            finally:
                self.input_sites=()
        def slot(self):
            if self.calls==1:
                return super().slot()
            group=tuple(getattr(self.dispatch_signal,"sites",())) or getattr(self,"input_sites",())
            if not group or len(group)!=getattr(self.dispatch_signal,"width",1) or self.calls!=len(ticks)+2:
                raise ValueError("Unbound exposure")
            d,u,h=charge(n,phase,group,[x[0] for x in ticks])
            self.periods=(d,u,d,u)
            self.duo=(d,u)
            start=self.env.now
            end=super().slot()
            if abs(end-start-d)>1.e-6 or self.submissions[self.calls]!=u:
                raise ValueError("Inconsistent time")
            ticks.append((group,d,u,h))
            return end
    return Local


def attach(old,visible,actions,mode,bank):
    def offer(work):
        old(work)
        # Only completed timestamps. No pending-service state, evaluation
        # world, timed profile or simulated price is supplied to the choice.
        start=perf_counter()
        if not visible:
            return
        from research.flexed_v8.material_execution import monotonic
        frozen=tuple(visible)
        rec=policy.consider(work,frozen,bank,mode,policy.SIM_CERT,monotonic())
        elapsed=perf_counter()-start
        if rec:
            rec.update(step=work.loop.step+1,algorithm_ms=elapsed*1000,
                       known_times=[(v.written-v.start,v.answered-v.written) for v in frozen])
            actions.append(rec)
        work.robot.log("selection",stage="observed-service",step=work.loop.step+1,
                       selected=(rec or {}).get("selected","keep"),compute_s=elapsed,
                       why=(rec or {}).get("why","no-change"))
    return offer


def evaluate(job):
    task,mask,fixture,name,mode=job
    raw=job[:3]+(name if name in sim.PHASES else "ordinary","flexed")
    if mode not in MODES:
        raise ValueError("Unregistered policy")
    ticks,history,decisions=[],[],[]
    observer=attach(mixed_work.at_receipt,history,decisions,mode,support())
    with patch.object(sim,"Camera",sensor(sim.Camera,task,name,ticks,history)), \
         patch.object(mixed_work,"at_receipt",observer):
        r=chrono.evaluate((80,"independent",raw))
    if sim.identity(r)!=raw or r["actual_requests"]:
        raise ValueError("Wrong case or external request")
    if r["complete"]:
        if (r["observed"]!=[list(q) for q,d,u,h in ticks] or len(ticks)+1!=r["calls"]
            or abs(6+sum(v[1] for v in ticks)-r["overlap"]-r["wait"]-r["cpu_hidden_ms"]/1000)>2e-5):
            raise ValueError("Service mismatch")
        for v in decisions:
            if v["selected"]=="join" and (not v["reference"]["ok"] or not v["proof"]["ok"]
                or r["observed"][v["step"]-2]!=list(v["issued"]) or v["algorithm_ms"]>40):
                raise ValueError("Invalid joint action")
    return dict(r,arm=mode,phase=name,clock_receipts=ticks,compression=decisions,
                triggers=sum(v[-1]for v in ticks))


def tasks():
    support()
    for i,base in enumerate(probe.positions()):
        phases=tuple(sim.PHASES)+probe.CONDITIONS+tuple(k for k,v in probe.timings().items() if v[0]==base[0])
        for j,name in enumerate(phases):
            for m in range(len(MODES)):
                yield base+(name,MODES[(i+j+m)%len(MODES)])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--stop-after",type=int)
    opt=p.parse_args()
    series.run(opt.path,tasks,evaluate,signature,opt.workers,opt.stop_after)
