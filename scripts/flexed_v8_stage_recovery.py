"""Challenge admission, incomplete observations and the ordinary control boundary.

All faults are applied in the simulator *after* physical movement. An ordinary
controller call without a sealed model answer is detected, not fabricated.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from research.flexed_v8.attachments import shown_ids
from scripts.flexed_v8_stage_missions import install,SixCamera,execute,proposal,referee
from scripts.flexed_v8_stage_recourse import approve,save

FAULTS=("omit","omit-unresolved","duplicate","wrong-id","revoked","empty","tight-sends","tight-travel")


class OrdinaryNeeded(Exception):
    pass


def challenge(fault,packet=2,scene="equipment",collective=False):
    if (fault not in FAULTS+("ties",) or packet not in (2,3) or
            collective!=(fault=="ties") or collective and scene!="warehouse"):
        raise ValueError("Unsupported injection")
    cfg,settings,offer=proposal(scene,not collective,collective,4,4,"experience",mix=True)
    settings["staged"]=approve(settings["staged"],"continuation")
    state={}
    events=[]
    ordinary=[]
    missing=[]
    if fault=="tight-travel":
        settings["motion_budget"]=24.

    class Probe(SixCamera):
        def request(self,prompt,data,images):
            if not self.calls:
                return super().request(prompt,data,images)
            q=data.get("question_photos")
            if not self.dispatch_signal:
                if not q:
                    ordinary.append(data)
                    raise OrdinaryNeeded
                if (self.calls!=packet or fault not in ("omit","omit-unresolved","empty","duplicate","wrong-id")
                        or [r["view"] for r in q]!=[r["object_id"] for r in missing]
                        or shown_ids(data)!=[r["evidence_image_id"] for r in missing]
                        or len(images)!=len(q)):
                    raise ValueError("Clarification changed the outstanding request")
                k=tuple(r["view"] for r in q)
                self.calls+=1
                request=self.services.readable(k)
                t=self.starts[self.calls]=self.env.now
                self.submissions[self.calls]=request.write
                self.ends[self.calls]=self.env.now=t+request.seconds
                self.env.spans.append((t,self.env.now,"model",self.calls))
                self.wall_seconds+=request.seconds
                self.tape.append(k)
                if fault!="omit-unresolved":
                    self.receipts.update({v:self.env.now for v in k})
                return dict(records=[] if fault=="omit-unresolved" else deepcopy(missing))
            result=super().request(prompt,data,images)
            if self.calls==packet:
                rows=result["records"]
                if fault in ("omit","omit-unresolved","empty"):
                    missing.extend(rows[:] if fault=="empty" else rows[-1:])
                    del rows[-len(missing):]
                    for x in missing:
                        del self.receipts[x["object_id"]]
                elif fault=="duplicate":
                    missing.append(deepcopy(rows[0]))
                    del self.receipts[rows[0]["object_id"]]
                    rows.append(deepcopy(rows[0]))
                elif fault=="wrong-id":
                    missing.extend(deepcopy([rows[0],rows[-1]]))
                    for x in missing:
                        del self.receipts[x["object_id"]]
                    rows[-1]["evidence_image_id"]=rows[0]["evidence_image_id"]
                elif fault=="revoked":
                    state["stop"]=len(self.env.spans)
                    state["robot"].timing_scope=None
            return result

    def start(body):
        install(body,scene,"ordinary")
        bits=(True,)*6 if collective else (False,True,False,False,False,True)
        cam=Probe(body,scene,settings["inspection"],bits,"ordinary",offer)
        if fault=="tight-sends":
            cam.request_budget.limit=3
        state.update(body=body,cam=cam)
        return cam

    def setup(stack,r):
        state["robot"]=r
        before=r.log
        def watch(kind,**kwargs):
            events.append((kind,kwargs))
            before(kind,**kwargs)
        r.log=watch
    reason=""
    complete=False
    def assess(body,cam,answer,events):
        state["outcome"]=answer.get("outcome")
        if state["outcome"]=="incomplete":
            return {}
        return referee(body,cam,answer,events)
    try:
        outcome=execute(cfg,settings,dict(legs=[],photos=[]),start,assess,configure=setup)
        complete=outcome["complete"]
    except OrdinaryNeeded:
        reason="unavailable-ordinary-reply"
    except (AssertionError,RuntimeError,KeyError,ValueError,TimeoutError,TypeError) as ex:
        reason=type(ex).__name__+" "+str(ex)[:90]
    b,c,r=map(state.get,("body","cam","robot"))
    accepted=tuple(sorted(r.ledger.rows))
    halted=sum(k=="authority-ended" for k,q in events)
    if halted and state.get("outcome")=="incomplete":
        reason="authority-ended"
    stale=sum(item[2] in ("move","photo","model") for item in b.spans[state.get("stop",len(b.spans)):])
    return dict(scene=scene,fault=fault,packet=packet,complete=complete,reason=reason,
        halted=halted,stale=stale,
        calls=c.calls,physical=b.motion,elapsed=b.now-b.start,capped=b.now-b.start if complete else 720.,
        clarification=sum(k=="clarify-existing" for k,q in events),
        handback=sum(k=="pair-handback" for k,q in events),ordinary=len(ordinary),at=b.active,
        resolved=" ".join(accepted),unresolved=len(r.ledger.outstanding),withdrawn=sum(
            k=="withdrawn-camera-receipt" for k,q in events),
        served=" / ".join(" ".join(q) for q in c.tape),conflict=bool(r.ledger.conflict),
        violations=bool(r.ledger.violations),shots=len(b.frames))


def matrix(recheck=False,stop=False):
    for scene in ("equipment","campus","warehouse"):
        for f in FAULTS:
            if stop and f!="revoked":
                continue
            if recheck and f not in ("revoked","duplicate","wrong-id"):
                continue
            for packet in ((2,) if f.startswith("tight") else (2,3)):
                yield challenge(f,packet,scene)
    if not recheck and not stop:
        yield challenge("ties",scene="warehouse",collective=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--recheck",action="store_true")
    parser.add_argument("--stop",action="store_true")
    args=parser.parse_args()
    rows=list(matrix(args.recheck,args.stop))
    save(args.path,"INJECTIONS",rows)
    for q in rows:
        print(q["scene"],q["fault"],q["packet"],q["calls"],q["complete"],q["ordinary"],
              q["handback"],q["reason"],q["resolved"])
