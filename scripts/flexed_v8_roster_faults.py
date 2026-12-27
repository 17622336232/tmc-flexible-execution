"""The pending identity stays mandatory even when a label is predictable."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from scripts.flexed_v8_connected_flights import Camera,execute
from scripts.flexed_v8_first_goal import save
from scripts.flexed_v8_roster_trials import plans,simulation,host,version

FAULTS=("intact","unwritten","timeout","missing","reused-identity","wrong-picture",
        "inconsistent","earlier-reused","no-alternative-budget")


def experiment(n,fault,enabled=True):
    marks=[]
    issued=[]
    charge={}
    body=[]
    receipt=[]
    completed={}
    guarded=plans()[n]
    class Fault(Camera):
        def slot(self):
            queue=getattr(self.dispatch_signal,"sites",())
            if queue:
                issued.append(tuple(queue))
            if queue==("S4",):
                charge.update(now=self.env.now)
                if fault in ("unwritten","timeout"):
                    self.periods=(45.,1.)+self.periods[2:]
            return super().slot()

        def write_elapsed(self):
            if getattr(self.dispatch_signal,"sites",())==("S4",) and fault=="unwritten":
                return None
            return super().write_elapsed()

        def request(self,prompt,data,images):
            fields=data.get("question_photos",[])
            if not fields:
                raise RuntimeError("No archived response to a new replan")
            k=fields[0]["view"]
            if k in self.accepted:
                raise RuntimeError("No further reply for a fresh retake")
            if k=="S4" and fault=="timeout":
                raise TimeoutError("Controlled cutoff after submission")
            value=super().request(prompt,data,images)
            rec=value["records"][0]
            if k=="S4":
                if fault=="missing":
                    return dict(records=[])
                if fault=="wrong-picture":
                    rec["evidence_image_id"]=data["records"][0]["evidence_image_id"]
                if fault=="inconsistent":
                    rec["facts"]["reading"]["possible"]=False
            if ((k=="S4" and fault=="reused-identity") or
                    (k=="S3" and fault=="earlier-reused")):
                rec["facts"]=dict(reading=dict(data["records"][0]["facts"]["reading"]))
            return value

    gate={}
    def start(stack,robot):
        body.append(robot.flight)
        old=robot.log
        def log(kind,**kw):
            if fault.startswith("withdraw-") and kw.get("site")=="D4":
                if kind=="advance-intent":
                    if gate:
                        raise ValueError("Repeated withdrawal")
                    key="motion_limit" if fault=="withdraw-motion" else "_end"
                    gate.update(key=key,previous=getattr(robot,key))
                    origin=robot.flight.motion if key=="motion_limit" else robot.flight.now
                    setattr(robot,key,origin+.1)
                elif kind=="advance-withdrawn" and gate:
                    setattr(robot,gate["key"],gate["previous"])
                    gate["confirmed"]=True
            if kind=="advance":
                marks.append(kw["site"])
            if kind=="receipt":
                receipt.extend(kw["accepted"])
            if kind=="standing-finish":
                completed["yes"]=True
            return old(kind,**kw)
        stack.enter_context(patch.object(robot,"log",log))
        if fault=="no-alternative-budget":
            # No discretionary motion can be admitted with exhausted
            # movement headroom. Do not add credit by avoiding a flight.
            robot.motion_limit=0.
    result={}
    try:
        result=execute(guarded,"0001","long","automatic",camera=Fault,
                       install=start,extra=dict(initial_pair=True,roster_tail=enabled))
    except (TimeoutError,ValueError,AssertionError,RuntimeError,KeyError,IndexError) as exc:
        result=dict(complete=False,error=type(exc).__name__,detail=str(exc)[:130])
    execution,=body
    out=dict(task=n,arm="on" if enabled else "off",fault=fault,complete=result["complete"],
             active_s4="now" in charge,moved="D4" in marks,accepted="S4" in receipt,
             asked=any("D4" in v for v in issued),used=result.get("used",0),
             finished=bool(completed),error=result.get("error"),reason=result.get("detail"),
             issued_measurements=len(issued),until_stop=execution.now-execution.start,
             motion_s=execution.motion,photos=len(execution.frames),
             completed_cost=result.get("elapsed",720.),actual_requests=0)
    if fault.startswith("withdraw-"):
        out.update(withdrawn=bool(gate.get("confirmed")))
    return out


def experiments(withdraw=False):
    plans()
    for n in (61,77,84):
        def run():
            for f in (("withdraw-motion","withdraw-time") if withdraw else FAULTS):
                for enabled in ((True,) if withdraw else (False,True)):
                    yield experiment(n,f,enabled)
        if n==84:
            yield from run()
        else:
            from scripts.flexed_v8_roster_trials import config
            with patch.object(host,"controls",version),patch.object(simulation,"controls",version), \
                 patch.object(simulation,"study",config):
                yield from run()


def verify(row):
    f=row["fault"]
    if f.startswith("withdraw-"):
        if (not row["withdrawn"] or row["moved"] or row["used"] or not row["complete"]
                or not row["active_s4"] or not row["accepted"] or not row["asked"]):
            raise ValueError("No return to a certified later task")
    elif f=="intact":
        if not all(row[k] for k in ("complete","active_s4","accepted","asked","finished")):
            raise ValueError("No intact result")
        if (row["arm"]=="on")!=bool(row["moved"] and row["used"]):
            raise ValueError("Expected earlier exposure not adopted")
    else:
        if row["complete"] or row["used"] or row["accepted"] or row["asked"] or row["finished"]:
            raise ValueError("An unresolved identity escaped the ledger")
        if (f in ("unwritten","earlier-reused","no-alternative-budget") or row["arm"]=="off") and row["moved"]:
            raise ValueError("Movement escaped control")
        if row["active_s4"]!=(f not in ("earlier-reused","no-alternative-budget")):
            raise ValueError("The controlled interruption did not occur")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    p.add_argument("--withdraw",action="store_true")
    a=p.parse_args()
    rows=list(experiments(a.withdraw))
    for r in rows:
        verify(r)
    save(a.prefix,"WITHDRAW" if a.withdraw else "FAULTS",rows)
    print(len(rows),sum(r["complete"] for r in rows),sum(r["moved"] for r in rows))
