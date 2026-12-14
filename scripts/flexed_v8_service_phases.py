"""Split observed mobile blocking at real service milestones. Post-seal only.

The first text may not include a complete or safe command. This is an upper
bound on the overlap available by acting only after the first text, conditional
on fixed send, return and action times. Transport setup, flight, scheduling
and failed turns stay in the original end-to-end ledger.
"""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data

ORDER=("open","headers","event","first_text","accepted")


CONNECTION=("connecting","tcp","tls","submitted")


def connection(record,duration):
    """Validate a local HTTPS prefix. Old receipts cannot identify a stage."""
    if "connection_phase_seconds" not in record:
        return None
    marks=record["connection_phase_seconds"]
    service=record["service_phase_seconds"]
    if (not isinstance(marks,dict) or set(marks)!=set(CONNECTION[:len(marks)])
        or any(type(v) not in (float,int) or not isfinite(v) or v<0 or v>duration for v in marks.values())
        or (marks and "open" not in service)
        or ("headers" in service and "submitted" not in marks)):
        raise ValueError("Incomplete or invalid connection prefix")
    times=[service.get("open",0.)]+[marks[k] for k in CONNECTION if k in marks]+[service.get("headers",duration)]
    if times!=sorted(times):
        raise ValueError("Out-of-order connection")
    return dict(marks=marks,last=CONNECTION[len(marks)-1] if marks else "before-connect",
                after_write_s=times[-1]-marks["submitted"] if "submitted" in marks else None,
                received_headers="headers" in service)


def split(record,body):
    a,b=(record[k+"_monotonic_seconds"] for k in ("dispatched","return"))
    phases=record["service_phase_seconds"]
    if (not isfinite(a) or not isfinite(b) or a>b or set(phases)-set(ORDER)
        or any(type(v) not in (float,int) or not isfinite(v) or not 0<=v<=b-a for v in phases.values())):
        raise ValueError("Invalid milestone")
    marks=[key for key in ORDER if key in phases]
    if [k for k in marks if k!="accepted"]!=list(ORDER[:len(marks)-int("accepted" in phases)]):
        raise ValueError("Skipped checkpoint")
    if (("accepted" in phases and "event" not in phases)
            or [phases[k] for k in marks]!=sorted(phases.values())):
        raise ValueError("Out-of-order service")
    ok="output" in record and "error" not in record
    if ok and "accepted" not in phases:
        raise ValueError("Missing completion gate")
    if not ok and not record.get("error"):
        raise ValueError("No outcome")
    def movement(t0,t1):
        return sum(max(0.,min(t1,end)-max(t0,begin)) for begin,end,*_ in body)
    ready=a+phases.get("first_text",b-a)
    early=movement(a,ready)
    late=movement(ready,b)
    if early>ready-a+.000001 or late>b-ready+.000001:
        raise ValueError("Overlapping body segments")
    prep=sum(record.get("preparation_seconds",{}).values())
    if not isfinite(prep) or prep<0:
        raise ValueError("Preparation time")
    return dict(attempt=record["logical_job_attempt"],images=len(record["image_sha256"]),
            terminal=marks[-1] if marks else "before-open",complete=ok,streamed="first_text" in phases,
            connection=connection(record,b-a),
            failure=(record.get("error") or {}).get("code"),setup_s=prep,phases=phases,
            service_s=b-a,pre_s=ready-a,post_s=b-ready,early_body_s=early,late_body_s=late,
            blocked_pre_s=ready-a-early,blocked_post_s=b-ready-late)


def stage(ep,cfg):
    a=audit(ep,cfg)
    calls=lines(ep/"private/robot/model_calls.jsonl")
    _,body,open_action=clock_data(ep)
    selected=[split(call,body) for call in calls if "dispatched_monotonic_seconds" in call]
    if len(selected)!=a["dispatched"]:
        raise ValueError("Unmatched reservations")
    totals={key:sum(v[key] for v in selected) for key in
        ("setup_s","service_s","pre_s","post_s","early_body_s","late_body_s","blocked_pre_s","blocked_post_s")}
    if (abs(totals["service_s"]-a["service_s"])>1e-5 or
        abs(totals["early_body_s"]+totals["late_body_s"]-a["overlap_s"])>1e-5 or
        abs(totals["blocked_pre_s"]+totals["blocked_post_s"]-a["wait_s"])>1e-5):
        raise ValueError("Observed time mismatch")
    done=[v for v in selected if v["complete"]]
    return dict(arm=ep.name,seal=digest(ep/"digests.json"),passed=a["passed"],calls=selected,
        open_action=bool(open_action),totals=totals,returned=len(done),streamed=sum(v["streamed"] for v in done),
        on_returns={key:sum(v[key] for v in done) for key in totals},
        failures=dict(Counter((v["failure"] or "unknown")+"@"+v["terminal"] for v in selected if not v["complete"])))


def study(folder):
    reg=folder/"registration.json"
    cfg=read(reg)["config"]
    if cfg["id"]!=folder.name or any(not (folder/k/"digests.json").is_file() for k in cfg["order"]):
        raise ValueError("A complete sealed registration is required")
    rows=[stage(folder/k,cfg) for k in cfg["order"]]
    return dict(group=folder.name,registry=digest(reg),code=digest(Path(__file__)),rows=rows,
        scope="Post-seal relative local timestamps. Before first streamed text includes any setup after dispatch. "
              "No text delta means no measured opportunity for streamed control. "
              "Submission is a local write, not proof the service received the request. "
              "Historical missing connection clocks cannot distinguish a setup failure from upstream waiting. "
              "Overlap includes failed actions and is not adoption or a causal effect.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("group")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error("Existing record")
    r=study(BASE/a.group)
    write(a.out,r)
    for v in r["rows"]:
        print(v["arm"],v["passed"],v["returned"],v["streamed"],v["failures"],
              {k:round(v["on_returns"][k],2) for k in ("pre_s","post_s","early_body_s","late_body_s","setup_s")})
