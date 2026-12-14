"""One controlled co-read opportunity from development flight 9.

Hold the two field releases and the real post-survey order constant. Vary
permission, the instruction on return, and *intact* real service clocks.
This measures a local decision's consequence, not new controller successes.
"""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean

from research.flexed_v8.history import digest
from research.flexed_v8.pair_schedule import select
from research.flexed_v8.recourse import decide,packet_eligible
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_clocks import model,BASE
from scripts.flexed_v8_mobile_packet_reply import reconstruct,decision_before_first_packet


def execute(plan,body,clocks,joint,mixed,fee,initial):
    """Replay from an actual held S2 photo. The test fixture owns all events."""
    if plan not in ("single","pair","immediate"):
        raise ValueError("Unsupported schedule")
    t=initial
    visits=[]
    used=set()
    shots={"S2"}
    slots=[]
    def visit(name,key):
        if name.startswith("D") and "S"+name[1:] not in used:
            raise ValueError("Unreleased close-up")
        if name=="H" and used!={"S2","S3","S4","D2","S5","S6","D5"}:
            raise ValueError("Early home")
        visits.append(name)
        shots.add(name)
        return body[key]
    def read_job(names,seconds,move=None):
        nonlocal t
        if seconds<=0 or not set(names)<=shots or set(names)&used:
            raise ValueError("No available material")
        slots.append(names)
        # Only one committed leg may overlap. A returned field cannot
        # authorize any step performed during its own pending request.
        travel=fee+visit(*move) if move else 0.
        t+=max(seconds,travel)
        used.update(names)
    if plan=="single":
        read_job(["S2"],clocks["S2"],("S3","next"))
        read_job(["S3"],clocks["S3"],("S4","third"))
    else:
        t+=fee+visit("S3","next")
        read_job(["S2","S3"],joint,("S4","third"))
    if plan=="immediate":
        t+=visit("D2","detour")
        read_job(["D2","S4"],mixed,("S4","repeat"))
        t+=visit("S5","fourth")
    else:
        read_job(["S4"],clocks["S4"],("S5","fourth"))
    read_job(["S5"],clocks["S5"],("S6","fifth"))
    read_job(["S6"],clocks["S6"],("D5","near"))
    read_job(["D5"],clocks["D5"])
    if "D2" not in used:
        t+=visit("D2","inbound")
        read_job(["D2"],clocks["D2"])
        t+=visit("H","short")
    else:
        t+=visit("H","long")
    return dict(seconds=t,fields=len(used),calls_left=len(slots),visits=visits,reads=slots)


def actions(arm,expected):
    observed=[]
    elapsed=[]
    dt=0.
    for a,b,k,v in arm["action"]:
        dt+=b-a
        if k=="photo" or v=="H" and k=="move":
            observed.append(v)
            elapsed.append(dt)
            dt=0.
    if observed!=expected or dt:
        raise ValueError("Schedule support does not match")
    return elapsed


def routes(arms):
    a=actions(arms["without-merge"],["H","S1","S2","S3","S4","S5","S6","D5","D2","H"])
    b=actions(arms["flexed"],["H","S1","S2","S3","S4","D2","S4","S5","S6","D5","H"])
    return dict(next=a[3],third=a[4],fourth=a[5],fifth=a[6],near=a[7],inbound=a[8],
                short=a[9],detour=b[5],repeat=b[6],long=b[10])


def policies(ep):
    """Neither future service clocks nor unsent replies are available here."""
    s,cost,opts,intent=decision_before_first_packet(ep,state_only=True)
    changed=dict(opts,packet_routing=True)
    choices={}
    for grant in (False,True):
        for method in ("old","updated","fixed"):
            if method=="old":
                action=select(s,cost,opts,"flexed")
            else:
                action=select(s,cost,changed,"flexed" if method=="updated" else "without-history",
                              can_redirect=grant)
            if action["why"]=="calculation-limit":
                raise RuntimeError("Decision time limit. Log as inconclusive.")
            choices[grant,method]=action
    # From here on, the packet has actually been received. Its two earlier
    # judgments and the reached third position are now available.
    arrived=reconstruct(ep)
    if (arrived["goal"]!="D2" or arrived["state"].at!="S4" or
            arrived["accepted"]!=["S2","S3"] or intent.on_owed):
        raise ValueError("Outside controlled scope")
    selected=[]
    for grant,action in product((False,True),("record","request-visit")):
        for method in ("single","old","fixed","updated"):
            choice=choices.get((grant,method))
            do_pair=bool(choice and choice["selected"]=="combine")
            plan="single"
            delay=0.
            reason="single"
            if do_pair:
                plan="pair"
                reason="keep-arrival"
                if action=="request-visit":
                    plan="immediate"
                    reason="follow-visit"
                    # The historical first-field implementation did not
                    # reschedule D2. No permission is invented for old trials.
                    if method!="old":
                        permit=packet_eligible(replace(arrived["offer"],on_owed=grant),
                                    replace(arrived["intent"],on_owed=grant),arrived["old"],arrived["ledger"],
                                    arrived["goal"],arrived["packet"],arrived["held"],arrived["reply"])
                        if permit!=grant:
                            raise ValueError("Permission mismatch")
                        if permit:
                            after=decide(arrived["state"],arrived["goal"],arrived["costs"],changed,
                                         "flexed" if method=="updated" else "without-history")
                            delay=changed["compute_ms"]/1000.
                            reason=after["why"]
                            if after["selected"]=="later":
                                plan="pair"
            selected.append(dict(grant=grant,instruction=action,method=method,plan=plan,reason=reason,
                              price_before=choice and choice["why"],review_s=delay))
    return selected,opts["compute_ms"]/1000.,cfg_start(s)


def cfg_start(s):
    return read(BASE/"row-dev09/registration.json")["config"]["deadline"]-s.remaining


def study():
    folder=BASE/"row-dev09"
    selected,fee,initial=policies(folder/"flexed")
    cfg=read(folder/"registration.json")["config"]
    result={k:model(folder/k,cfg) for k in cfg["order"]}
    passing={k:r for k,r in result.items() if not r.get("reason")}
    singles={k:r["durations"] for k,r in passing.items() if not any("+" in v for v in r["durations"])}
    paired={k:r["durations"]["S2+S3"] for k,r in passing.items() if "S2+S3" in r["durations"]}
    mixed=passing["flexed"]["durations"]["D2+S4"]
    body=routes(passing)
    if len(singles)!=5 or len(paired)!=2:
        raise ValueError("Use the complete available timing grid")
    rows=[]
    for source,merged in product(singles,paired):
        alternatives={k:execute(k,body,singles[source],paired[merged],mixed,fee,initial)
                      for k in ("single","pair","immediate")}
        rows.append(dict(source=source,paired=merged,variants=alternatives))
    stats=[]
    for grant,command in product((False,True),("record","request-visit")):
        act={r["method"]:r for r in selected if r["grant"]==grant and r["instruction"]==command}
        def costs(key):
            return [r["variants"][act[key]["plan"]]["seconds"]+act[key]["review_s"] for r in rows]
        ours=costs("updated")
        for name in ("single","old","fixed"):
            diffs=[x-y for x,y in zip(costs(name),ours)]
            same=[value for value,r in zip(diffs,rows) if r["source"] not in {"original","srdrone","typefly"}]
            stats.append(dict(grant=grant,instruction=command,reference=name,updated=act["updated"]["plan"],
                same_reader=dict(conditions=len(same),mean_s=mean(same),min_s=min(same),max_s=max(same)),
                ref_plan=act[name]["plan"],benefit_s=mean(diffs),min_s=min(diffs),max_s=max(diffs),
                pattern=[sum(x>.001 for x in diffs),sum(abs(x)<=.001 for x in diffs),sum(x<-.001 for x in diffs)]))
    return dict(source=digest(folder/"registration.json"),body=body,fee_s=fee,initial_s=initial,
                singles=list(singles),paired=paired,mixed=mixed,choices=selected,costs=rows,stats=stats,
                excluded=[k for k,v in result.items() if v.get("reason")],
                scope="One actual flight configuration. Ten correlated clock settings, two synthetic permissions and two controller reactions. All downstream checks fixed at observed conditions. No new completions.")


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    out=ap.parse_args()
    report=study()
    write(out.out,dict(report,program=digest(Path(__file__))))
    for r in report["stats"]:
        print(r["grant"],r["instruction"],r["reference"],r["updated"],r["ref_plan"],
              round(r["benefit_s"],3),round(r["min_s"],3),round(r["max_s"],3),r["pattern"])
