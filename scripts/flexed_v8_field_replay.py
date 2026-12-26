"""Within-mission removal tests, preserving the second cohort's actual reads.

This is not a new completion statistic. Decline an alternate path if a
measured transition or the response to the required question is absent.
Never slice the output of a four-image request into four imagined calls.
"""
from argparse import ArgumentParser
from scripts.flexed_v8_field_protocol import study,controls,SOURCES,GROUPS,BASE
from scripts.flexed_v8_joint_replay import Player,Transcript,once,Unsupported,prior,read,lines,BANK
from scripts.flexed_v8_cohort_report import save_table


def denied(traces):
    """Observed indirect transfers are not admissible as one direct leg."""
    pairs=set()
    for actions in traces:
        at="H"
        stop=False
        for v in actions:
            if v["event"]=="move_failure":
                break
            if v["event"]!="move_end":
                continue
            k=v["key"]
            if k.startswith(("via-","home-leg-")):
                stop=True
                continue
            if stop and k!="H":
                pairs.add((at,k))
            at,stop=k,False
    return pairs


class Measured(Transcript):
    def __init__(self,n):
        super().__init__(n,specification=study,capabilities=controls)
        folder=BASE/self.cfg["id"]
        self.transfers=denied([lines(folder/arm/"private/flight/flight.jsonl") for arm in self.cfg["order"]])
        if not read(folder/"flexed/grade.json")["strict"]:
            raise Unsupported("no-successful-anchor")
        self.log=lines(self.root/"scheduler.jsonl")

    def __call__(self,env):
        model=Player(self,env)
        def check(goal):
            destination,=[k for k,v in env.goals.items() if goal==v]
            if (env.active,destination) in self.transfers:
                raise ValueError("Indirect trip cannot be issued as a single leg")
            return True
        env.platform.check_goal=check
        return model


def contrast(n):
    old=SOURCES[GROUPS.index(n)]
    h=prior(old,read(BANK))
    try:
        tape=Measured(n)
    except Unsupported as exc:
        reason=str(exc)
        tape=None
    best=None
    for variant in ("full","no-P","no-G","no-delay","wait","fixed"):
        r=dict(group=n,arm=variant,status="unsupported",reason="",elapsed_s="",wait_s="",
               movement_s="",adopted_delegation=False,cpu_ms="",with_checks_s="",P="",G="",deferred="",
               calls="",gain_s="",including_checks_s="")
        if tape is None:
            yield dict(r,reason=reason)
            continue
        if variant!="full" and best is None:
            yield dict(r,reason="unmatched-anchor")
            continue
        try:
            v=once(n,tape,variant,history=h)
            if variant=="full":
                # Reject a replay that happens to read the same pictures
                # but follows a different early commitment at the anchor.
                e=[x for x in tape.log if x["event"]=="advance"]
                if (any(sum(x["selected"].startswith(k) for x in e)!=v[k] for k in ("P","G"))
                        or sum(x["event"]=="postponed" for x in tape.log)!=v["deferred"]):
                    raise Unsupported("changed-commitments")
                best=v
            yield dict(r,**v,status="complete",gain_s=round(v["elapsed_s"]-best["elapsed_s"],6),
                       including_checks_s=round(v["with_checks_s"]-best["with_checks_s"],6))
        except Unsupported as exc:
            yield dict(r,reason=str(exc))


if __name__=="__main__":
    from pathlib import Path
    p=ArgumentParser()
    p.add_argument("--end",type=int,choices=GROUPS,default=GROUPS[-1])
    p.add_argument("--table",type=Path)
    opt=p.parse_args()
    data=[r for n in GROUPS if n<=opt.end for r in contrast(n)]
    if opt.table:
        save_table(opt.table,data)
    for r in data:
        print(r["group"],r["arm"],r["reason"] or r["gain_s"])
