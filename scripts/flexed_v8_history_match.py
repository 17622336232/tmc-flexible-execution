"""Change only the history handed to the current V8 execution loop.

Development sensitivity analysis. All service banks are cut at 61. Never
use a current or later answer to train a candidate, choose a width, fill
a missing input or resolve a condition. The deployed schedule is untouched.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.mobile_baselines import read_instruction
from research.flexed_v8.referee import read
from scripts.flexed_v8_question_shape import lookup
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_history_refresh import BLOCKS
from scripts.flexed_v8_material_protocol import (
    FORECAST,FORECAST_HASH,FORECAST_GROUPS,RELEASE_GROUPS,TRANSFER_GROUPS,
    controls,trial,history_path)
from scripts.flexed_v8_same_material import (
    Measured,Recording,Unsupported,paired_execution)

EVALUATE=FORECAST_GROUPS+RELEASE_GROUPS+TRANSFER_GROUPS
NAMES=("deployed","wider","same-reader")


def readers():
    if max(BLOCKS)>=min(EVALUATE) or digest(FORECAST)!=FORECAST_HASH:
        raise ValueError("Unverified or overlapping clock bank")
    tags=lookup(BLOCKS)
    if len(tags)!=len(BLOCKS) or any(len(v)!=1 for v in tags.values()):
        raise ValueError("Unmapped reader shape")
    return {k:next(iter(v)) for k,v in tags.items()}


def narrow(pool,tags,key,field,minimum):
    """Narrow only the initial observation role, including all outcomes.

    Minimum support must exist before a live request. No outcome-dependent
    shrinkage. The unchanged selection gate checks survival after waiting.
    Keep all other roles and the full failure/timeout records in scope.
    """
    if any(r["block"] not in tags and not r["block"].startswith("older-") for r in pool):
        raise ValueError("Unknown history source")
    exact={r["block"] for r in pool if r["field"]==field and r["n"]==1
           and tags.get(r["block"])==key and r.get("write_s") is not None}
    if len(exact)<minimum:
        return pool,"fallback"
    return [r for r in pool if r["field"]!=field or tags.get(r["block"])==key],"reader"


def sources(n,tags,data):
    cfg=trial(n)
    setup=controls(cfg)
    sensor=setup["inspection"]
    field=("identity_match" if getattr(sensor,"single_target",False) else
           "blocked" if getattr(sensor,"pair_sources",False) else sensor.first)
    rows=data["equipment" if cfg["transfer"]["scene"]=="equipment" else "other"]
    key=sha256(read_instruction(sensor).encode()).hexdigest()
    filtered,kind=narrow(rows,tags,key,field,setup["policy"]["min_rows"])
    return field,((NAMES[0],read(history_path(cfg)),"original"),(NAMES[1],rows,"role"),
                  (NAMES[2],filtered,kind))


def control(n,tags,data):
    cfg=trial(n)
    field,bank=sources(n,tags,data)
    reference=read(FORECAST.parent/("same-verified-%02d-a.json"%n))[0]
    if reference["mode"]!="full" or reference["group"]!=n:
        raise ValueError("Incorrect reference")
    prior=None
    last=None
    for name,rows,kind in bank:
        support={r["block"] for r in rows if r["n"]==1 and r["field"]==field}
        flags=dict(group=n,mode=name,condition=kind,primary_layouts=len(support))
        if name==NAMES[0]:
            last={k:reference[k] for k in ("status","elapsed","wait","travel","calls","local","forward")}
            prior=reference["elapsed"]
        elif name==NAMES[2] and rows==bank[1][1]:
            pass  # Same data. Reuse, do not rerun the same intervention.
        else:
            try:
                if prior is None:
                    raise Unsupported("no-reference")
                tape=Recording(n,"flexed",Measured(cfg))
                h=dict(read(cfg["history"]),two_views=rows)
                r=paired_execution(n,h,tape,"full")
                if tape.clock.missing or r["expired"]:
                    raise Unsupported(tape.clock.missing or "calculation-limit")
                last=dict(status="conditional",elapsed=r["elapsed"],wait=r["wait"],travel=r["travel"],
                          calls=r["calls"],local=r["P"],forward=r["G"])
            except Unsupported as exc:
                last=dict(status=str(exc),elapsed=None,wait=None,travel=None,calls=None,local=None,forward=None)
        delta=round(last["elapsed"]-prior,6) if last["status"]=="conditional" else None
        yield dict(**flags,**last,extra_s=delta)


def motion_evidence(tags,data):
    """For *all* observed changes, omit the other arms' clocks in turn.

    The original banks and issued histories stay frozen. Flights without
    an initial controller answer or a supported action leg cannot get a
    counterfactual duration. Compare the same group of visible movements.
    """
    from scripts.flexed_v8_material_protocol import ARM
    other=tuple(m for m in ARM if m!="flexed")
    for n in EVALUATE:
        cfg=trial(n)
        field,bank=sources(n,tags,data)
        variants=[(NAMES[0],bank[0][1]),(NAMES[1],bank[1][1])]
        if bank[2][1]!=bank[1][1]:
            variants.append((NAMES[2],bank[2][1]))
        for label,remove in [("all",()),*(("minus-"+m,(m,)) for m in other),("own",other)]:
            base=None
            changed=False
            out=[]
            for name,old in variants:
                if label!="all" and name!=NAMES[0] and not base:
                    break
                clock=Measured(cfg,omit_motion=remove)
                try:
                    tape=Recording(n,"flexed",clock)
                    h=dict(read(cfg["history"]),two_views=old)
                    result=paired_execution(n,h,tape,"full")
                    if clock.missing or result["expired"]:
                        raise Unsupported(clock.missing or "calculation-limit")
                    if name==NAMES[0]:
                        base=result["elapsed"]
                    gap=round(result["elapsed"]-base,6) if base is not None else None
                    if gap:
                        changed=True
                    missing=["-".join(edge)+"="+"+".join(sorted(set(clock.motion_sources[edge])))
                             for edge in clock.visits if "flexed" not in clock.motion_sources[edge]]
                    note=dict(status="conditional",difference=gap,travel=result["travel"],
                              wait=result["wait"],used_other=" ".join(missing))
                except Unsupported as exc:
                    note=dict(status=clock.missing or str(exc),difference=None,travel=None,wait=None,used_other="")
                out.append(dict(group=n,role=field,source=label,bank=name,**note))
            yield from out
            # No need to perturb clocks on a completely unchanged trace.
            if label=="all" and not changed:
                break


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("raw",type=Path)
    parser.add_argument("--table",type=Path)
    parser.add_argument("--motion",action="store_true")
    opt=parser.parse_args()
    tags=readers()
    data=read(FORECAST)
    rows=list(motion_evidence(tags,data)) if opt.motion else [r for n in EVALUATE for r in control(n,tags,data)]
    write(opt.raw,rows)
    if opt.table:
        save_table(opt.table,rows)
    for v in rows:
        print(*v.values())
