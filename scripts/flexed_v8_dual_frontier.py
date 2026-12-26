"""Two independently varied physical filters, both view orders fully legal.

Only the model double sees fixture bits. Real BT and MiniSpec first programs
remain exactly as originally issued. One extra front/back substitution on
the V8 entry is a synthetic controller proposal, never autonomous discovery.
"""
from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import mean
import json
from scripts.flexed_v8_program_control import (entry,paper,Instrument,Camera,prior,study,PHASES,
                                               BANK,read,candidate)
from scripts.flexed_v8_calendar_control import engine_instance,optimistic
from scripts.flexed_v8_body_history import Calendar,archive
from scripts.flexed_v8_stage_control import verified_exposures
from scripts.flexed_v8_cohort_report import save_table
from research.flexed_v8.referee import lines

ROLES=("srdrone","typefly","proposal","alternate")
CLOCKS=("ordinary","no-window")
MASKS=tuple(product((False,True),repeat=4))


def witnessed(inventory,values,requested):
    """Proof from reported typed observations, without inventing absent ones."""
    if len(inventory)!=len(set(inventory)) or len(inventory)!=4 or set(values)!=set(requested):
        raise ValueError("Unscoped report")
    obligations=set()
    for i in range(1,5):
        s,d="S%d"%i,"D%d"%i
        front=values.get(s,{}).get("reading",{})
        side=values.get(d,{}).get("fixture",{})
        if s in values and (front.get("asset_id") not in inventory or type(front.get("blocked")) is not bool
                            or front.get("possible") is not (not front["blocked"])):
            raise ValueError("Conflicting passage evidence")
        if d in values and (type(side.get("extinguisher_present")) is not bool
                            or side.get("possible") is not side["extinguisher_present"]):
            raise ValueError("Conflicting fixture evidence")
        if front.get("blocked") is True:
            obligations.add(s)
        elif side.get("extinguisher_present") is False:
            obligations.add(d)
        elif front.get("blocked") is False and side.get("extinguisher_present") is True:
            obligations.update((s,d))
        else:
            raise ValueError("This station has no disqualifying evidence or complete pair")
    return obligations


def instrument(base,fixtures):
    class Dual(base):
        def observation(self,k):
            if k.startswith("D"):
                b=fixtures[int(k[1:])-1]
                return {"fixture":dict(possible=b,extinguisher_present=b)}
            return super().observation(k)

        def required(self,delivered,records):
            if not self.schema.pair_sources or self.schema.single_target:
                raise ValueError("Wrong pair scope")
            self.final_exposures=verified_exposures(self.env,delivered,self.asked)
            values={r["object_id"]:r["facts"] for r in records}
            if (len(records)!=len(values) or set(delivered)!=set(values) or
                    any(values[k]!=self.observation(k) for k in values)):
                raise ValueError("Incorrect, duplicate or missing row")
            return witnessed(self.schema.registry,values,delivered)
    return Dual


def offered(base):
    """Symmetric controller proposal only. No masks, clock or travel information."""
    reply=deepcopy(base)
    work=reply["work"]
    if (work["keep_if"]!={"blocked":False,"extinguisher_present":True} or
            work["coverage"]!="all" or work["finish"]!="H"):
        raise ValueError("Unverified simultaneous predicate")
    work["sweep"],work["after_survey"]=work["after_survey"],work["sweep"]
    reply.pop("reason",None)
    reply.pop("memory",None)
    reply["action"]=dict(type="move",goal=work["sweep"][0])
    return reply


def run_one(role,gates,fixtures,clock,h,b,clocks,interpreter,offers):
    cal=Calendar(clocks,"campus")
    if role in ("srdrone","typefly"):
        proposal=offers[role]
        row=paper(79,role,gates,clock,proposal,interpreter,h,b,install=cal.install,
                  instrument=instrument(Instrument,fixtures))
        if role=="typefly":
            row.update(ideal=optimistic(proposal[0],row))
    else:
        def log(events,model):
            leading="S" if role=="proposal" else "D"
            if not model.asked or not model.asked[0][0].startswith(leading):
                raise ValueError("Ignored first authorized reading")
            for tag,i in model.asked:
                if not tag.startswith(leading):
                    k=leading+tag[1:]
                    if (k not in model.accepted or not (gates if leading=="S" else fixtures)[int(k[1:])-1]):
                        raise ValueError("Unnecessary complementary query")
        row=candidate(79,"supported-pair",gates,clock,offers[role],h,b,install=cal.install,
                      instrument=instrument(Camera,fixtures),options=dict(independent_follow=True),watch=log)
    def serial(bits):
        return "".join(str(int(v)) for v in bits)
    return dict(primary=serial(gates),secondary=serial(fixtures),profile=clock,role=role,
                fallbacks=cal.stats["fallbacks"],sparse=cal.stats["sparse"],**row)


def generate(root):
    from scripts.flexed_v8_scalar_bank import checked
    cal=list(archive())
    if cal!=read(root/"prior-motion.json"):
        raise ValueError("Motion source changed")
    bank=checked(root/"paired-history.json")
    h=prior(79,read(BANK))
    offers={k:entry(79,k) for k in ("flexed","typefly","srdrone")}
    offers.update(proposal=offers["flexed"],alternate=offered(offers["flexed"]))
    engine=engine_instance()
    try:
        for clock,g,f,role in product(CLOCKS,MASKS,MASKS,ROLES):
            try:
                yield run_one(role,g,f,clock,h,bank,cal,engine,offers)
            except Exception as e:
                raise ValueError((clock,g,f,role)) from e
    finally:
        engine.close()


def summary(data):
    bitstrings=["".join(str(int(v)) for v in mask) for mask in MASKS]
    by={(v["profile"],v["primary"],v["secondary"],v["role"]):v for v in data}
    if len(data)!=len(by) or set(by)!=set(product(CLOCKS,bitstrings,bitstrings,ROLES)):
        raise ValueError("Unpaired programs")
    # When a first filter rejects, the unseen state of the other side
    # cannot affect any decision or produce information for later sites.
    for k in ROLES[2:]:
        for c,m in product(CLOCKS,bitstrings):
            select=[v for v in data if v["role"]==k and v["profile"]==c and
                    v["primary" if k=="proposal" else "secondary"]==m and not v["expired"]]
            if len({tuple(v[j] for j in ("calls","shots","elapsed","P","G","travel")) for v in select})>1:
                raise ValueError("Check unreturned complementary information")
    for clock in CLOCKS:
        for label in ("all","more-front","more-side","equal"):
            def valid(a,b):
                return label=="all" or label==("equal" if a==b else "more-front" if a>b else "more-side")
            cases=[(g,f) for g in bitstrings for f in bitstrings if valid(g.count("1"),f.count("1"))]
            supported=[(g,f) for g,f in cases if all(by[clock,g,f,k]["complete"] for k in ROLES)]
            for k in ROLES:
                xs=[by[clock,g,f,k] for g,f in supported]
                def avg(vs):
                    return round(mean(vs),6) if xs else ""
                def charged(v):
                    return v["elapsed"]+v.get("cpu_ms",0.)*.001
                def gain(method):
                    return [charged(by[clock,g,f,method])-charged(by[clock,g,f,k]) for g,f in supported]
                yield dict(profile=clock,conditional_counts=label,role=k,n=len(cases),supported=len(xs),
                           **{z:avg(v[z] for v in xs) for z in ("elapsed","wait","travel","calls","shots")},
                           with_cpu=avg(charged(v) for v in xs),
                           **{z+"_gain_s":avg(gain(z)) for z in ROLES[:3]},
                           max_stream_gain_s=avg(by[clock,g,f,"typefly"]["ideal"]-charged(by[clock,g,f,k])
                                                 for g,f in supported),
                           **{z:sum(v.get(z,0) for v in xs) for z in ("expired","fallbacks","sparse","P","G")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("ledger",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--table",type=Path)
    o=p.parse_args()
    if not o.read:
        with o.ledger.open("x") as out:
            for r in generate(o.root):
                print(json.dumps(r,allow_nan=False),file=out,flush=True)
    tab=list(summary(lines(o.ledger)))
    if o.table:
        save_table(o.table,tab)
    for r in tab:
        if r["role"]=="alternate" or r["conditional_counts"]=="all":
            print(*(r[k] for k in ("profile","conditional_counts","role","supported","with_cpu","proposal_gain_s","expired")))
