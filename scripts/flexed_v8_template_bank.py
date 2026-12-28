"""Keep compatible earlier GPT delegations, with no use of a future reply."""
from argparse import ArgumentParser
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import gc, json
from scripts import flexed_v8_catalog_fit as fit
from scripts.flexed_v8_catalog_fit import past, prepared, train, lab, shifts, method, issued
from scripts.flexed_v8_slot_series import digest, run, sealed
from scripts.flexed_v8_stage_bank import root, read

LOCK = "0ce58cfede1531f60c426f96cbc96dfe6c3a63d3e6fe88d052fd7570962b5727"
OUTPUT = train.HOME/"candidates80.jsonl"
MATCH = ("instruction","execution_scope","transfer","local_photography",
         "motion_budget","per_arm","deadline","model","effort")


def record(number):
    if number>80 or number not in past.FULL:
        raise ValueError("Not an earlier task")
    return read(root(number)/"registration.json")["config"]


class ReachedFirstAction(Exception):
    """The search must end before the first primary receipt."""


def prefix(n, template):
    gc.collect(0)
    gc.collect(1)
    schedule = prepared.opener(fit.software(),fixed="survey")
    data, signal, number, _ = template
    seen = []
    certificate = prepared.guard.certificate
    def capture(*args,**kw):
        value = certificate(*args,**kw)
        seen.append(value)
        return value
    def before(*args, **kw):
        q = schedule(*args,instrument=past.SENSOR,**kw)
        q["contract"] = seen[0] if seen else None
        raise ReachedFirstAction(q)
    job = n,"0100","0100" if n in lab.sim.CAMPUS else "","ordinary","flexed"
    with patch.object(prepared.guard,"certificate",capture), \
            patch.object(train.paired_choice,"first_batch",before),past.without_opening_clock(), \
            patch.object(lab.sim,"signal",lambda _:signal):
        try:
            result = lab.sim.trial(job,None,table={n:data})
        except ReachedFirstAction as observed:
            return observed.args[0]
        if result.get("actual_requests"):
            raise ValueError("Unexpected dispatch")
        return {"why":"no-eligible-offer"}


@lru_cache(None)
def pool():
    if digest(Path("docs/FLEXED_V8_TEMPLATE_COVERAGE.md")) != LOCK:
        raise ValueError("Changed coverage plan")
    catalogue = fit.fit(80)[0]["base"]
    known = {v.profile.contract:v.start for v in catalogue.items}
    bank, audit = {}, []
    templates = past.templates(80)
    # A pickle digest can distinguish two equal strings that alias each
    # other in only one caller. Compare the actual frozen structures when
    # counting repeated historical offers. Never substitute another key
    # for the one used in a rollout or in the deployment check.
    representatives = {}
    for n,template in templates.items():
        item = prefix(n,template)
        if not item.get("price_key") or item["price_key"] != known[item["signature"]]:
            raise ValueError("Reference price not reconstructed")
        representatives[item["signature"]] = item["contract"]
    for n,(data,_,_,_) in sorted(templates.items()):
        task = data[0]
        for i in (j for j in past.FULL if j<=80):
            old = record(i)
            if old["instruction"] != task["instruction"]:
                continue
            row = dict(task=n,source=i,status="different-authorization")
            audit.append(row)
            if any(old.get(k)!=task.get(k) for k in MATCH):
                continue
            try:
                offer = past.entry(i,"flexed",protocol=record)
            except ValueError as e:
                if str(e) not in ("Entry has observation-specific facts","Changed first instruction"):
                    raise
                row.update(status="unsupported-first-answer")
                continue
            raw = root(i)/"flexed/private/robot/model_calls.jsonl"
            with raw.open() as stream:
                stamp = past.opening(json.loads(stream.readline()))
            if not stamp:
                row.update(status="missing-clock")
                continue
            body = data[:2]+(offer,)+data[3:]
            template = body,past.SimulatedOpening(stamp[1]),i,digest(raw)
            result = prefix(n,template)
            tag = result.get("signature")
            key = result.get("price_key")
            if not (key and tag):
                row.update(status=result["why"])
            elif tag in known:
                if representatives[tag]!=result["contract"]:
                    raise ValueError("Different price at the same historical offer")
                row.update(status="already-covered" if key==known[tag] else "equivalent-values")
            else:
                if tag in bank:
                    if representatives[tag]!=result["contract"] or n!=bank[tag][0]:
                        raise ValueError("Ambiguous source")
                    bank[tag][-1].update(status="earlier-equivalent")
                representatives[tag] = result["contract"]
                bank[tag] = (n,key,template,row)
                row.update(status="new-template")
    return bank,audit


def signature():
    manifests = sorted((tag,n,key,template[2],template[3]) for tag,(n,key,template,row) in pool()[0].items())
    return past.manifest([LOCK,digest(Path(__file__)),fit.sources(80),digest(fit.target(80)),manifests])


def tasks():
    for tag,(n,key,template,row) in sorted(pool()[0].items()):
        for job in fit.tasks(80):
            if job[0]==n:
                yield job[:3]+(tag+"|"+job[3],job[4])


def simulate(job):
    tag,phase = job[3].split("|")
    n,key,template,_ = pool()[0][tag]
    if job[0]!=n:
        raise ValueError("Different contract")
    # The physical and time histories are fixed beforehand. Only the
    # earlier programme for this role changes, never its permissions.
    with patch.object(past,"templates",lambda cut:{n:template}):
        r = fit.evaluate(80,job[:3]+(phase,job[-1]))
    if r["initial"].get("price_key",key)!=key or r["initial"].get("signature",tag)!=tag:
        raise ValueError("Incompatible opening or proof")
    return dict(r,phase=job[3])


@lru_cache(None)
def extended():
    records,wall = sealed(OUTPUT,list(tasks()),signature())
    store = {}
    for r in records:
        tag,phase = r["phase"].split("|")
        n,key,template,_ = pool()[0][tag]
        if r["prior_opening"]!=template[2] or r["task"]!=n:
            raise ValueError("Different earlier programme")
        if r["complete"]:
            issued(r)
            for j,(g,d,w,h) in enumerate(r["clock_receipts"]):
                if (d,w,h)!=fit.times(80,*phase.split("/"),g,r["observed"][:j]):
                    raise ValueError("Clock changed")
        store[tag,r["mask"],phase,r["arm"]] = r
    signals, work = past.training(80)
    blocks = defaultdict(list)
    for k,(b,_,_) in signals.items():
        blocks[b].append(k)
    result,details = {},[]
    for stress,original in fit.fit(80)[0].items():
        entries = list(original.items)
        for tag,(n,key,template,_) in sorted(pool()[0].items()):
            opt = template[0][1]["flexed"].settings["policy"]
            def query(m,k,a):
                return store[tag,m,fit.select_row(stress,a)+"/"+k,a]
            def cost(m,b,a):
                return train.costs(query(m,k,a) for k in blocks[b])
            samples = [query(m,k,a) for m in sorted(set(work[n].values())) for k in signals for a in method.ARMS]
            pairs = [(i,b,cost(m,b,"stream"),cost(m,b,"survey")) for i,m in work[n].items() for b in blocks]
            profile = method.fit(tag,pairs,minimum=opt["min_rows"],resamples=opt["resamples"])
            provenance = past.manifest([signature(),original.observed,key,tag,digest(OUTPUT)])
            meta = prepared.Manifest(original.observed,provenance,original.runtime)
            entries.append(prepared.pack(key,meta,profile))
            vote = method.vote(profile,tag,opt,instrument=past.SENSOR)
            details.append(dict(task=n,source=template[2],history=stress,rows=len(samples),
                      failures=sum(not v["complete"] for v in samples),
                      off=sum(v["initial"].get("program")!=v["arm"] for v in samples),
                      proposal=vote["selected"],gain=vote["scores"]["survey"]["gain_s"],
                      risk=vote["scores"]["survey"]["risk_delta"]))
        result[stress] = prepared.snapshot(entries)
    return result,details,wall


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--report",type=Path)
    a = p.parse_args()
    print(Counter(v["status"] for v in pool()[1]),flush=True)
    if a.report:
        tables,costs,times = extended()
        train.save(a.report,"SOURCES",pool()[1])
        train.save(a.report,"PRICES",costs)
        train.save(a.report,"FIT",times)
        print(*costs,sep="\n")
    else:
        run(OUTPUT,tasks,simulate,signature,a.workers)
