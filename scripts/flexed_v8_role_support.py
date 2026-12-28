"""Reprice only overlapping service roles, not anonymous timing transfers."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from scripts import flexed_v8_template_bank as bank
from scripts import flexed_v8_supported_cost as support
from scripts import flexed_v8_ordinal as measured
from scripts import flexed_v8_catalog_trial as deployment
from scripts.flexed_v8_catalog_fit import past, prepared, train, method, digest, run, sealed
from scripts.flexed_v8_chronology import before, context

LOCK = "038fa25614481dcaa40c79667ccfaca13dfbe456bcbfd60c324108cfaaeef6d3"
TARGET = train.HOME/"same-role01.jsonl"
CENSOR = (method.Price(720.,720.,1.,1.),method.Price.unknown(720.))


def paired_profile(tag, pairs, valid, settings):
    if len(valid)<max(settings["min_rows"],4) or not valid<=set(pairs):
        return None
    samples = [method.Sample(name,name,max(a.upper,b.upper),(a,b))
               for name,(a,b) in sorted(pairs.items())]
    groups = method.rate(samples,settings["min_rows"],settings["resamples"])
    def prices(cluster):
        return tuple(method.average(r.outcome[i] for r in cluster) for i in range(2))
    estimates = tuple(("paired/"+k,*prices(g)) for k,g in sorted(groups.items()))
    # A single joint sample is both the duty and the clock. Do not
    # duplicate the estimate, call the original §5–6 primitive directly.
    return Joint(tag,estimates,len(valid))


class Joint:
    def __init__(self,tag,estimates,count):
        self.tag,self.estimates,self.count = tag,estimates,count

    def profile(self):
        # Every group is a genuine joint estimate. Name the complete
        # empirical group for the duty marginal and all stresses for the
        # clock marginal. There are no independent cross-products.
        label = lambda k: ("duty-" if k=="paired/empirical" else "clock-")+k
        series = tuple((label(k),a,b) for k,a,b in self.estimates)
        return method.Profile(self.tag,method.INSTRUMENT,series,self.count,self.count)


@lru_cache(None)
def samples(cut):
    old,_ = sealed(bank.fit.target(cut),list(bank.fit.tasks(cut)),bank.fit.sources(cut))
    extra = sealed(bank.OUTPUT,list(bank.tasks()),bank.signature())[0] if cut==80 else []
    records = {}
    for q in old+extra:
        name = q["phase"].split("|")[-1]
        if not name.startswith("base/"):
            continue
        key = (q["initial"].get("signature"),q["mask"],name.split("/")[1],q["arm"])
        if key in records:
            raise ValueError("Duplicate training price")
        records[key] = q
    return records


def overlaps(cut, n, source, plan, schema, costs, opt):
    series = support.pt.comparison_series(plan,costs.prior)
    selected = support.pt.group_kind(plan,schema)
    cuts = before(cut,series)
    potential,info = support.pt.historical_pairs(series,selected,opt["min_rows"],uniform=True)
    risks = support.risk(series,selected,plan,schema,opt,cuts)
    details = dict(cut=cut,task=n,source=source,role=selected,complete_layouts=info["blocks"],
                   incomplete=info["incomplete_reference"],outages=risks["flags"].get("retained-timeout",0),
                   adverse=risks["upper"],status=info.get("reject","accepted"))
    if not potential or risks["upper"]>0:
        if potential:
            details["status"]="unsupported-recovery"
        return details,()
    return details,potential


def matched(cut,n,tag,records,incidence,counts,settings):
    clock,work = past.training(cut)
    by = defaultdict(list)
    for k,(group,_,_) in clock.items():
        by[group].append(k)
    groups = defaultdict(list)
    for b,x,y,_ in incidence:
        groups[b].append((x,y))
    outages = 0
    prices = {}
    valid = set()
    for block,items in groups.items():
        earlier = past.FULL[int(block.split("-")[-1])]
        if earlier>cut:
            raise ValueError("Late source")
        if any(a["status"]!="complete" for a,b in items):
            if not all(a["status"]=="timeout" and b["status"]=="complete" for a,b in items):
                return None
            prices[block] = CENSOR
            outages += 1
            continue
        if not by[block] or len(by[block])!=len(items) or str(earlier) not in work[n]:
            return None
        mask = work[n][str(earlier)]
        for (x,y),k in zip(items,by[block]):
            if (x["values"]!=y["values"] or
                    not support.pt.valid_shape(x,4,settings["service_bound"]) or
                    not support.pt.valid_shape(y,1,settings["service_bound"])):
                raise ValueError("Changed pairing")
            _,one,four = clock[k]
            for (d,u),a,w in zip((*one,four),x["duration"]+y["duration"],x["write_s"]+y["write_s"]):
                if abs(d-a)+abs(u-w)>1.e-7:
                    raise ValueError("Price did not use the same clock")
        prices[block] = tuple(train.costs(records[tag,mask,k,arm] for k in by[block])
                               for arm in method.ARMS)
        valid.add(block)
    if outages!=counts["outages"] or len(valid)!=counts["complete_layouts"]:
        return None
    return paired_profile(tag,prices,valid,settings)


@lru_cache(None)
def compile_at(cut):
    if digest(Path("docs/FLEXED_V8_ROLE_SUPPORT.md"))!=LOCK:
        raise ValueError("Changed sensor support")
    templates = list(past.templates(cut).items())
    if cut==80:
        templates += [(n,template) for n,_,template,_ in bank.pool()[0].values()]
        base = bank.extended()[0]["base"]
    else:
        base = bank.fit.fit(cut)[0]["base"]
    catalogue = {x.profile.contract:x for x in base.items}
    source = past.manifest([base.observed,LOCK,digest(Path(__file__))])
    include, audit = [],[]
    for n,template in templates:
        def trial(*args,**kw):
            plan,f,s,c,o,t = args
            tag = method.binding(plan,t,o,c.goals)
            old = catalogue[tag]
            data,rows = overlaps(cut,n,template[2],plan,s,c,o)
            data.update(selected="stream",gain=None,risk=None)
            item = matched(cut,n,tag,samples(cut),rows,data,o) if rows else None
            if item is not None:
                estimate = item.profile()
                prices = method.vote(estimate,tag,o,instrument=method.INSTRUMENT)
                score = prices["scores"]["survey"]
                data.update(selected=prices["selected"],gain=score["gain_s"],risk=score["risk_delta"])
                evidence_key = past.manifest([source,old.manifest.fitted,tag,old.start,data])
                meta = prepared.Manifest(source,evidence_key,base.runtime)
                include.append(prepared.pack(old.start,meta,estimate))
            elif rows:
                data.update(status="unmatched-prices")
            audit.append(data)
            raise bank.ReachedFirstAction({})
        with patch.object(prepared,"opener",lambda *a,**kw:trial):
            bank.prefix(n,template)
    if len(audit)!=len(templates):
        raise ValueError("No initial certificate")
    sheet = prepared.snapshot(include) if include else prepared.Catalog(base.runtime,source,(),())
    return sheet,audit


def tasks():
    for cut in (80,87):
        compile_at(cut)
    for loc in measured.environment.probe.positions():
        for k in measured.environment.held():
            yield loc+("base/"+k,"shape-80")
    for job in context(87)[2]:
        yield job[:-1]+("shape-87",)


def signature():
    return past.manifest([LOCK,digest(Path(__file__)),measured.signature(),bank.signature(),
                 digest(bank.OUTPUT),digest(bank.fit.target(87)),bank.fit.sources(87)])


def evaluate(job):
    cut = int(job[-1].split("-")[-1])
    sheet = compile_at(cut)[0]
    policy = deployment.schedule(sheet)
    with past.without_opening_clock():
        if cut==80:
            with patch.object(method,"quote",policy):
                row = train.execute(job,measured.ordinal)
        else:
            row = measured.environment.nx.execute(job,train.original_charge,policy)
    return dict(row,input_history=sheet.observed)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    for cutoff in (80,87):
        for r in compile_at(cutoff)[1]:
            print(r["source"],r["role"],r["status"],r["selected"],r["gain"],flush=True)
    run(TARGET,tasks,evaluate,signature,a.workers)
