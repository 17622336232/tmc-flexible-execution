"""Reconsider an admissible continuation after a receipt. Offline development only.

This client works with a fixed experimental card. All plans share a graph,
a return and a single sensor. Service samples are synthetic clock pressures.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from experiments.task_attack.tasks import SCENES, make_task
from scripts.flexed_v8_language import FAMILIES, SEED as LANGUAGE_SEED
from scripts.flexed_v8_obligation_study import (Goal, Card, CONDITIONS, SECOND, Flow, POSITIONS,
    BUDGET, DEADLINE, METRICS, Price, Sample, windows, choose, train_clocks,
    calibration, calibration_price, fixtures, test_clocks, run, reserve, vehicle, library,
    serialize, weighted, check, tidy, PAGES as PRIOR)

ROOT = Path("docs/FLEXED_V8_REPLAN_")
PANELS = ("original","shifted")
POLICIES = ("frozen","pipeline","one","several","fixed_front","fixed_other","adaptive")


@dataclass(frozen=True)
class Pathway:
    plan: str
    flow: Flow = Flow(pipeline=True)

    @property
    def name(self):
        return ("".join(self.flow.pending_choices) or
                self.plan+("+"+str(self.flow.precollect) if self.flow.precollect else ""))


def after(card,plan,number):
    can = plan in ("batch","reverse") and "P" in card.dispatchable()
    return Pathway(plan,Flow(True,number if can else 0))


def allowed(card, order, flight):
    proof = reserve(card,order.plan,flight.bound,flow=order.flow)
    return bool(proof and proof.admitted)


def rated(card, choices, flight, train, scene, *, remaining=1):
    """Compute paired conditional costs on calibration devices only.

    For a single target the prior position is balanced. For a given prefix,
    only positions consistent with the already negative survey are possible.
    Full paired costs use the same prefix to the current physical survey,
    even for historical paths on which a suffix would be cheaper.
    """
    check(1<=remaining<=4 and (card.goal.target or remaining==1),"Wrong task scope")
    measured = []
    for clock in train:
        data = {k:[] for k in choices}
        for j in range(remaining,5):
            material = calibration(scene,clock.block*4+j-1)
            if card.goal.target:
                ix, = (p for p,row in enumerate(material) if row["identity"] == card.goal.target)
                material[ix],material[j-1] = material[j-1],material[ix]
            for key,v in choices.items():
                data[key].append(calibration_price(card,v.plan,flight,clock,material,flow=v.flow))
        values = {key:mean(q) for key,q in data.items()}
        measured.append(Sample(str(clock.block),str(clock.block),max(values.values()),(values,)))
    check(len({r.block for r in measured})==len(measured),"Repeated training clocks")
    groups = windows(measured,minimum=4,n=16)
    if groups:
        for h in choices:
            groups["slow-"+h] = sorted(measured,key=lambda v:-v.outcome[0][h])[:(len(measured)+3)//4]
    return groups


def choose_next(card, choices, groups, flight):
    qualified = [k for k,v in choices.items() if allowed(card,v,flight)]
    if "G" not in qualified:
        return None
    def money(m,s):
        value = s.outcome[0][m]
        return Price(value,value)
    return choose("G",qualified,groups,money,margin=.25,max_risk=0.,overhead=BUDGET)["selected"]


def fit(card, flight, train, scene):
    """Only decisions supported by prior blocks, never by evaluation observations."""
    before = perf_counter()
    active = 0.
    if card.goal.target:
        policy = ["G"]*4
        for i in (4,3,2,1):
            options = {m:Pathway("G",Flow(True,0,tuple(policy[:i-1]+[m]+policy[i:])))
                       for m in card.dispatchable()}
            groups = rated(card,options,flight,train,scene,remaining=i)
            begin = perf_counter()
            policy[i-1] = choose_next(card,options,groups,flight)
            check(policy[i-1], "Uncertified named continuation")
            active += perf_counter()-begin
        best = Pathway("G",Flow(True,0,tuple(policy)))
    else:
        options = {}
        for m in card.dispatchable():
            for width in (0,1,4):
                candidate = after(card,m,width)
                options[candidate.name] = candidate
        groups = rated(card,options,flight,train,scene)
        begin = perf_counter()
        chosen = choose_next(card,options,groups,flight)
        check(chosen, "Uncertified comparison")
        best = options[chosen]
        active = perf_counter()-begin
    expired = active>BUDGET
    if expired:
        best = Pathway("G")
    check(allowed(card,best,flight),"Plan lost joint resource margin")
    return best,dict(active_ms=1000*active,build_ms=1000*(perf_counter()-before-active),
                     expired=int(expired))


def evaluation(source,panel):
    if panel=="original":
        yield from fixtures(source)
        return
    check(panel=="shifted","Unknown pressure")
    for i in range(48):
        rows = sorted(calibration(SCENES[source.label],1000000+i),key=lambda r:r["identity"])
        text,spec,_ = make_task(source.label,rows,Random(LANGUAGE_SEED+FAMILIES.index(source.label)))
        check(text.partition(" 报告中以 object_id")[0] == source.sentence,"Changed wording")
        Random(937571+i).shuffle(rows)
        yield i,rows,spec


def policies(card, original, adapted):
    front = "batch" if "batch" in card.dispatchable() else "G"
    flipped = "reverse" if "reverse" in card.dispatchable() else front
    return dict(frozen=Pathway(original,Flow()),pipeline=Pathway(original),
                one=after(card,original,1),several=after(card,original,4),
                fixed_front=after(card,front,4),fixed_other=after(card,flipped,4),
                adaptive=adapted)


def measure(source,mode,panel,flight,card,rules,test):
    fields = dict(panel=panel,family=source.label,scene=SCENES[source.label],condition=mode)
    if card is None:
        lost = {k:0. for k in METRICS}
        lost["seconds"] = DEADLINE
        return [dict(fields,rule=m,plan="unsupported",executed=0,failed=0,**lost) for m in POLICIES],None
    distinct = tuple(dict.fromkeys(rules.values()))
    check(all(allowed(card,p,flight) for p in distinct), "Inadmissible control")
    series = {r:[] for r in distinct}
    errors = Counter()
    worst = 0.
    for i,devices,spec in evaluation(source,panel):
        for clock in test:
            for pathway in distinct:
                start = perf_counter()
                result = run(card,pathway.plan,flight,clock,devices,spec,flow=pathway.flow)
                cpu = 1000*(perf_counter()-start)
                worst = max(worst,cpu)
                errors["excess"] += int(cpu>1000*BUDGET)
                errors["budget"] += int(not result["envelopes"])
                errors["failed"] += int(not result["passed"])
                series[pathway].append((clock.block,result))
        for fault in ("once","persistent","loss"):
            p = rules["adaptive"]
            r = run(card,p.plan,flight,test[0],devices,spec,fault=fault,flow=p.flow)
            errors[fault] += int(r["passed"])
            errors[fault+"_repair"] += r["repair"]
            errors["fault_budget"] += int(not r["envelopes"])
    output = []
    for label,p in rules.items():
        rows = series[p]
        output.append(dict(fields, rule=label,plan=p.name,executed=len(rows),
                           failed=sum(not v["passed"] for _,v in rows),**weighted(rows)))
    return output,dict(fields,executed=sum(map(len,series.values())),max_ms=worst,
                         controls_per_fault=48,**errors)


def summarize(rows):
    for panel in PANELS:
        for scope in ("supported","all","equipment","campus","warehouse",*CONDITIONS):
            for method in POLICIES:
                group = [v for v in rows if v["panel"] == panel and v["rule"]==method and
                         (scope=="all" or int(v["executed"]) and scope in
                          ("supported", v["scene"],v["condition"]))]
                check(group and len(group)==len({(v["family"],v["condition"]) for v in group}),
                      "Duplicate task")
                yield dict(panel=panel,scope=scope,rule=method,cells=len(group),
                           **{k:mean(float(r[k]) for r in group) for k in METRICS})


def read(prefix,name):
    with Path(str(prefix)+name+".csv").open() as f:
        return list(csv.DictReader(f))


def build():
    before = read(PRIOR,"DECISIONS")
    observed = {(r["family"],r["condition"]):r["choice"] for r in before}
    flight = vehicle()
    train,test = train_clocks(),test_clocks()
    rows, decisions, stress = [],[],[]
    for task in sorted(library(),key=lambda s:s.label):
        for mode in CONDITIONS:
            card, moves = None, None
            if task.offer:
                scene = SCENES[task.label]
                card = Card(Goal.parse(task.offer,task.sentence),SECOND[scene],mode)
                adaptation, cost = fit(card,flight,train,scene)
                moves = policies(card,observed[task.label,mode],adaptation)
                decisions.append(dict(family=task.label,condition=mode,scene=scene,
                                 **{k:v.name for k,v in moves.items()},**cost))
            for phase in PANELS:
                chart, audit = measure(task,mode,phase,flight,card,moves,test)
                rows.extend(chart)
                if audit:
                    stress.append(audit)
    return dict(CELLS=tidy(rows),RUNTIME=tidy(stress),OFFERS=tidy(decisions),SUMMARY=tidy(summarize(rows)))


def verify(prefix=ROOT):
    base = read(PRIOR,"CELLS")
    old = {(r["family"],r["condition"]):r for r in base if r["rule"]=="experience"}
    grid = read(prefix,"CELLS")
    check(len(grid)==len({tuple(r[k] for k in ("family","condition","panel","rule")) for r in grid})
          ==24*len(CONDITIONS)*len(POLICIES)*2,"Missing cells")
    for row in grid:
        key = row["family"],row["condition"]
        check(key in old and row["rule"] in POLICIES and row["panel"] in PANELS and
              int(row["executed"]) == int(old[key]["executed"]),"Different grid")
        if row["panel"]=="original" and row["rule"]=="frozen":
            check(row["plan"] == old[key]["plan"] and all(
                abs(float(old[key][k])-float(row[k]))<2e-6 for k in METRICS),"Changed historical control")
    prior = read(prefix,"SUMMARY")
    check(len(prior)==2*9*len(POLICIES),"Incomplete report")
    for v,w in zip(summarize(grid),prior):
        check(all(abs(q-float(w[k]))<2e-6 if k in METRICS else str(q)==w[k]
                  for k,q in v.items()),"Summary mismatch")
        if v["scope"]=="supported":
            print(v["panel"],v["rule"],"%.3f s wait %.3f s prepare %.4f adopt %.4f" %
                 (v["seconds"],v["wait"],v["prepared"],v["adopted"]))
    checks,offers = read(prefix,"RUNTIME"),read(prefix,"OFFERS")
    check(len(checks)==184 and len(offers)==92,"Incomplete runtime audit")
    required = {key for key,row in old.items() if int(row["executed"])}
    actions = {(r["family"],r["condition"]):r for r in offers}
    check(required == set(actions) and
          {(r["family"],r["condition"],r["panel"]) for r in checks}
          == {k+(tag,) for k in required for tag in PANELS},"Incomplete admission or timing")
    for r in grid:
        k = (r["family"],r["condition"])
        if k in required:
            check(actions[k][r["rule"]] == r["plan"] and int(r["failed"]) == 0 and
                  float(r["passed"]) == 1. and 0<=float(r["adopted"])<=float(r["prepared"]) and
                  (r["condition"] not in ("shared","released") or float(r["prepared"])==0),
                  "Changed offer, permission or result")
        else:
            check(r["plan"]=="unsupported" and float(r["passed"])==0. and
                  float(r["seconds"])==DEADLINE,"Unobserved task counted as complete")
    for r in checks:
        count = int(r["controls_per_fault"])
        check(count == 48 and int(r["executed"])%240==0 and int(r["executed"])>=240
              and all(int(r[k])==count for k in ("once","once_repair","persistent_repair"))
              and all(int(r[k])==0 for k in ("budget","failed","fault_budget","persistent","loss",
                                              "loss_repair")), "Failure handling or coverage changed")
    print("Choices",dict(Counter(r["adaptive"] for r in offers)))
    print("Distinct executions",sum(int(r["executed"]) for r in checks),
          "failures",sum(int(r["failed"]) for r in checks))


def main():
    cli = ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--write",type=Path,help="New local prefix. Never overwrite a prior run")
    group.add_argument("--verify",action="store_true",help="Recheck deterministic paths from local records")
    opt = cli.parse_args()
    if opt.write is None and not opt.verify:
        return verify()
    t = perf_counter()
    data = build()
    for tag, rows in data.items():
        if opt.verify:
            previous = read(ROOT,tag)
            check(len(previous)==len(rows),"Changed number of records")
            for now, old in zip(rows,previous):
                check(all(old[k]==str(v) for k,v in now.items()
                      if k not in ("max_ms","active_ms","build_ms","excess")), "Recount failed")
        else:
            with Path(str(opt.write)+tag+".csv").open("x") as f:
                f.write(serialize(rows))
    verify(opt.write or ROOT)
    print("Local wall %.3fs" % (perf_counter()-t))


if __name__=="__main__":
    main()
