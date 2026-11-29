"""Check whether closed branches' photos can leave the search state safely."""
from itertools import product
from math import isclose
from pathlib import Path
from statistics import median
from time import perf_counter

from experiments.flexible_execution.revision_audit import digest, read, save
from research.flexible_scheduling.anytime_replan import limited_replan
from research.flexible_scheduling.cross_source_workflow import CrossSourceWorkflow
from research.flexible_scheduling.event_workflow import Mission, Query
from research.flexible_scheduling.native_joint_execution import NativePlanner
from scripts.continuing_crossworld_views import assert_snapshot

ROOT = Path("outputs/flexed-v6/mechanism/closed-source-budget-dev02")
CLOCK = Path("outputs/flexed-v6/mechanism/native-motion-prices-dev01.json")
METHODS = ("generic", "prior-quotient", "closed-source-quotient")


def make_graph(count, structure, cross_seconds, right_early):
    queries = [Query(f"root-{j}", ((0,), (0, 1), (1,), (1, 2))[j % 4]) for j in range(count)]
    if structure == "shared":
        queries.extend((Query("right-followup", (2,), tuple(((j, True),) for j in range(count))),
                        Query("left-followup", (1,), (tuple((j, False) for j in range(count)),))))
    else:
        queries.extend((Query("right-followup", (2,), (((0, True), (1, False)),)),
                        Query("left-followup", (1, 2), (((0, False),),)),
                        Query("front-followup", (0,), (((1, True),),))))
    motion = read(CLOCK)["rows"]
    angle = (0, 90, -90)
    prior = {(0, 2): .38, (2, 1): .07}
    travel = []
    for i, start in enumerate(angle):
        row = []
        for j, end in enumerate(angle):
            observed = [r["seconds"] for r in motion if (r["source"],r["target"]) == (start,end)]
            row.append(0 if i==j else round(100*(median(observed) if observed else prior[i,j])))
        travel.append(tuple(row))
    m = Mission(("front","left","right"), tuple(queries), tuple(travel), (12,12,18),
                (True,True,right_early),0,1,(0,900,1220))
    return CrossSourceWorkflow(m, round(cross_seconds*100))


def transition_equivalence(graph):
    p = NativePlanner(graph, project_closed_sources=True, calibrated_return=True)
    base = NativePlanner(graph, calibrated_return=True)
    markers, canonical, reached = {}, {}, set()
    stack = [graph.initial()]
    merges = 0
    while stack:
        state = stack.pop()
        if state in reached:
            continue
        reached.add(state)
        candidate = p.key(state)
        old = base.key(state)
        actions = []
        for action in p.options(state) if not graph.complete(state) else ():
            duration, branches = graph.successors(state, action)
            # Several different observed values can lead to the same search state.
            probabilities = {}
            for probability, child in branches:
                key = p.key(child)
                probabilities[key] = probabilities.get(key, 0)+probability
                stack.append(child)
            actions.append((action,duration,frozenset(probabilities.items())))
        signature = (graph.complete(state),frozenset(actions))
        if candidate in canonical and canonical[candidate] != signature:
            raise AssertionError("Pruning a retired observation changes the next legal dispatch or cost")
        canonical[candidate] = signature
        row = markers.setdefault(candidate,set())
        if len(row) == 1 and old not in row:
            merges += 1
        row.add(old)
    return dict(reachable=len(reached),prior_keys=len({key for values in markers.values() for key in values}),
                projected_keys=len(canonical),groups_merged_beyond_prior=merges)


def planner(graph, mode):
    return NativePlanner(graph, quotient=mode!="generic", calibrated_return=True,
                         project_closed_sources=mode=="closed-source-quotient")


def timed_trial(graph, milliseconds, method_order):
    initial = graph.initial()
    values = {}
    for mode in method_order:
        # The same inexpensive complete fallback is scored for all contenders.
        began = perf_counter()
        search = planner(graph,mode)
        initial_action = search.greedy(initial,"collect")
        first_at = perf_counter()
        deadline = began+milliseconds/1000
        action, _, proved, _ = limited_replan(search,initial,milliseconds,
                                             absolute_deadline=deadline-.0002)
        returned = perf_counter()
        late = returned>deadline or action is None
        if late:
            action = search.roll(initial,"collect"), initial_action
        values[mode] = dict(s=action[0]/100, proved=proved and not late, late=late,
                            first_in_time=first_at<=deadline, ms=(returned-began)*1000)
    return values


def main():
    reg=dict(clock=digest(CLOCK),code={path:digest(Path(path)) for path in (
        str(Path(__file__)), "research/flexible_scheduling/native_joint_execution.py",
        "research/flexible_scheduling/anytime_replan.py", "research/flexible_scheduling/event_workflow.py",
        "research/flexible_scheduling/event_policy.py","research/flexible_scheduling/cross_source_workflow.py")},
        widths=[3,5],structures=["shared","separate"],cross_s=[7,25],right_early=[True,False],
        budgets_ms=[15,60],repeats=3,scope="generated support, prices at prior public-house scale; no natural results")
    ROOT.mkdir(parents=True,exist_ok=True)
    assert_snapshot(ROOT/"registration.json",reg)
    checks = []
    for structure in reg["structures"]:
        graph = make_graph(3,structure,7,True)
        checks.append(dict(structure=structure,**transition_equivalence(graph)))
        exact = [planner(graph,mode).solve(graph.initial(),budget=10000) for mode in METHODS]
        if not all(x["proved"] and isclose(x["value_ticks"],exact[0]["value_ticks"]) for x in exact):
            raise AssertionError("Certified exact values differ")
    rows = []
    for count,structure,cross,early,budget in product(reg["widths"],reg["structures"],reg["cross_s"],
                                                     reg["right_early"],reg["budgets_ms"]):
        repeats = [timed_trial(make_graph(count,structure,cross,early),budget,METHODS[i:]+METHODS[:i])
                   for i in range(reg["repeats"])]
        rows.append(dict(width=count, structure=structure, cross_s=cross, right_early=early,
                         budget_ms=budget,repeats=repeats, median_s={
                             m:median(r[m]["s"] for r in repeats) for m in METHODS}))
    gains = {}
    for comparison in METHODS[:-1]:
        diffs = [r["median_s"][comparison]-r["median_s"][METHODS[-1]] for r in rows]
        gains[comparison] = dict(better=sum(d>1e-6 for d in diffs),
            tied=sum(abs(d)<=1e-6 for d in diffs), worse=sum(d<-1e-6 for d in diffs), maximum_gain_s=max(diffs))
    result=dict(equivalence=checks,matched_cells=len(rows),comparisons=gains,results=rows,real_sends=0)
    save(ROOT/"summary.json", result)
    print({key:value for key,value in result.items() if key!="results"})


if __name__ == "__main__":
    main()
