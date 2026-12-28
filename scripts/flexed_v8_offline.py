"""Verify public V8 summaries without a simulator, service, raw answers or network.

Run python -m scripts.flexed_v8_offline at the repository root.
--private-census additionally checks the local source of aggregate coverage.
This CLI never starts a trial. Public verification checks consistency, not
independent reproduction of the private photographs or model recordings.
"""
import argparse
import csv
import math
from collections import defaultdict
from statistics import mean
from scripts import flexed_v8_cross_version as cross
from scripts import flexed_v8_offline_panel as panel

METHODS = ("flexed", "srdrone", "typefly", "survey", "stream")
DESIGN = {"all": {81:75, 82:80, 83:80, 84:80, 85:20, 86:80, 87:75},
          "same-role": {83:32, 85:4, 86:32}}
LABEL = {0:"七类等权", 81:"库存最多", 82:"通道挂架", 83:"库存不足", 84:"指定目标",
         85:"设备裂纹", 86:"通道消防", 87:"库存最少"}
FIELDS = ("box_count", "blocked", "cracked", "reading")


def table(stem, folder=cross.BASE):
    with (folder / ("FLEXED_V8_" + stem + ".csv")).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Missing or duplicate field in " + stem)
        rows = list(reader)
    if not rows or any(None in r or None in r.values() for r in rows):
        raise ValueError("Truncated table " + stem)
    return rows


def checked(rows, key, expected):
    data = {key(r):r for r in rows}
    if len(rows) != len(data) or set(data) != set(expected):
        raise ValueError("Missing, unexpected or duplicate comparison")
    return data


def equal(x, y):
    a, b = float(x), float(y)
    if not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > .000002:
        raise ValueError("Non-conserved metric %r vs %r" % (x, y))


def totals(rows, arms):
    keys = [(label, task, a) for label, design in DESIGN.items()
            for task in (0, *design) for a in arms]
    data = checked(rows, lambda r:(r["scope"], int(r["task"]), r["arm"]), keys)
    for (scope, n, a), row in data.items():
        design = DESIGN[scope]
        count = design[n] if n else sum(design.values())
        if (int(row["rows"]) != count or not 0 <= int(row["success"]) <= count or
                not 0 <= int(row["grouped"]) <= count or not 0 <= float(row["total_s"]) <= 720
                or not 0 <= float(row["wait"]) <= float(row["total_s"])
                or not 0 <= float(row["calls"]) <= 14):
            raise ValueError("Invalid support or exposure")
        ref = data[scope, n, a if a == "ideal" else "flexed"]
        equal(row["saving"], float(row["total_s"])-float(ref["total_s"]))
        if not n:
            parts = [data[scope,t,a] for t in design]
            for k in ("rows","success","grouped","price_limit"):
                equal(row[k], sum(int(s[k]) for s in parts))
            for k in ("total_s","wait","calls","travel","photos","algorithm_ms","used","timely","P","G"):
                if row[k] or any(s[k] for s in parts):
                    equal(row[k], mean(float(s[k]) for s in parts))
    return data


def comparison(limited, ordinary, peers):
    base = totals(ordinary, METHODS)
    role = totals(limited, (*METHODS, "ideal"))
    for (scope, task, arm), row in base.items():
        match = role[scope, task, "ideal" if arm == "flexed" else arm]
        for k in ("total_s", "rows", "success", "calls", "grouped", "wait", "travel", "photos"):
            equal(row[k], match[k])
    reference = ("srdrone", "typefly")
    changed = checked(peers, lambda r:(int(r["task"]), r["peer"]),
                      [(n,a) for n in LABEL for a in reference])
    for (n,a), row in changed.items():
        cost = float(row["return_s"])
        equal(row["rows"], role["all", n, a]["rows"])
        equal(row["standard_s"], role["all", n, a]["total_s"])
        equal(row["order_gain"], float(row["standard_s"])-cost)
        if not (0 <= int(row["replaceable"]) <= int(row["rows"]) and
                0 <= int(row["success"]) <= int(row["rows"]) and
                0 <= float(row["lead_bound_s"]) <= cost <= 720):
            raise ValueError("Invalid return order")
        for arm, key in (("flexed","less_role_s"), ("ideal","less_ideal_s")):
            equal(row[key], cost-float(role["all",n,arm]["total_s"]))
        if not n:
            parts = [changed[t,a] for t in DESIGN["all"]]
            for k in ("rows","replaceable","success"):
                equal(row[k], sum(int(v[k]) for v in parts))
            for k in ("return_s","lead_bound_s","order_gain"):
                equal(row[k], mean(float(v[k]) for v in parts))
    return role, changed


def split_evidence(rows):
    readings = checked(rows, lambda r:int(r["number"]), range(1,49))
    panels = defaultdict(list)
    for r in readings.values():
        if r["field"] not in ("blocked","cracked") or r["status"] not in ("complete","timeout"):
            raise ValueError("Invalid fixed-photo record")
        panels[r["field"],int(r["position"])].append(r)
    ready = defaultdict(set)
    if len(panels) != 8:
        raise ValueError("Changed panel count")
    for (field,n), values in panels.items():
        if sorted(int(v["width"]) for v in values) != [1,1,1,1,3,4]:
            raise ValueError("Unmatched recording")
        if all(v["status"] == "complete" and v["clock"] == "True"
               for v in values if int(v["width"]) != 3):
            ready[field].add(n)
    return ready


def census(photos):
    # The full 48-call study, including its failures, remains closed.
    from scripts import flexed_v8_integrated as src
    from scripts.flexed_v8_custody_prior import FULL
    from research.flexed_v8 import panel_timing as pt
    from scripts import flexed_v8_split_closeout as close
    log = close.archived()
    if (log["approved"] or len(log["missing"]) != 6 or
            close.verify_revision(close.read(close.ROOT/"registration.json"),
                                  close.read(close.GATE/"start.json"))[0] != 135):
        raise ValueError("Changed historical study")
    for cut in (80,87):
        history = src.trained(cut)[0]["first_streams"]["series"]
        for field in FIELDS:
            _, info = pt.historical_pairs(history, field, 4, uniform=True)
            def finished(entries):
                return any(pt.typed(d) and d["status"] == "complete" for d in entries)
            layouts = {FULL[int(p["block"].split("-")[-1])] for p in history if
                       p["field"] == field and finished(p["each"]) and finished(p["together"])}
            if len(layouts) != info["blocks"] or any(n > cut for n in layouts):
                raise ValueError("Stale pair count")
            # This is a bound only, after the later calibration. Never a vote.
            extra = photos.get(field, set()) if cut == 87 else set()
            yield dict(cut=cut, field=field, grouped=info["grouped_blocks"],
                       unmatched=info["unpaired"], incomplete_reference=info["incomplete_reference"],
                       pairs=len(layouts), fixed_photo_pairs=len(extra),
                       overlap=len(layouts & extra), hypothetical_union=len(layouts | extra))


def waiting_bounds(cells, folder=cross.BASE):
    from hashlib import sha256
    fingerprint = "012fc0c187711c5550ac7128f4a2e282f9c34a5dc3115ef074088f634ae35c4e"
    if sha256((folder/"FLEXED_V8_VISIBLE_PAIRED.csv").read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=fingerprint:
        raise ValueError("Different waiting controls")
    cols = ("flexed","necessary","forward-first")
    other = table("VISIBLE_PAIRED",folder)
    summary = checked(table("VISIBLE_RESULTS",folder), lambda r:(int(r["task"]),r["arm"]),
                      [(n,m) for n in LABEL for m in cols])
    if len(other)!=len(cells):
        raise ValueError("Truncated waiting comparisons")
    joint=[]
    for r,s in zip(cells,other):
        if any(r[k]!=int(s[k]) for k in ("task","case","clock")):
            raise ValueError("Unmatched waiting programs")
        row = dict(r)
        for m in cols[1:]:
            ok = int(s[m+"_success"])
            t = float(s[m+"_cost"])
            if ok not in (0,1) or not 0 <= t <= 720 or (not ok and t != 720):
                raise ValueError("Uncharged failure")
            row[m+"_cost"], row[m+"_passed"]=t,ok
        joint.append(row)
    output=[]
    for n in LABEL:
        group = [x for x in joint if n in (0,x["task"])]
        for m in cols:
            r=summary[n,m]
            equal(len(group),r["rows"])
            equal(sum(x[m+"_passed"] for x in group),r["complete"])
            equal(r["rows"],r["same_opening"])
            equal(panel.metric(group,m),r["total_s"])
        best = panel.weighted(group,lambda r:min(r[m+"_cost"] for m in cols))
        class_bound = mean(min(float(summary[t,m]["total_s"]) for m in cols)
                           for t in DESIGN["all"] if n in (0,t))
        output.append(dict(task=n,after_task_type=class_bound,after_every_condition=best,
                           return_sr=panel.metric(group,"return_sr")))
    return output


def check_diagnostics(cells,folder):
    summary = checked(table("TRIP_LIMITS",folder), lambda r:(int(r["task"]),int(r["omitted_clock"])),
                      [(n,k) for n in LABEL for k in range(4)])
    for (n,k),v in summary.items():
        kept = [r for r in cells if n in (0,r["task"]) and r["clock"]!=k]
        equal(v["rows"],len(kept))
        for m in ("flexed","srdrone","typefly","return_sr","return_tf"):
            equal(panel.metric(kept,m),v[m])
        if not 0 <= float(v["optimistic"]) <= float(v["interleaved"]) <= float(v["late"]):
            raise ValueError("Inconsistent diagnostic bounds")
        if not n:
            for col in ("late","interleaved","optimistic","upper_fixed"):
                equal(v[col],mean(float(summary[t,k][col]) for t in DESIGN["all"]))
    for name,count in (("VISIBLE_TIME",980),("PROJECTED_TIME",24)):
        log = table(name,folder)
        if sum(int(v["new"]) for v in log)!=count or any(int(v["requests"]) for v in log):
            raise ValueError("Altered offline accounting")
    for r in table("VISIBLE_AUDIT",folder):
        if int(r["repeated"])<1 or int(r["vary"]) or int(r["applicable"])<1:
            raise ValueError("Ambiguous visible choice")
    return waiting_bounds(cells,folder)


def verify(folder=cross.BASE, private=False):
    get = lambda s:table(s, folder)
    cross.export(folder, verify=True)
    real = get("OFFLINE_STAGES")
    if (sum(int(r["positions"]) for r in real), sum(int(r["attempts"]) for r in real)) != (68,341):
        raise ValueError("Historical sample changed")
    role, changed = comparison(get("ROLE_RESULTS"),get("ORDINAL_RESULTS"),get("PEER_ORDER"))
    reports = [get(k) for k in ("ROLE_WALL","ORDINAL_WALL","PEER_TIME")]
    for records, count in zip(reports, (650,1670,560)):
        if (any(int(r["requests"]) for r in records)
                or sum(int(r["new"]) for r in records) != count):
            raise ValueError("Changed work or additional service request")
    cover = get("OFFLINE_COVERAGE")
    coverage = checked(cover, lambda r:(int(r["cut"]), r["field"]),
                       [(c, f) for c in (80,87) for f in FIELDS])
    fixed = split_evidence(get("SPLIT_READS"))
    for (cut, field), r in coverage.items():
        n = len(fixed.get(field,set())) if cut == 87 else 0
        equal(r["fixed_photo_pairs"],n)
        equal(r["hypothetical_union"],int(r["pairs"])+n-int(r["overlap"]))
        if not 0 <= int(r["overlap"]) <= min(n,int(r["pairs"])):
            raise ValueError("Unsupported pooled coverage")
    for r in get("ROLE_ADMISSION"):
        cover_row = coverage[int(r["cut"]),r["role"]]
        equal(r["complete_layouts"],cover_row["pairs"])
        if r["selected"] == "survey" and (int(r["complete_layouts"]) < 4 or
                float(r["adverse"]) > 0 or float(r["gain"]) <= .25 or float(r["risk"]) > 0):
            raise ValueError("Unsupported history-based switch")
    if private and cover != [{k:str(v) for k,v in d.items()} for d in census(fixed)]:
        raise ValueError("Local source census changed")
    cells = panel.read_panel(folder)
    panel.verify_panel(cells,role,changed)
    panel.public_tables(cells,source=folder)
    check_diagnostics(cells,folder)
    return real, role, changed


def show(real, role, changed):
    print("旧 GPT 完整任务分版列示，严格通过数及失败计 720 秒的均时")
    for _, version, _, _ in cross.VERSIONS:
        print(version, "  ".join("%s %s/%s %.2fs" % (r["arm"],r["passed"],r["positions"],
              float(r["mean_cap"])) for r in real if r["version"] == version))
    print("离线模拟，秒。最后两列为给对手相同回程机会的额外对照")
    print("任务      FlexED  SRDrone  TypeFly  SR+回程  TF+回程")
    for n, name in LABEL.items():
        values = [role["all",n,a]["total_s"] for a in METHODS[:3]]
        values += [changed[n,a]["return_s"] for a in METHODS[1:3]]
        print(name," ".join("%7.2f" % float(x) for x in values))
    for arm in ("flexed","ideal"):
        values = lambda n:float(role["all",n,arm]["total_s"])
        wins = sum(all(values(n) < float(role["all",n,a]["total_s"]) for a in METHODS[1:3])
                   for n in DESIGN["all"])
        print("同字段历史" if arm == "flexed" else "理想计时", "%.2fs" % values(0),
              "同时快过两种原适配 %d/7" % wins)
    print("核对公开汇总通过。490 个条件不是 490 次独立的 GPT 实验。")


def sensitivity(chance):
    rows = panel.read_panel()
    print("若每次派发均有 %.3f%% 的独立致命中断风险，失败按 720 秒计。" % (100*chance))
    print("假设推算，非历史中断率。各方法的完成率与受限均时如下。")
    for m in ("flexed","srdrone","typefly","return_sr","return_tf"):
        success, cap = panel.pressure(rows,m,chance)
        print("%-10s %6.2f%%  %6.2fs" % (m,success*100,cap))
    best = next(panel.upper(rows,"flexed"))
    print("仅切换现有获准程序的事后最快均值 %.2fs，上限诊断未参与控制。" %
          best["hindsight_condition_s"])
    other = waiting_bounds(rows)[0]
    print("当前策略与两个等待对照中，事后按类挑最快 %.2fs，逐条件挑最快 %.2fs。" %
          (other["after_task_type"],other["after_every_condition"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-census", action="store_true")
    parser.add_argument("--risk-percent", type=float, default=.1,
                        help="Hypothetical fatal risk per request, in percent (0..100)")
    args = parser.parse_args()
    if not 0 <= args.risk_percent <= 100:
        parser.error("risk-percent must be between 0 and 100")
    show(*verify(private=args.private_census))
    sensitivity(args.risk_percent/100.)
