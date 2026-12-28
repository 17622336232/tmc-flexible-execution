"""Offline, bounded use of ordinary V8 tasks. No simulator, inference or grading.

Replay only the facts which had an actual receipt before the next decision.
Altering a question would require a new answer. Nothing here grants permission.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import claims
from research.flexed_v8.requirements import Goal, COMPARE, valid
from scripts.flexed_v8_custody_prior import FULL
from scripts.flexed_v8_language import ROOT, SLOTS, groups, PROMPT
from scripts.flexed_v8_mobile_analysis import clock_data
from scripts.flexed_v8_stage_bank import root, read, lines, layout_checks, ARM
from scripts.flexed_v8_timing_protocol import FORMAT

COHORTS = {"through73": tuple(i for i in FULL if i < 74), "74-80": tuple(range(74, 81)),
           "81-87": tuple(range(81, 88)), "95-97": (95, 96, 97)}
EXTENDED = "additional_instruction"
SITE = ("S1", "S2", "S3", "S4")
PAIR = ("D1", "D2", "D3", "D4")
START = "订单："
CSV = Path("docs/FLEXED_V8_SPAN_")


def require(test, reason):
    if not test:
        raise ValueError(reason)


@dataclass(frozen=True)
class Source:
    label: str
    sentence: str
    offer: object


def library():
    """Join the six archived text-only queries. No use of the assessor or its scores."""
    marker = ROOT / "registration.json"
    reg = read(marker)
    require(reg["groups"] == groups() and reg["order"] == list(SLOTS)
            and reg["model"] == "gpt-6.1-terra" and reg["effort"] == "medium",
            "Different language assignment")
    book = []
    for slot, domains in groups().items():
        here = ROOT / slot
        require(read(here / "start.json") == dict(registration=digest(marker))
                and read(here / "digests.json") == {p.name:digest(p) for p in here.iterdir()
                    if p.is_file() and p.name != "digests.json"}, "Changed text record")
        call, = lines(here / "model_calls.jsonl")
        send, = lines(here / "sends.jsonl")
        question = reg["inputs"][slot]
        original = question["payload"]
        require(not call.get("error") and not send["image_sha256"] and not call["image_sha256"]
                and call["model"] == send["model"] == reg["model"]
                and call["reasoning_effort"] == send["reasoning_effort"] == reg["effort"]
                and call["input"] == original
                and call["instructions_sha256"] == question["prompt"] == sha256(PROMPT.encode()).hexdigest()
                and list(call["output"]) == ["jobs"], "Wrong language input")
        answers = call["output"]["jobs"]
        require(len(answers) == len(domains) == len(original["tasks"]), "Missing reply")
        for row, job in zip(original["tasks"], answers):
            require(row["key"] == job["key"], "Language alignment")
            proposal = {k:v for k,v in job.items() if k != "key"}
            if proposal == {"unsupported":True}:
                proposal = None
            else:
                Goal.parse(proposal, row["instruction"])
            book.append(Source(domains[row["key"]], row["instruction"], proposal))
    require(len(book) == len({v.label for v in book}) == 24, "Incomplete set")
    return tuple(book)


def identifier(value):
    return (isinstance(value, str) and 0 < len(value) <= 64 and value.isascii()
            and value[0].isalnum() and all(x.isalnum() or x in "-_" for x in value))


def order_slots(text):
    result = {}
    for row in text.split("；"):
        k, mark, v = row.partition("需要")
        require(identifier(k) and k not in result and mark and v.endswith("箱")
                and v[:-1].isascii() and 0 < len(v[:-1]) < 10 and v[:-1].isdigit()
                and str(int(v[:-1])) == v[:-1], "Unbound order entry")
        result[k] = int(v[:-1])
    return result


def substitute(source, text):
    """Preserve all language except the two slots explicitly supplied by the user."""
    if source.offer is None:
        require(text == source.sentence, "Different unsupported task")
        return None
    job = dict(source.offer)
    before, mark, table = source.sentence.partition(START)
    head, sep, items = text.partition(START)
    require(mark == sep and bool(mark) == bool(job["orders"]), "Order scope")
    if job["target"] is not None:
        old = job["target"]
        require(before.count(old) == 1, "Ambiguous target")
        left, right = before.split(old)
        name = head[len(left):len(head)-len(right)]
        require(identifier(name) and left+name+right == head, "Changed scope")
        job["target"] = name
    else:
        require(before == head, "Not the same sentence")
    if mark:
        require(order_slots(table) == job["orders"], "Unresolved starting table")
        orders = order_slots(items)
        require(len(orders) == len(job["orders"]), "Different order scope")
        job["orders"] = orders
    return Goal.parse(job, text)


def identify(text, book):
    if text.endswith(FORMAT):
        text = text[:-len(FORMAT)]
    keep = []
    for source in book:
        try:
            goal = substitute(source, text)
        except ValueError:
            continue
        keep.append((source.label, "literal" if text == source.sentence else "slots", goal))
    require(len(keep) < 2, "Ambiguous language support")
    return keep[0] if keep else (EXTENDED, "additional", None)


@dataclass(frozen=True)
class Need:
    settled: bool = False
    retired: tuple = ()
    denied: tuple = ()
    clash: bool = False


def obligations(goal, rows, paired, roster=()):
    """rows contains only readings linked to accepted exposures from this trip.

    In a two-view card a failed local test can remove the other view. A
    location excluded before reading its name never supplies an invented ID.
    User-supplied numbers are never derived from the camera or the world.
    """
    if goal is None:
        return Need()
    names, admitted, excluded = {}, [], []
    for survey in SITE:
        detail = "D"+survey[1:]
        head, key = rows.get(survey, ({}, ""))
        tail, photo = rows.get(detail, ({}, ""))
        if ((survey in rows and (not key or not identifier(head.get("asset_id"))))
                or detail in rows and (not paired or not photo
                or not valid("extinguisher_present", tail.get("extinguisher_present")))):
            return Need(clash=True)
        if head:
            name = head["asset_id"]
            if (name in names.values() or (roster and name not in roster)
                    or goal.orders and name not in dict(goal.orders)):
                return Need(clash=True)
            names[survey] = name
            for f in goal.sensed:
                data, src = (tail, photo) if paired and f == "extinguisher_present" else (head, key)
                if valid(f, data.get(f)) and src:
                    admitted.append((name, f, data[f], src))
        elif paired and not goal.target and tail and any(
                f == "extinguisher_present" and type(rhs) is bool
                and not COMPARE[op](tail[f], rhs) for f,op,rhs in goal.tests):
            excluded.append(survey)
    complete = len(names)+len(excluded) == len(SITE)
    progress = goal.progress(tuple(names.values()), admitted, closed=complete)
    if progress.conflicts:
        return Need(clash=True)
    denied = set(excluded)
    if paired:
        for key, name in names.items():
            if name in progress.rejected or goal.target and name != goal.target:
                denied.add("D"+key[1:])
    if goal.target and goal.target in names.values():
        hit = next(s for s,n in names.items() if n == goal.target)
        denied.update(k for k in SITE if k != hit)
        if paired:
            denied.update(k for k in PAIR if k[1:] != hit[1:])
    if paired and not goal.target and not goal.rank:
        settled = complete and not progress.pending
    else:
        settled = progress.settled
    retired = set(rows) | denied
    # Missing fields cannot close their source. A target may have been
    # identified while its other required measurements were still absent.
    pending = dict(progress.needs)
    for survey, name in names.items():
        for field in pending.get(name, ()):
            if field == "order_count":
                return Need(clash=True)
            origin = "D"+survey[1:] if paired and field == "extinguisher_present" else survey
            retired.discard(origin)
    return Need(settled, tuple(sorted(retired)), tuple(sorted(denied-set(rows))))


def verified_images(folder, seals, job, scene):
    sources = {}
    ids = shown_ids(job["input"])
    require(len(ids) == len(set(ids)) == len(job["image_sha256"]), "Attachment count")
    for key, image in zip(ids, job["image_sha256"]):
        require(identifier(key) and key.startswith("onboard_"), "Untrusted image name")
        src = "private/robot/"+key
        row = read(folder / (src+".json"))
        require(digest(folder/(src+".json")) == seals[src+".json"]
                and digest(folder/(src+".jpg")) == row["sha256"] == image == seals[src+".jpg"]
                and row["epoch"] == scene["state_version"] and row["image_id"] == key
                and row["key"] in scene["service_poses"] and scene["dynamic"] is False
                and 0 <= row["camera_begin"] <= row["received"] <= job["dispatched_monotonic_seconds"],
                "Unproven exposure")
        sources[key] = row["key"]
    return sources


def absorb(rows, receipt, output, shown):
    """Accept each source only after the corresponding receipt. Never copy an answer."""
    if receipt.get("conflict") or receipt.get("violations"):
        return False
    for key in set(receipt["accepted"]):
        found = []
        for r in claims(output):
            image = r.get("evidence_image_id")
            if not isinstance(image,str) or shown.get(image) != key:
                continue
            col = "fixture" if key in PAIR else "reading"
            facts = r.get("facts")
            if not isinstance(facts, dict) or set(facts) != {col} or not isinstance(facts[col], dict):
                continue
            if not identifier(r.get("object_id")) or r["object_id"] not in (
                    key, facts[col].get("asset_id") if key in SITE else key):
                continue
            found.append((facts[col], image))
        if (not found or any(pair != found[0] for pair in found)
                or key in rows and rows[key][0] != found[0][0]):
            return False
        rows[key] = found[0]
    return True


def capability(scene):
    """Recognize platform cards, never a task tag, answer or hidden roster."""
    poses = set(scene["service_poses"])
    text = scene["capability"]
    paired = poses == set(SITE+PAIR+("H",))
    require(scene["dynamic"] is False and (paired or poses == set(SITE+("H",))), "Other platform")
    if paired:
        require("相同数字表示同一处" in text and "任一视角均可直接前往、拍摄和判读" in text and
                "只要有一个必要条件被实拍排除" in text, "No negative proof")
    registry = ()
    for prefix in ("本区域唯一编号集合为 ", "实物编号有 ", "现场编号范围为 "):
        if prefix in text:
            literal = text.split(prefix, 1)[1].split("，")[0].split("。")[0]
            registry = tuple(literal.split(", "))
            require(len(registry) == len(set(registry)) == 4 and all(map(identifier,registry)),
                    "Unknown coverage")
    many = any(s in text for s in ("允许逐个或一次判读至多四张已拍照片",
                "允许逐处判读或先拍几处再合问至多四张", "可以一次判读一到四张已有照片"))
    return paired, registry, many


def offered(events, start, sweep):
    """Only a logged authorization prior to dispatch, not the mere absence of a ban."""
    prior = [e for e in events if e["t"] < start]
    updates = [e for e in prior if e["event"] == "work-update"]
    if updates and updates[-1].get("on_survey") and updates[-1].get("scope") == list(sweep):
        return "explicit"
    accepted = [e for e in prior if e["event"] == "pair-delegation"]
    if (not accepted or accepted[-1].get("accepted") is not True
            or accepted[-1].get("order") != list(sweep)):
        return "no"
    if accepted[-1].get("batch"):
        return "explicit"
    if any(e["event"] == "selection" and e.get("stage") == "grouping"
           and e.get("step") == 2 and e["t"] >= accepted[-1]["t"] for e in prior):
        return "evaluated"
    return "no"


def primary(block, goal, many, events, *, paired=False):
    """First four main views in unchanged order. No readings from opposite views.

    A valid homogeneous run is a possible comparison, not a new request.
    A named target can stop at the first hit, so a full scan isn't presumed.
    """
    if not goal or goal.target or not many or not block or not block[0]["empty"]:
        return {}
    # A different initial observation might disprove a conjunct first.
    # Such a run may only be compared conditional on the original direction.
    reversible = paired and any(f == "extinguisher_present" for f,_,_ in goal.tests)
    first = block[0]
    width = len(first["keys"])
    if width not in (1,4):
        return {}
    chunk = block[:4//width]
    sweep = tuple(k for row in chunk for k in row["keys"])
    if (len(sweep) != 4 or set(sweep) != set(SITE)
            or any(len(row["keys"]) != width or not row["clean"]
                   or row["role"] != first["role"] for row in chunk)
            or any(e["event"] in ("pair-handback","handback","work-revoked")
                   and first["begin"] < e["t"] <= chunk[-1]["end"] for e in events)):
        return {}
    grant = offered(events, first["begin"], sweep)
    if any(e["event"] == "work-update" and first["begin"] < e["t"] < chunk[-1]["begin"]
           and not e.get("on_survey") for e in events):
        grant = "no"
    return dict(shape="serial" if width == 1 else "group", sequence=sweep,
                role=first["role"], grant=grant, net=sum(r["wait"] for r in chunk),
                fixed_first_only=reversible,
                exposures=tuple(img for r in chunk for img in r["images"]),
                answers=tuple(v for r in chunk for v in r["answers"]))


def series(rows):
    """Pair clocks on earlier fully returned layouts only. Never split a group."""
    for r in rows:
        r["earlier_pairs"] = 0
        window = r["primary"]
        if not window or window["shape"] != "serial":
            continue
        series_by_shape = {"group":{},"serial":{}}
        for old in rows:
            other = old["primary"]
            if (old["n"] == r["n"] or old["end"] >= r["begin"] or not other
                    or old["family"] != r["family"] or other["role"] != window["role"]
                    or other["sequence"] != window["sequence"]):
                continue
            values = series_by_shape[other["shape"]].setdefault(old["n"], [])
            values.append(other["answers"])
        together, alone = series_by_shape.values()
        r["earlier_pairs"] = sum(all(v == together[k][0] for v in together[k]+alone[k])
                                 for k in together.keys() & alone.keys())


def examine(folder, text, goal):
    from scripts.flexed_v8_stage_bank import input_scope
    src = folder / "private/robot"
    calls = lines(src/"model_calls.jsonl")
    sends = lines(src/"sends.jsonl")
    events = lines(src/"scheduler.jsonl")
    jobs, motions, active = clock_data(folder)
    require(len(sends) == len(jobs) == len(calls) > 0 and active is None, "No complete clock")
    seals = read(folder/"digests.json")
    scene = calls[0]["input"]["scene_conditions"]
    require(calls[0]["input"]["authorized_task"] == text, "Different task")
    pair, registry, many = capability(scene) if goal else (False, (), False)
    receipts = {e["call"]:e for e in events if e["event"] == "receipt"}
    require(len(receipts) == sum(e["event"] == "receipt" for e in events), "Ambiguous receipt")
    stats = Counter(trips=1, sends=len(calls), typed=int(goal is not None))
    ledger, ready, state = {}, False, Need()
    block, end, failure = [], 0, False
    for idx, (job, send, (t, u, _, index)) in enumerate(zip(calls,sends,jobs),1):
        data = job["input"]
        require(idx == index == send["reservation"] and send["image_sha256"] == job["image_sha256"]
                and job["model"] == send["model"] == "gpt-6.1-terra"
                and job["reasoning_effort"] == send["reasoning_effort"] == "medium"
                and isfinite(send["wall"]) and 0 < t < u and (idx == 1 or t >= end)
                and data.get("authorized_task", text) == text and data.get("scene_conditions",scene) == scene,
                "Broken call chronology")
        sources = verified_images(folder, seals, job, scene)
        questions = data.get("question_photos") or []
        views = tuple(q["view"] for q in questions)
        if views:
            require(len(views) == len(set(views)) == len(sources) and
                    all(sources.get(q["image_id"]) == q["view"] for q in questions), "Wrong views")
        wait = u-t-sum(max(0, min(u,b)-max(t,a)) for a,b,_,_ in motions)
        require(isfinite(wait) and wait >= -1e-6, "Invalid waiting interval")
        wait = max(wait,0.)
        independent = input_scope(data) == "instrument" and bool(views)
        # Available before dispatch. No current answer can justify skipping itself.
        if views:
            stats["asks"] += 1
            stats["photos"] += len(views)
            stats["isolated"] += int(independent)
            stats["mixed"] += int(not independent)
            if goal and not failure:
                stats["mapped_asks"] += 1
                stats["mapped_isolated"] += int(independent)
                retired = set(views) & set(state.retired)
                stats["retired_views"] += len(retired)
                stats["unneeded_asks"] += int(independent and len(retired) == len(views))
                stats["mixed_groups"] += int(0 < len(retired) < len(views))
        # Descriptive facts after the response. They never enter the prior test.
        answer = job.get("output") or {}
        if (ready and not views and (answer.get("action") or {}).get("type") == "submit"
                and not answer.get("records")):
            stats["submit_only"] += 1
            stats["submit_net_s"] += wait
            stats["submit_settled"] += int(state.settled and not failure)
        stats["errors"] += int(bool(job.get("error")))
        receipt = receipts.get(idx)
        empty = not ledger and not data.get("records")
        end = u
        if receipt is None:
            require(job.get("error"), "Unreceipted answer")
            failure, ready = True, False
        else:
            require(u-1e-6 <= receipt["t"] and set(receipt["source_ids"]) == set(sources),
                    "Receipt origin")
            end = max(u,receipt["t"])
            ready = bool(receipt["accepted"] and not receipt["remaining"] and
                         not receipt["violations"] and not receipt["conflict"])
            if goal and not failure:
                if not absorb(ledger, receipt, answer, sources):
                    failure = True
                else:
                    state = obligations(goal, ledger, pair, registry)
                    failure = state.clash
        if idx > 1 and goal:
            clean = (bool(views) and not failure and bool(receipt)
                     and set(views) == set(receipt["accepted"]) and not job.get("error")
                     and set(answer) == {"records"} and all(q.get("field") == "reading" for q in questions))
            answers = [ledger[k][0] for k in views] if clean else []
            block.append(dict(keys=views, empty=empty, clean=clean, begin=t, end=end, wait=wait,
                              role=(job["instructions_sha256"], input_scope(data)), answers=answers,
                              images=tuple(job["image_sha256"][shown_ids(data).index(q["image_id"])]
                                           for q in questions)))
    primary_run = primary(block, goal, many, events, paired=pair) if goal else {}
    stats["typed_closure"] += int(goal is not None and not failure and state.settled)
    stats["unresolved"] += int(goal is not None and (failure or not state.settled))
    if goal and not failure:
        if not goal.target and pair:
            stats["other_view_excluded"] += len(state.denied)
            stats["excluded_photographed"] += len(set(state.denied).intersection(
                k for _,_,act,k in motions if act == "photo"))
        stats["named_found"] += int(goal.target is not None and state.settled)
    start = sends[0]["wall"]
    requested = tuple(q["view"] for q in calls[1]["input"].get("question_photos", ())) if len(calls)>1 else ()
    return dict(stats=stats, primary=primary_run, requested=requested, begin=start,
                end=max(start+end-jobs[0][0], sends[-1]["wall"]+end-jobs[-1][0]))


def peers(entry, rows):
    """A diagnostic after all decisions. It cannot supply a missing answer or clock."""
    snapshot = entry["primary"]
    matches = [v["primary"] for v in rows if v["n"] == entry["n"] and v["arm"] != entry["arm"]
               and v["primary"] and v["primary"]["shape"] == "group"
               and v["primary"]["sequence"] == snapshot["sequence"]
               and v["primary"]["role"][0] == snapshot["role"][0]]
    def four(arm):
        return int(any(v["n"] == entry["n"] and v["arm"] == arm and entry["arm"] != arm
                       and v["requested"] == snapshot["sequence"] for v in rows))
    return dict(group_peer=int(bool(matches)), srdrone_asked=four("srdrone"), typefly_asked=four("typefly"),
                both_papers=int(all(any(v["n"] == entry["n"] and v["arm"] == paper
                                        and v["primary"] in matches for v in rows)
                                     for paper in ("typefly", "srdrone"))),
                same_role=int(any(m["role"] == snapshot["role"] for m in matches)),
                same_answers=int(any(m["answers"] == snapshot["answers"] for m in matches)),
                same_photos=int(any(m["exposures"] == snapshot["exposures"] for m in matches)))


def census():
    book = library()
    labels = sorted(s.label for s in book) + [EXTENDED]
    cover = {k:Counter() for k in labels}
    records = []
    require(tuple(i for ns in COHORTS.values() for i in ns) == tuple(FULL)+(95,96,97), "Scope")
    for phase, indexes in COHORTS.items():
        for n in indexes:
            directory = root(n)
            cfg = read(directory / "registration.json")["config"]
            layout_checks(directory, cfg)
            text = cfg["instruction"]
            name, style, goal = identify(text, book)
            cover[name]["layouts"] += 1
            cover[name][style] += 1
            for arm in ARM:
                entry = examine(directory/arm, text, goal)
                records.append(dict(n=n, phase=phase, arm=arm, family=name, **entry))
    series(records)
    for r in records:
        block, stats = r["primary"], r["stats"]
        if block:
            stats[block["shape"]] += 1
            if block["shape"] == "serial":
                stats.update(peers(r,records))
                stats["fixed_first_only"] += int(block["fixed_first_only"])
                stats["serial_net_s"] += block["net"]
                stats[block["grant"]] += 1
                stats["instrument_series"] += int(block["role"][1] == "instrument")
                stats["prior_pairs_ge4"] += int(r["earlier_pairs"] >= 4)
                stats["explicit_and_ge4"] += int(r["earlier_pairs"] >= 4 and block["grant"] == "explicit")
    return book, cover, records


FIELDS = ("trips sends errors submit_only submit_settled submit_net_s typed typed_closure unresolved "
          "named_found other_view_excluded excluded_photographed asks photos isolated mixed "
          "mapped_asks mapped_isolated retired_views unneeded_asks mixed_groups group serial "
          "fixed_first_only instrument_series explicit evaluated no prior_pairs_ge4 explicit_and_ge4 "
          "serial_net_s group_peer srdrone_asked "
          "typefly_asked both_papers "
          "same_role same_answers same_photos").split()


def summarize(rows):
    data = Counter()
    for row in rows:
        data.update(row["stats"])
    return {k:round(data[k],6) for k in FIELDS}


def final_metrics(records):
    """Isolated, after the census. Join only historical endpoint totals, never feed them back."""
    output = []
    for r in records:
        folder = root(r["n"]) / r["arm"]
        require(digest(folder/"grade.json") == read(folder/"digests.json")["grade.json"],
                "Changed grade")
        grade = read(folder/"grade.json")
        capped = grade["elapsed_s"] if grade["strict"] else 720
        require(grade["method"] == r["arm"] and grade["restricted_s"] == capped
                and grade["sends"] == r["stats"]["sends"] and type(grade["strict"]) is bool
                and 0 < capped <= 720 and 0 <= grade["wait_s"] <= grade["elapsed_s"]+1e-6,
                "Changed terminal metric")
        output.append(dict(phase=r["phase"], family=r["family"], arm=r["arm"], trips=1,
                           passed=int(grade["strict"]), seconds=capped, wait=grade["wait_s"],
                           error_failed=int(not grade["strict"] and bool(r["stats"]["errors"])),
                           calls=grade["sends"], closed_failed=int(not grade["strict"]
                           and r["stats"]["typed_closure"])))
    results = []
    for name in sorted({r["family"] for r in records}):
        for arm in ARM:
            rows = [r for r in output if r["family"] == name and r["arm"] == arm]
            results.append(dict(family=name, arm=arm, **{k:round(sum(v[k] for v in rows),6)
                for k in ("trips","passed","seconds","wait","calls","closed_failed","error_failed")}))
    return results


def tables(book, cover, records):
    enabled = {s.label:int(bool(s.offer)) for s in book}
    coverage = []
    by_task = []
    phases = []
    for name, counts in cover.items():
        coverage.append(dict(family=name, proposal=enabled.get(name,0),
                             **{k:counts[k] for k in ("layouts","literal","slots","additional")}))
        for arm in ARM:
            rows = [r for r in records if r["family"] == name and r["arm"] == arm]
            by_task.append(dict(family=name, arm=arm, **summarize(rows)))
    for phase in COHORTS:
        for arm in ARM:
            rows = [r for r in records if r["phase"] == phase and r["arm"] == arm]
            phases.append(dict(phase=phase, arm=arm, **summarize(rows)))
    return dict(COVERAGE=coverage, TASKS=by_task, PHASES=phases, ENDPOINTS=final_metrics(records))


def serialize(table):
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return buf.getvalue()


def public():
    """Check the public marginals and show the effect of the sampling weights."""
    data = {}
    for tag in ("COVERAGE","TASKS","PHASES","ENDPOINTS"):
        with Path(str(CSV)+tag+".csv").open() as f:
            data[tag] = [{k:v if k in ("family","phase","arm") else float(v)
                          for k,v in r.items()} for r in csv.DictReader(f)]
    cover = {r["family"]:r["layouts"] for r in data["COVERAGE"]}
    require(len(cover) == len(data["COVERAGE"]) == 25 and sum(cover.values()) == 86
            and all(x["literal"]+x["slots"]+x["additional"] == x["layouts"]
                    for x in data["COVERAGE"]), "Bad layout totals")
    views = {k:v for k,v in cover.items() if v}
    for tag, key, scope in (("TASKS","family",cover), ("ENDPOINTS","family",views),
                            ("PHASES","phase",{k:len(v) for k,v in COHORTS.items()})):
        pairs = {(x[key],x["arm"]) for x in data[tag]}
        require(len(pairs) == len(data[tag]) == len(ARM)*len(scope)
                and all(x["arm"] in ARM and scope[x[key]] == x["trips"] for x in data[tag]),
                "Changed denominator")
    totals = {}
    labels = sorted(set(views)-{EXTENDED})
    for method in ARM:
        tasks = {r["family"]:r for r in data["TASKS"] if r["arm"] == method}
        phases = [r for r in data["PHASES"] if r["arm"] == method]
        for key in FIELDS:
            require(abs(sum(v[key] for v in tasks.values())-sum(r[key] for r in phases)) < 2e-5,
                    "Changed numerator "+key)
        for v in list(tasks.values())+phases:
            require(v["typed"] == v["typed_closure"]+v["unresolved"] and
                    v["asks"] == v["isolated"]+v["mixed"] and
                    v["serial"] == v["explicit"]+v["evaluated"]+v["no"] and
                    v["same_photos"] <= v["group_peer"] <= v["serial"] and
                    v["mapped_isolated"] <= v["mapped_asks"] <= v["asks"] and
                    v["prior_pairs_ge4"] >= v["explicit_and_ge4"], "Impossible evidence counts")
        e = [r for r in data["ENDPOINTS"] if r["arm"] == method and r["family"] != EXTENDED]
        for r in e:
            n = r["trips"]
            require(0 <= r["passed"] <= n and r["seconds"] <= n*720
                    and 0 <= r["error_failed"] <= n-r["passed"]
                    and (n-r["passed"])*720 <= r["seconds"]
                    and tasks[r["family"]]["sends"] == r["calls"], "Changed endpoint")
        for drop in [None]+labels:
            rows = [r for r in e if r["family"] != drop]
            for mode in ("layout","family"):
                own = [1. if mode == "layout" else 1./r["trips"] for r in rows]
                denominator = sum(w*r["trips"] for r,w in zip(rows,own))
                totals[method,mode,drop] = {key:sum(w*r[key] for r,w in zip(rows,own))/denominator
                                            for key in ("passed","seconds","calls","wait")}
    return data, totals


def show():
    data, totals = public()
    cases = [x for x in data["COVERAGE"] if x["family"] != EXTENDED and x["layouts"]]
    print("Historical ordinary layouts",int(sum(x["layouts"] for x in cases)),"families",len(cases))
    for mode in ("layout","family"):
        for arm in ARM:
            q = totals[arm,mode,None]
            print("%s %s %.2f%% %.2fs wait %.2fs calls %.2f" % (
                mode,arm,100*q["passed"],q["seconds"],q["wait"],q["calls"]))
        for arm in ARM[:-1]:
            diffs = [totals["flexed",mode,x["family"]]["seconds"]-totals[arm,mode,x["family"]]["seconds"]
                     for x in cases]
            print("Drop one family, FlexED minus %s  [%.2f, %.2f] s" % (arm,min(diffs),max(diffs)))


def main():
    cli = ArgumentParser(description=__doc__)
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument("--write-aggregates", action="store_true", help="Create new aggregates only")
    flags.add_argument("--public", action="store_true", help="Check published totals only")
    options = cli.parse_args()
    if options.public:
        return show()
    book, coverage, rows = census()
    panels = tables(book, coverage, rows)
    for tag, table in panels.items():
        path = Path(str(CSV)+tag+".csv")
        expected = serialize(table)
        if options.write_aggregates:
            with path.open("x") as f:
                f.write(expected)
        else:
            require(path.read_text() == expected, "Recount differs for "+tag)
    show()


if __name__ == "__main__":
    main()
