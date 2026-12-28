"""Construct yesterday's two programme libraries from earlier openings only.

The historical data builder is independent of the evaluation table builder.
The task ids in this module address archives; the live quote is never given
any benchmark identity or any fixture.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from research.flexed_v8.mobile import Costs
from research.flexed_v8.connection import SimulatedOpening
from scripts import flexed_v8_live_slots as slots, flexed_v8_integrated as source
from scripts import flexed_v8_shift_prices as shifts, flexed_v8_before_offer as prepared
from scripts.flexed_v8_entry_pace import opening
from scripts.flexed_v8_joint_protocol import study as early
from scripts.flexed_v8_mission_transfer import entry, BASE
from scripts.flexed_v8_custody_prior import observations
from scripts.flexed_v8_slot_series import digest
from scripts.flexed_v8_chronology import before
from scripts.flexed_v8_whole_training import layout,FULL,instruction,lab,method
import json

LOCK = "50cd1663e4a684b0df3f296e0f001360e67d5676b882d4cda2d99e720f94e31e"
PREFIX = lab.probe.source.PREFIX
STAGES = {80:tuple(range(81,88)),87:(83,86)}
SENSOR = method.INSTRUMENT
FEATURES = ("scalar_camera","scalar_shapes","measured_details","required_transit","stall_reserve_s")


def manifest(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


@lru_cache(None)
def runtime():
    if digest(Path("docs/FLEXED_V8_FORWARD_CATALOG.md")) != LOCK:
        raise ValueError("Different pre-opening agreement")
    files = sorted(Path("research/flexed_v8").glob("*.py"))
    files += [Path(m.__file__) for m in (source, slots, lab, lab.sim, method, prepared,
                                       prepared.guard, shifts, lab.sim.simulator)] + [Path(__file__)]
    return manifest([LOCK]+[digest(p) for p in files])


def previous(cut, n):
    if n not in STAGES[cut]:
        raise ValueError("Outside the study")
    return (n-7,early) if cut == 80 else (n,source.study)


@lru_cache(None)
def templates(cut):
    # Use the known robot and past controller experience. In particular,
    # do not call integrated.parameters, current() or mission_transfer:
    # these evaluation helpers also load the *new* first answer.
    cache = source.filled()
    cache[0] = source.trained(cut)[0]
    estimates, clocks, scalar, opts, stops = cache
    feeds = {}
    for n in STAGES[cut]:
        i, protocol = previous(cut,n)
        if i > cut:
            raise ValueError("Not a past source")
        cfg = source.study(n)
        sensor = source.controls(cfg)["inspection"]
        if getattr(sensor,"single_target",False):
            continue
        archived = protocol(i)
        if any(archived[k] != cfg[k] for k in ("instruction","execution_scope","transfer",
                   "local_photography","motion_budget","per_arm","deadline","model","effort")):
            raise ValueError("No matching historical question")
        reply = entry(i,"flexed",protocol=protocol)
        ep = BASE/archived["id"]/"flexed"
        raw = ep/"private/robot/model_calls.jsonl"
        # entry() has already verified this digest. Read only its first row.
        with raw.open() as stream:
            event = opening(json.loads(stream.readline()))
        if not event:
            raise ValueError("Historical opening missing")
        def substitute(k,arm,*,protocol):
            if k!=n or arm!="flexed":
                raise ValueError("Unexpected source of first answer")
            return reply
        with patch.object(slots,"entry",substitute):
            public,history,offer,platform = slots.sources(n,estimates,clocks)
        if public != cfg or offer is not reply:
            raise ValueError("Unregistered intent")
        prior = dict(history,scalar_bank=scalar)
        options = source.controls(cfg)
        info = observations(sensor,cut)
        menu = source.bind(cfg["instruction"],options,prior,method="flexed",measurements=info,
                           capabilities={k:opts[k] for k in FEATURES})
        before(cut,menu.history["first_streams"]["series"])
        feeds[n] = ((cfg,{"flexed":menu},reply,platform,stops,{}),
                    SimulatedOpening(event[1]),i,digest(raw))
    return feeds


@lru_cache(None)
def training(cut):
    series = None
    work = {}
    for n,(body,_,i,_) in templates(cut).items():
        config = body[1]["flexed"]
        measurements = config.history["first_streams"]["series"]
        if series is not None and measurements != series:
            raise ValueError("Inconsistent time evidence")
        series = measurements
        camera = config.settings["inspection"]
        if getattr(camera,"collective",False):
            duty = []
            for j in FULL:
                if j > cut:
                    break
                item = layout(j,instruction(camera),camera.name("S1"))
                if not item or item["status"]!="complete":
                    continue
                measured = dict(zip(PREFIX,item["readings"]))
                if len(measured)!=4 or not all(camera.valid(camera.first,x) for x in measured.values()):
                    raise ValueError("Incomplete historical readings")
                allowed = camera.released(PREFIX,measured)
                duty.append((str(j), tuple(k in allowed for k in PREFIX)))
        else:
            duty = observations(camera,cut)
        work[n] = {k:"".join("1" if v else "0" for v in flags) for k,flags in duty}
        if len(work[n])!=len(duty) or any(int(k)>cut for k in work[n]):
            raise ValueError("Duplicate or future evidence")
    clocks = {}
    for k,items in lab.policy.calibration(series).blocks:
        for j,(stream,four) in enumerate(items):
            clocks["%s.%d"%(k,j)] = k, tuple((w+z,w) for w,z in stream), (sum(four),four[0])
    if len(clocks) != {80:14,87:19}[cut]:
        raise ValueError("Missing earlier times")
    return clocks,work


@contextmanager
def without_opening_clock():
    # Let connection.remember collect the real first measurement, then
    # fail closed on any attempt by this strategy to read that value.
    from research.flexed_v8 import connection
    recording = ContextVar("flexed_recording_connection", default=False)
    original = connection.remember
    def log_measurement(*args):
        # remember() reads the attribute once to log the value just set.
        token = recording.set(True)
        try:
            return original(*args)
        finally:
            recording.reset(token)
    def write(instance, value):
        instance._catalog_seen_connection = value
    def read(instance):
        if recording.get():
            return instance._catalog_seen_connection
        raise AssertionError("This price programme may not condition on actual opening time")
    with patch.object(Costs,"opening_tls",property(read,write),create=True), \
            patch.object(connection,"remember",log_measurement):
        yield
