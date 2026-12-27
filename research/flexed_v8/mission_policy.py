"""Install the same V8 controller in an event camera and the native loop.

Only pre-task empirical samples cross the experimental boundary. A model
answer, scene state, grade or prior plan is not an input to the executor.
"""
from hashlib import sha256
import json
from math import isfinite
from .connection import History
from .repaired_reference import Reference
from .development import bind
from .phase_history import calibrated
from .paired_support import supported

ALLOWED={c.__name__:c for c in (Reference,History)}
KEYS=("scalar_camera","scalar_shapes","measured_details","required_transit","stall_reserve_s")


def dump_data(x):
    """Plain JSON with explicit tuple, keyed-table and clock value types."""
    if type(x) is tuple:
        return {"@":"tuple","data":list(map(dump_data,x))}
    if type(x) is list:
        return list(map(dump_data,x))
    if type(x) is dict:
        if "@" in x or any(type(k) is not str for k in x):
            return {"@":"items","data":[[dump_data(k),dump_data(y)] for k,y in x.items()]}
        return {k:dump_data(v) for k,v in x.items()}
    if type(x) in ALLOWED.values():
        return {"@":type(x).__name__,"data":dump_data(vars(x))}
    if x is None or type(x) in (str,int,bool) or type(x) is float and isfinite(x):
        return x
    raise ValueError("Unsupported timing value")


def load_data(x):
    if type(x) is list:
        return list(map(load_data,x))
    if type(x) is dict:
        if "@" not in x:
            return {k:load_data(v) for k,v in x.items()}
        if set(x)!={"@","data"}:
            raise ValueError("Extra data at the history boundary")
        data=load_data(x["data"])
        if x["@"]=="tuple":
            return tuple(data)
        if x["@"]=="items":
            index=dict(data)
            if len(index)!=len(data):
                raise ValueError("Duplicate timing group")
            return index
        if x["@"] in ALLOWED:
            return ALLOWED[x["@"]](**data)
        raise ValueError("No executable or unknown history types")
    return dump_data(x)


def role(settings):
    """Identify a pricing population by public camera, never task number."""
    s=settings["inspection"]
    key=(type(s).__name__,s.name("S1"),s.name("D1"),
         tuple(sorted(getattr(s,"properties",()))),getattr(s,"rule",None),
         bool(getattr(s,"single_target",False)))
    return sha256(json.dumps(key,ensure_ascii=True,sort_keys=True).encode()).hexdigest()


def install(task,method,settings,prior,frozen):
    """No episode history, no visible future and no change in authority."""
    if method not in ("original","srdrone","typefly","flexed"):
        raise ValueError("Unknown comparison")
    if method=="original":
        return bind(task,settings,prior,method=method)
    if (set(frozen)!={"base","details","capabilities","populations"} or
            set(frozen["base"])!={"series","legs","first_streams"}):
        raise ValueError("Unexpected empirical inputs")
    flags=frozen["capabilities"]
    details=frozen["details"]
    if (set(flags)!=set(KEYS) or not flags["scalar_camera"] or
            tuple(flags["scalar_shapes"])!=supported(details,4) or
            any(r["field"]!="asset_id" for rows in details.values() for r in rows)
            or len(details["detail"])!=4 or flags["stall_reserve_s"]!=121.):
        raise ValueError("Unqualified reader or movement protocol")
    opt=settings["policy"]
    if (opt.get("min_rows")!=4 or opt.get("margin")!=.25 or opt.get("compute_ms")!=40
            or not opt.get("require_write") or not opt.get("guarded_departure")
            or opt.get("width_preference") or opt.get("split_survey") or "_pending_slot" in opt):
        raise ValueError("The mission protocol has changed")
    model=calibrated(prior,frozen["base"],settings["inspection"],4,panel_only=True)
    model["scalar_bank"]=details
    profile=frozen["populations"][role(settings)]
    return bind(task,settings,model,method=method,measurements=profile,capabilities=flags)
