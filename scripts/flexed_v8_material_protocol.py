"""Frozen decision inputs. Never deserialize the evaluator or simulator world in the robot."""
from collections import Counter
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_generalization import ARM,ORDERS,path
from scripts.flexed_v8_timing_protocol import BASE,SCOPE,FORMAT,services

PRIOR=tuple(i for i in range(1,39) if i!=11)
GROUPS=(39,40,41,42)
# Same four task families and independent consecutive seeds for an
# interface-only replication. Keep the original clocks and decision rule.
RELATION_GROUPS=(43,44,45,46)
ALL_GROUPS=GROUPS+RELATION_GROUPS
CLOCK=BASE/"material-01"/"history.json"
CLOCK_HASH="a70dbe292d526a14c3c3c8f16c86d9612c3e0f041048d21ed6458b11a9e4a257"
PAIRS=CLOCK.parent/"service_pairs.json"
PAIR_HASH="8df5498926c7a6265038e38a80dd0e4b74c2d2df6305463c051ad62b8da915e1"


def history():
    return services(history=PRIOR,include_search=True)


def freeze():
    data=history()
    if CLOCK.exists():
        if read(CLOCK)!=data:
            raise ValueError("Prior decision history changed")
    else:
        CLOCK.parent.mkdir(parents=True,exist_ok=True)
        write(CLOCK,data)
    pairs=services(history=PRIOR,paired=True,include_search=True)
    if not PAIRS.exists():
        write(PAIRS,pairs)
    if read(PAIRS)!=pairs or digest(PAIRS)!=PAIR_HASH or digest(CLOCK)!=CLOCK_HASH:
        raise ValueError("Different prior exposure series")
    print(digest(CLOCK),len(data),digest(PAIRS),len(pairs))
    for field,n,rank in sorted({(v["field"],v["n"],v["rank"]) for v in data}):
        rows=[v for v in data if (v["field"],v["n"],v["rank"])==(field,n,rank)]
        print(field,n,rank,len(rows),len({r["block"] for r in rows}),
              dict(Counter(r["status"] for r in rows)),
              dict(Counter(v for r in rows for v in r["outcome"])))

# Fixed before creating any scene. Two independent local roles, one early
# stopping search, one all-readings barrier. The controller never sees n.
TEMPLATES=(36,38,37,35)
LOCAL=("仓库里这排四个货位都要盘点。请逐处对正货架拍全景，报出各有几箱。"
       "每拍完一处全景，就可以顺便拍下该处固定铭牌的近照，在本地留作备用。"
       "只有盘点结果回来确认不足三箱后，才可以把相应的近照送去判读，抄下 ASSET ID。"
       "够三箱的不要发近照，也不要读号。最后回到起点，恢复原朝向，交付逐项结果和实拍依据。")


def trial(n):
    from random import Random
    from experiments.task_attack.tasks import make_task
    compact=n in RELATION_GROUPS
    i=(RELATION_GROUPS if compact else GROUPS).index(n)
    source=read(path(TEMPLATES[i]))
    scope=source["transfer"]
    text=source["instruction"]
    if i==0:
        text=LOCAL+FORMAT
    if scope.get("mode")=="paired":
        statement,spec,_=make_task(scope["family"],[dict(identity=k,temperature=0) for k in scope["public_names"]],
                                   Random(920000+n))
        if scope["properties"]!=spec["required"]:
            raise ValueError("Wrong observation field")
        text=statement.partition(" 报告中以 object_id")[0]+FORMAT
    source=dict(source,id="row-cross%02d"%n,seed=610840+n,cohort="conditional-material-01",
                instruction=text,material_sha256=CLOCK_HASH,local_photography=i==0,
                purpose="Prospective continuation. All four schedules and layouts fixed before dispatch.",
                order=[ARM[j] for j in ORDERS[i]])
    if compact:
        source.update(cohort="ordinary-relation-01",relation_binding=True,
                      order=[ARM[j] for j in ORDERS[(i+2)%len(ORDERS)]],
                      purpose="Fresh layouts for a compact nullable relation in normal controller replies.")
    return source


def controls(cfg):
    from .flexed_v8_timing_protocol import controls as shared
    from research.flexed_v8.conditional_material import LocalCamera
    from research.flexed_v8.task_constraints import TimingScope
    if cfg!=trial(int(cfg["id"][-2:])):
        raise ValueError("Unregistered exposure authority")
    ctrl=shared(cfg)
    if cfg["local_photography"]:
        exposed=LocalCamera.load(cfg["transfer"])
        ctrl.update(inspection=exposed,timing_scope=TimingScope.issued(cfg["instruction"],exposed,**SCOPE))
    ctrl["policy"].update(material_schedule=True,guarded_departure=True)
    if cfg.get("relation_binding") is True:
        ctrl["policy"].update(relation_binding=True)
    return ctrl


def files(cfg,reg=None):
    if (digest(CLOCK)!=cfg["material_sha256"] or cfg["material_sha256"]!=CLOCK_HASH
            or reg and reg["files"][str(CLOCK)]!=CLOCK_HASH):
        raise ValueError("Refuse to reuse an altered decision history")
    if digest(PAIRS)!=PAIR_HASH or reg and reg["files"][str(PAIRS)]!=PAIR_HASH:
        raise ValueError("Altered width comparison history")
    batch=RELATION_GROUPS if cfg.get("relation_binding") else GROUPS
    return [CLOCK,PAIRS,Path(__file__),*[path(n) for n in batch]]


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("operation",choices=("freeze","prepare","check"))
    args=ap.parse_args()
    if args.operation=="freeze":
        freeze()
        return
    from scripts.flexed_v8_generalization import validate
    for n in ALL_GROUPS:
        cfg=trial(n)
        if args.operation=="prepare" and not path(n).exists():
            write(path(n),cfg)
        validate(read(path(n)))
        files(cfg)
        print(n,cfg["order"],controls(cfg)["inspection"].rule)


if __name__=="__main__":
    main()
