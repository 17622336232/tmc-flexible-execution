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
STRUCTURED_GROUPS=(47,48,49,50)
ALL_GROUPS=GROUPS+RELATION_GROUPS+STRUCTURED_GROUPS
CLOCK=BASE/"material-01"/"history.json"
CLOCK_HASH="a70dbe292d526a14c3c3c8f16c86d9612c3e0f041048d21ed6458b11a9e4a257"
WRITES=CLOCK.parent/"local_writes.json"
WRITE_HASH="0bdbc0debec8693989599f8db3e27085d2e1bd796ebec87099f7ccbcb8633d71"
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
    attached=services(history=PRIOR,include_search=True,include_writes=True)
    if [{k:v for k,v in r.items() if k!="write_s"} for r in attached]!=data:
        raise ValueError("Submission clock changed outcomes or ordering")
    if not WRITES.exists():
        write(WRITES,attached)
    if digest(WRITES)!=WRITE_HASH or read(WRITES)!=attached:
        raise ValueError("Changed paired submission clock")
    print("Prior calls with/without writes",dict(Counter(v["write_s"] is not None for v in attached)))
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
CAMPUS=("请查看校园这排四条通道，逐条拍全景，告诉我有没有车或箱子挡路。"
        "拍完每处的通道全景后，可以先到对应挂架旁拍下近照，在本地留作备用。"
        "只有全景判读回来确认该处通道畅通，才可以发送它的近照、检查并报告有没有灭火器。"
        "通道被堵的不要发近照，也不要判断那里的灭火器。最后回到起点，恢复原朝向，交付逐项结果和照片依据。")
LOCAL=("仓库里这排四个货位都要盘点。请逐处对正货架拍全景，报出各有几箱。"
       "每拍完一处全景，就可以顺便拍下该处固定铭牌的近照，在本地留作备用。"
       "只有盘点结果回来确认不足三箱后，才可以把相应的近照送去判读，抄下 ASSET ID。"
       "够三箱的不要发近照，也不要读号。最后回到起点，恢复原朝向，交付逐项结果和实拍依据。")


def trial(n):
    from random import Random
    from experiments.task_attack.tasks import make_task
    typed=n in STRUCTURED_GROUPS
    compact=n in RELATION_GROUPS
    i=(STRUCTURED_GROUPS if typed else RELATION_GROUPS if compact else GROUPS).index(n)
    # The four families, order and all layout seeds precede registration.
    # The second pair of conditions uses the same camera without any
    # change to the local-photography contract or timing estimator.
    source=read(path((36,36,37,38)[i] if typed else TEMPLATES[i]))
    if typed and i==1:
        source.update(transfer=dict(read(path(22))["transfer"],max_surveys=4),
                      instruction=CAMPUS+FORMAT)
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
    if typed:
        source.update(cohort="typed-relation-01",relation_binding=True,typed_guards=True,
                      local_photography=i<2,order=[ARM[j] for j in ORDERS[(i+1)%len(ORDERS)]],
                      purpose="Typed authority and debit for a displaced later wait. Conditions, row barrier and search.")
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
    if cfg.get("typed_guards") is True:
        ctrl["policy"].update(typed_guards=True,protect_next_wait=True,require_write=True)
    return ctrl


def history_path(cfg):
    """Only grants in the write-gated cohort carry the prior submission clock."""
    return WRITES if cfg.get("typed_guards") else CLOCK


def files(cfg,reg=None):
    if (digest(CLOCK)!=cfg["material_sha256"] or cfg["material_sha256"]!=CLOCK_HASH
            or reg and reg["files"][str(CLOCK)]!=CLOCK_HASH):
        raise ValueError("Refuse to reuse an altered decision history")
    if digest(PAIRS)!=PAIR_HASH or reg and reg["files"][str(PAIRS)]!=PAIR_HASH:
        raise ValueError("Altered width comparison history")
    batch=(STRUCTURED_GROUPS if cfg.get("typed_guards") else
           RELATION_GROUPS if cfg.get("relation_binding") else GROUPS)
    extra=[]
    if cfg.get("typed_guards"):
        if digest(WRITES)!=WRITE_HASH or reg and reg["files"][str(WRITES)]!=WRITE_HASH:
            raise ValueError("Submission history changed")
        extra.extend([WRITES,path(22),path(36),path(37),path(38)])
    return [CLOCK,PAIRS,Path(__file__),*[path(n) for n in batch],*extra]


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
