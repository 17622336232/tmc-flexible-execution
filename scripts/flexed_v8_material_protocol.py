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
SHARED_GROUPS=(51,52,53,54)
# Only the receiver is amended. Retain unused sealed manifests and reuse
# the exact same instructions, seeds, sequence, budget and hardware limits.
CONTINUATIONS={55:(52,"b2f829224efb4f4c4fdaec97c1fb5a56fcc9f66157ea5d0776c79adde5de1f00"),
               56:(53,"7191a4b27a6c2214524e638c707f168b268e5bf1b98d9f8192dfc0d8432c3fde"),
               57:(54,"5a26b098d425770817e536fcebff805cbffa801691e0afc7e5b7e19ed75ee217")}
EXECUTED_SHARED=(51,*CONTINUATIONS)
RECEIPT_GROUPS=(58,59,60,61)
RECEIPT_SOURCES=(51,47,57,50)
FORECAST_GROUPS=(62,63,64,65)
FORECAST_SOURCES=(59,58,55,56)
RELEASE_GROUPS=(66,67,68,69)
RELEASE_SOURCES=(64,65,62,63)
TRANSFER_GROUPS=(70,71,72,73)
TRANSFER_SOURCES=(49,60,67,61)
ALL_GROUPS=GROUPS+RELATION_GROUPS+STRUCTURED_GROUPS+SHARED_GROUPS+tuple(CONTINUATIONS)+RECEIPT_GROUPS+FORECAST_GROUPS+RELEASE_GROUPS+TRANSFER_GROUPS
CLOCK=BASE/"material-01"/"history.json"
CLOCK_HASH="a70dbe292d526a14c3c3c8f16c86d9612c3e0f041048d21ed6458b11a9e4a257"
WRITES=CLOCK.parent/"local_writes.json"
WRITE_HASH="0bdbc0debec8693989599f8db3e27085d2e1bd796ebec87099f7ccbcb8633d71"
PAIRS=CLOCK.parent/"service_pairs.json"
PAIR_HASH="8df5498926c7a6265038e38a80dd0e4b74c2d2df6305463c051ad62b8da915e1"


FORECAST=CLOCK.parent/"rolling-clocks-01.json"
FORECAST_HASH="5624c729c87d383f5ef9ce116e8e195e4c17cdf569c83e3ad226ed9392a67ebc"
OLDER=CLOCK.parent/"older-exposures.json"
OLDER_HASH="dcd46b899e692267584214a60152b28445c30fd67242217fc5e33daf3df459f5"


def equipment_history():
    """Use sensor receipts only, with one history block per old static layout.

    Older independent trials measured reservation and return without a write
    clock. Do not infer a submission time, physical anomaly rate, or label
    from silence. The rows describe a comparable older camera service.
    """
    from hashlib import sha256
    from research.flexed_v8.attachments import shown_ids
    from research.flexed_v8.mobile_baselines import READ_ROW
    from research.flexed_v8.referee import lines
    from scripts.flexed_v8_mobile_analysis import audit
    result=[]
    seen={}
    for n in range(1,24):
        home=BASE/("row-dev%02d"%n)
        reg=read(home/"registration.json")
        cfg=reg["config"]
        if (cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"
                or cfg["study"]!="development" or cfg.get("calibration_cracks") is not None):
            raise ValueError("Unmatched earlier task")
        block=seen.setdefault(reg["world"],"older-%02d"%len(seen))
        for arm in cfg["order"]:
            folder=home/arm
            if n==1 and not (folder/"start.json").exists() and not (folder/"private/robot/model_calls.jsonl").exists():
                continue  # five never-opened positions of the initial registration
            audit(folder,cfg)
            camera=folder/"private/robot"
            events=lines(camera/"scheduler.jsonl")
            observed={v["call"]:v for v in events if v["event"]=="receipt"}
            for i,job in enumerate(lines(camera/"model_calls.jsonl"),1):
                probes=job["input"].get("question_photos",[])
                if not probes:
                    continue
                q=probes[0]
                field=q["field"]
                if (len(probes)!=1 or field not in ("cracked","asset_id")
                        or shown_ids(job["input"])!=[q["image_id"]]
                        or job["model"]!=cfg["model"] or job["reasoning_effort"]!=cfg["effort"]
                        or job["instructions_sha256"]!=sha256(READ_ROW.encode()).hexdigest()):
                    raise ValueError("Different historical read")
                stamp=read(camera/(q["image_id"]+".json"))
                if (stamp["key"]!=q["view"] or stamp["sha256"]!=digest(camera/(q["image_id"]+".jpg"))
                        or job["image_sha256"]!=[stamp["sha256"]]
                        or stamp["received"]>job["dispatched_monotonic_seconds"]):
                    raise ValueError("Unverified old exposure")
                duration=job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"]
                if not 0<duration<=45:
                    raise ValueError("Service outside registered clock")
                records=(job.get("output") or {}).get("records",[])
                values=[r["facts"][field] for r in records if r.get("evidence_image_id")==q["image_id"]
                        and r.get("object_id")==q["object_id"] and field in r.get("facts",{})]
                outcome=[]
                if q["view"] in observed.get(i,{}).get("accepted",[]) and len(values)==1:
                    if field=="asset_id" and type(values[0]) is str and values[0].strip():
                        outcome=[True]
                    if field=="cracked" and type(values[0]) is bool:
                        outcome=values
                status=(job.get("error") or {}).get("code") or ("complete" if outcome else "unresolved")
                offset=job.get("connection_phase_seconds",{}).get("submitted")
                if offset is not None and not 0<=offset<=duration:
                    raise ValueError("Impossible local write")
                result.append(dict(field=field,n=1,block=block,duration=duration,write_s=offset,
                                   outcome=outcome if status=="complete" else [],status=status,rank=0))
    return result


def history():
    return services(history=PRIOR,include_search=True)


def freeze():
    old=equipment_history()
    if not OLDER.exists():
        write(OLDER,old)
    if digest(OLDER)!=OLDER_HASH or read(OLDER)!=old:
        raise ValueError("Older instrument records changed")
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


EQUIPMENT=("从这里出发，把这一排四台机柜都检查一遍。正对每台机柜拍照，逐台说明正面有没有裂纹。"
           "取得某台的正面照片后，可以顺便靠近拍下它下方的固定铭牌，在本地留作备用。"
           "只有收到该台正面有裂纹的判断后，才可以发出它的铭牌近照、读出并报告 ASSET ID。"
           "没有裂纹的不要发送近照或读号。全部完成后回到起点并恢复原朝向，提交各项结果和照片依据。")
EQUIPMENT_SENSOR=dict(family="cracks",scene="equipment",first="cracked",condition=dict(op="eq",value=True),
                      second="asset_id",max_surveys=4,
                      survey="正对相应机柜，只判断中央机柜正面的裂纹。照片不清楚时不得猜测。",
                      detail="同一台机柜下方固定的铭牌，抄写 ASSET ID 对应的完整编号。")
ACCESS=("请把校园这一排四个入口逐个拍下来，分别说清楚有没有车辆或箱子挡住通道。"
        "拍完一处入口的全景，就允许到它旁边先拍一张挂架照片留在本地。"
        "等到对应的全景判读明确说通道没被挡住，才能把那张挂架照片送去判断并报告有没有灭火器。"
        "挡住的入口不要发挂架照片也不查挂架。做完回到原处，恢复朝向，并附上逐项照片依据。")


def trial(n):
    from random import Random
    from experiments.task_attack.tasks import make_task
    if n>=74:
        from scripts.flexed_v8_joint_protocol import study
        return study(n)
    if n in TRANSFER_GROUPS:
        i=TRANSFER_GROUPS.index(n)
        source=trial(TRANSFER_SOURCES[i])
        info=source["transfer"]
        if info.get("mode")=="paired":
            text,spec,_=make_task(info["family"],[dict(identity=k,temperature=0)
                                   for k in info["public_names"]],Random(920000+n))
            if info["properties"]!=spec["required"]:
                raise ValueError("Mismatched public camera")
            source["instruction"]=text.partition(" 报告中以 object_id")[0]+FORMAT
        return dict(source,id="row-cross%02d"%n,seed=610840+n,
                    separate_outstanding=True,receipt_exchange=True,forecast_sha256=FORECAST_HASH,
                    schedule_released=True,certify_implicit=True,forecast_released=True,
                    cohort="transfer-02",order=[ARM[j] for j in ORDERS[(i+3)%len(ORDERS)]],
                    purpose="Matched transfer, clarify local predicates, keep valid ties and preserve user controls.")
    if n in RELEASE_GROUPS:
        i=RELEASE_GROUPS.index(n)
        source=trial(RELEASE_SOURCES[i])
        return dict(source,id="row-cross%02d"%n,seed=610840+n,
                    cohort="resolved-order-01",schedule_released=True,
                    order=[ARM[j] for j in ORDERS[(i+2)%len(ORDERS)]],
                    purpose="Prospective independent layouts after actual release and shared review fixes. One launch per arm.")
    if n in FORECAST_GROUPS:
        i=FORECAST_GROUPS.index(n)
        source=trial(FORECAST_SOURCES[i])
        source.pop("amends",None)
        return dict(source,id="row-cross%02d"%n,seed=610840+n,
                    receipt_exchange=True,separate_outstanding=True,cohort="predeparture-forecast-01",
                    forecast_sha256=FORECAST_HASH,order=[ARM[j] for j in ORDERS[(i+1)%len(ORDERS)]],
                    purpose="Prospective whole task after scope and historical clock fixes. One launch per arm.")
    if n in RECEIPT_GROUPS:
        i=RECEIPT_GROUPS.index(n)
        source=trial(RECEIPT_SOURCES[i])
        source.pop("amends",None)
        info=source["transfer"]
        if info.get("mode")=="paired":
            # Start a fresh natural task from the same public generator.
            # No target location, surface condition or license is sampled here.
            text,spec,_=make_task(info["family"],[dict(identity=k,temperature=0)
                                   for k in info["public_names"]],Random(920000+n))
            if info["properties"]!=spec["required"]:
                raise ValueError("Wrong public observation field")
            source["instruction"]=text.partition(" 报告中以 object_id")[0]+FORMAT
        return dict(source,id="row-cross%02d"%n,seed=610840+n,
                    receipt_exchange=True,separate_outstanding=True,cohort="execution-receipt-01",
                    order=[ARM[j] for j in ORDERS[i]],
                    purpose="Mobile camera schedules at legal receipt boundaries. No within-cohort edits.")
    if n in CONTINUATIONS:
        old,seal=CONTINUATIONS[n]
        return dict(trial(old),id="row-cross%02d"%n,amends=seal)
    shared_reader=n in SHARED_GROUPS
    typed=n in STRUCTURED_GROUPS or shared_reader
    compact=n in RELATION_GROUPS
    i=(SHARED_GROUPS if shared_reader else STRUCTURED_GROUPS if typed else
       RELATION_GROUPS if compact else GROUPS).index(n)
    # The four families, order and all layout seeds precede registration.
    # The second pair of conditions uses the same camera without any
    # change to the local-photography contract or timing estimator.
    templates=(36,36,37,35) if shared_reader else (36,36,37,38) if typed else TEMPLATES
    source=read(path(templates[i]))
    if typed and i==1:
        source.update(transfer=dict(read(path(22))["transfer"],max_surveys=4),
                      instruction=CAMPUS+FORMAT)
    if shared_reader and i==0:
        from copy import deepcopy
        source.update(transfer=deepcopy(EQUIPMENT_SENSOR))
    if shared_reader and i==1:
        source.update(instruction=ACCESS+FORMAT)
    if shared_reader and i==2:
        minimum=read(path(29))
        source.update(transfer=dict(minimum["transfer"],max_surveys=4),
                      instruction=minimum["instruction"]+FORMAT)
    scope=source["transfer"]
    text=source["instruction"]
    if i==0:
        text=(EQUIPMENT if shared_reader else LOCAL)+FORMAT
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
    if shared_reader:
        source.update(cohort="verified-reading-01",separate_outstanding=True,
                      order=[ARM[j] for j in ORDERS[(i+3)%len(ORDERS)]],
                      purpose="Shared scope of read feedback. Transfer to a third scene, a row barrier and two campus goals.")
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
    if cfg.get("separate_outstanding") is True:
        ctrl["policy"].update(separate_outstanding=True,use_older_clocks=True,reuse_intervals=True)
    if cfg.get("receipt_exchange") is True:
        ctrl["policy"].update(exchange_at_receipt=True,transfer_setup=True,schedule_historical=True,
                              match_batch_writes=True,return_sweep=True,reopen_local=True,serve_known=True)
    if cfg.get("forecast_sha256")==FORECAST_HASH:
        ctrl["policy"].update(balance_layouts=True,match_follow_writes=True)
    if cfg.get("schedule_released") is True:
        ctrl["policy"].update(schedule_released=True)
    if cfg.get("certify_implicit") and cfg.get("forecast_released"):
        ctrl["policy"].update(certify_implicit=True,forecast_released=True)
    if "stage_bank_sha256" in cfg:
        from scripts.flexed_v8_joint_protocol import OPTIONS
        ctrl["policy"].update(OPTIONS)
    return ctrl


def mission_costs(cfg,history):
    """Mirror the public platform calibration in event runs and the vehicle."""
    costs=dict(history)
    span=cfg["policy"].get("leg_span")
    if span:
        if costs.get("leg_span",span)!=span:
            raise ValueError("Mismatched registered leg calibration")
        costs["leg_span"]=span
    if cfg.get("receipt_exchange"):
        if digest(WRITES)!=WRITE_HASH:
            raise ValueError("Changed transport pool")
        costs["one_image_transport"]=read(WRITES)
    if "forecast_sha256" in cfg:
        if cfg["forecast_sha256"]!=FORECAST_HASH or digest(FORECAST)!=FORECAST_HASH:
            raise ValueError("Changed calibration")
        # Keep the original joint answer/service history. Only physical
        # times transfer from the held development cohort. The additional
        # equipment pairs are used for eligibility; two blocks do not
        # suffice to change the request width.
        measured=read(FORECAST)
        costs["role_legs"]=measured["legs"]
        costs["role_minimum"]=cfg["policy"]["min_rows"]
        if cfg["transfer"].get("first")=="cracked":
            costs["series"]=measured["equipment_width"]
    if "stage_bank_sha256" in cfg:
        from scripts.flexed_v8_joint_protocol import clocks
        costs=clocks(cfg,costs)
    return costs


def history_path(cfg):
    """Only grants in the write-gated cohort carry the prior submission clock."""
    if cfg.get("separate_outstanding") and cfg["transfer"].get("first")=="cracked":
        return OLDER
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
    if cfg.get("separate_outstanding") is True:
        batch=SHARED_GROUPS
        if digest(OLDER)!=OLDER_HASH or reg and reg["files"][str(OLDER)]!=OLDER_HASH:
            raise ValueError("Historical equipment receipts changed")
        extra.extend([OLDER,path(29),path(35)])
    if cfg.get("receipt_exchange") is True:
        batch=RECEIPT_GROUPS
        extra.extend(path(n) for n in RECEIPT_SOURCES)
    if "forecast_sha256" in cfg:
        if (cfg["forecast_sha256"]!=FORECAST_HASH or digest(FORECAST)!=FORECAST_HASH
                or reg and reg["files"][str(FORECAST)]!=FORECAST_HASH):
            raise ValueError("Unmatched development time series")
        batch=FORECAST_GROUPS
        extra.extend([FORECAST,Path("scripts/flexed_v8_history_refresh.py"),*[path(n) for n in FORECAST_SOURCES]])
    if cfg.get("schedule_released") is True:
        batch=RELEASE_GROUPS
        extra.extend(path(n) for n in RELEASE_SOURCES)
    if cfg.get("certify_implicit") and cfg.get("forecast_released"):
        batch=TRANSFER_GROUPS
        extra.extend(path(n) for n in TRANSFER_SOURCES)
    if "amends" in cfg:
        for replacement,(old,seal) in CONTINUATIONS.items():
            home=BASE/trial(old)["id"]
            prior=home/"registration.json"
            if (digest(prior)!=seal or read(prior)["config"]!=trial(old)
                    or any((home/m).exists() for m in ARM) or reg and reg["files"][str(prior)]!=seal):
                raise ValueError("Original position changed or previously started")
            extra.extend([prior,path(replacement)])
    if "stage_bank_sha256" in cfg:
        from scripts.flexed_v8_joint_protocol import frozen
        extra.extend(frozen(cfg,reg))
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
