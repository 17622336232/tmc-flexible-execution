"""Compile optional terminal detail batching using the pinned paper grammars.

An entire branching tree/script is built before the camera is instantiated.
Only Inspect/Visit/Probe and earlier explicit Visible readings are available.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from xml.etree.ElementTree import tostring
import json
from time import process_time
from scripts.flexed_v8_stage_baselines import (templates,engine,statements,bt_modules,execute)
from scripts.flexed_v8_six_trials import masks,STUDIES,digest,lines
from scripts.flexed_v8_capacity_history import save

LOCK="591673ed71b43db8eed82204972cf83ab92ee6e5b38e375b4b5ef659f72d81e1"
SHAPES=((4,2),(3,3),(6,))


def expressions(indices,open_group,node,*,ready=False):
    """On a positive receipt visit now, flush at capacity or at a fixed boundary."""
    if not indices:
        return [node("Probe","|".join(open_group))] if open_group else []
    i=indices[0]
    rest=indices[1:]
    photo="D%d"%i
    expanded=open_group+(photo,)
    accept=[] if ready else [node("Visit",photo)]
    if len(expanded)==4:
        accept.append(node("Probe","|".join(expanded)))
        expanded=()
    accept+=expressions(rest,expanded,node,ready=ready)
    reject=expressions(rest,open_group,node,ready=ready)
    return [node("if","S%d"%i,accept,reply=reject)]


def render(reference,parts,method,*,compact=False,factor=False):
    def xml(tag,name="",items=(),reply=()):
        if tag=="if":
            test=xml("Visible",name)
            yes=xml("Sequence","",[test,*items])
            negative=xml("Inverter","",[deepcopy(test)])
            no=negative if compact and not reply else xml("Sequence","",[negative,*reply])
            return xml("Fallback","",[yes,no])
        element=reference.makeelement(tag,{"name":name} if name else {})
        element.extend(items)
        return element
    def mini(tag,name="",items=(),reply=()):
        if tag=="if":
            query="_"+name[1:]
            yes="?"+query+"==True{"+"".join(items)+"}"
            return yes+("?"+query+"==False{"+"".join(reply)+"}" if reply else "")
        return ("v" if tag=="Visit" else "p")+"('"+name+"');"
    group=tuple(range(6,0,-1))
    terminal=[]
    for size in parts:
        ready=factor and size>=5 and method=="srdrone"
        if ready:
            # Every primary receipt is in. Share the guarded acquisitions
            # across mutually exclusive branches without assuming a sign.
            for i in group[:size]:
                skip=xml("Inverter","",[xml("Visible","S%d"%i)])
                terminal.append(xml("Fallback","",[skip,xml("Visit","D%d"%i)]))
        terminal.extend(expressions(group[:size],(),xml if method=="srdrone" else mini,ready=ready))
        group=group[size:]
    if group:
        raise ValueError("Incomplete terminal branching")
    if method=="srdrone":
        seq=xml("Sequence","",[*reference[:8],*terminal,*reference[-2:]])
        root=reference.makeelement("root",{"BTCPP_format":"4"})
        body=reference.makeelement("BehaviorTree",{"ID":"MainTree"})
        body.append(seq)
        root.append(body)
        return tostring(root,encoding="unicode")
    code,delay=reference
    assignments=["_%d=iv('S%d');"%(i,i) for i in range(1,7)]
    return "".join([*code[:8],*assignments,*terminal,*code[-2:]])


def compile_all(*,compact=False,factor=False):
    if digest(Path("docs/FLEXED_V8_SHARED_BATCH_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed procedure")
    programs={}
    record=[]
    bt=bt_modules()
    for method in (("srdrone",) if compact else ("srdrone","typefly")):
        def original(s,a):
            return templates(s,a,4)[method+"-reverse"]
        for shape in (((6,),(5,1)) if compact else SHAPES):
            sample=original("warehouse",True)
            text=render(sample,shape,method,compact=compact,factor=factor)
            for s,e,a in STUDIES:
                if render(original(s,a),shape,method,compact=compact,factor=factor)!=text:
                    raise ValueError("Changed primary program")
            tag=method+"-"+"".join(map(str,shape))
            approved=True
            reason=""
            try:
                if method=="srdrone":
                    parsed=bt.parse_xml(bt.require_valid_bt(text))[0][0]
                else:
                    parsed=(statements(text,True),sample[1])
            except ValueError as e:
                approved=False
                reason=str(e)[:112]
            if approved:
                programs[tag]=parsed
            record.append(dict(arm=tag,characters=len(text),admit=approved,reason=reason))
    return programs,record


def cases(programs):
    for scene,early,collective in STUDIES:
        for mask in masks(collective):
            for arm in programs:
                yield scene,early,collective,mask,arm


def compare(path,*,diagnostic=False,probe=False,compact=False,factor=False):
    programs,record=compile_all(compact=compact,factor=factor)
    target=path.with_suffix(".jsonl")
    save(path,"BUILD",record)
    print(record,flush=True)
    schedule=list(cases(programs))
    if probe:
        schedule=[("equipment",True,False,m,k) for m in ("000000","100100","111111","110101") for k in programs]
    if not diagnostic:
        proc=engine()
        try:
            with target.open("x") as out:
                for i,(s,e,c,m,a) in enumerate(schedule,1):
                    start=process_time()
                    try:
                        r=execute(s,e,c,4,4,a,m,"ordinary",proc,compiled=programs[a])
                    except (AssertionError,KeyError,TypeError,RuntimeError,ValueError) as ex:
                        r=dict(complete=False,reason=type(ex).__name__,detail=str(ex)[:150])
                    r.update(scene=s,early=e,collective=c,mask=m,arm=a,engine_ms=1000*(process_time()-start))
                    print(json.dumps(r,allow_nan=False),file=out,flush=True)
                    if probe:
                        print(m,a,r.get("asked",r),flush=True)
                    elif not r["complete"]:
                        raise ValueError("Retain incomplete interpretation")
                    elif i%500==0:
                        print(i,flush=True)
        finally:
            proc.close()
    rows=lines(target)
    if [(r["scene"],r["early"],r["collective"],r["mask"],r["arm"]) for r in rows]!=schedule:
        raise ValueError("Missing or additional static programs")
    print(len(rows),sum(r["complete"] for r in rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--probe",action="store_true")
    p.add_argument("--compact",action="store_true")
    p.add_argument("--factor",action="store_true")
    args=p.parse_args()
    compare(args.prefix,diagnostic=args.read,probe=args.probe,compact=args.compact,factor=args.factor)
