"""Interpret retained paper-adaptation programs at a declared six-site capacity.

Only the order and number of public poses change. Their decisions depend
on receiver measurements. No mask is given to a program or to its parser.
"""
from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace
from xml.etree.ElementTree import tostring

from scripts.flexed_v8_stage_missions import (TASKS,SIX,SixCamera,transfer,install,referee)
from scripts.flexed_v8_program_control import entry,bt_modules,statements,paper
from scripts.flexed_v8_width_control import engine
from scripts.flexed_v8_field_protocol import study,read
from scripts.flexed_v8_capacity_history import ROOT


def legacy(n):
    return read(ROOT/("row-dev%02d"%n)/"registration.json")["config"]


def old_program(n,arm):
    return entry(n,arm,protocol=legacy)


def change(item,number):
    node=deepcopy(item)
    for x in node.iter():
        name=x.get("name")
        if name in ("S1","D1"):
            x.set("name",name[0]+str(number))
    return node


def structure(node):
    return node.tag,tuple(sorted(node.attrib.items())),tuple(map(structure,node))


def tree(reference,cut,reverse):
    children=list(reference)
    if ([v.tag for v in children] != ["Visit"]*4+["Probe"]+["Fallback"]*4+["Goto","Submit"]
            or children[4].get("name")!="|".join(SIX[:4])
            or any(children[j].get("name")!=k or structure(change(children[5],j+1))!=structure(children[j+5])
                   for j,k in enumerate(SIX[:4]))):
        raise ValueError("Reference is not a uniform sweep")
    # The upstream parser can load a different Element implementation
    # after the simulator starts. Keep this tree in its native document.
    whole=reference.makeelement("root",{"BTCPP_format":"4"})
    body=reference.makeelement("BehaviorTree",{"ID":"MainTree"})
    seq=reference.makeelement("Sequence",{})
    whole.append(body)
    body.append(seq)
    for group in (SIX[:cut],SIX[cut:]):
        for k in group:
            seq.append(change(children[0],int(k[-1])))
        request=deepcopy(children[4])
        request.set("name","|".join(group))
        seq.append(request)
    for i in (range(6,0,-1) if reverse else range(1,7)):
        seq.append(change(children[5],i))
    seq.extend(deepcopy(children[-2:]))
    bt=bt_modules()
    return bt.parse_xml(bt.require_valid_bt(tostring(whole,encoding="unicode")))[0][0]


def script(reference,cut,reverse):
    code,lead=reference
    move=lambda k:"v('%s');"%k
    probe=lambda names:"p('%s');"%"|".join(names)
    follow=lambda k:"?iv('S%d')==True{i('D%d');}"%(k,k)
    if (code[:5]!=[move(k) for k in SIX[:4]]+[probe(SIX[:4])]
            or code[5:9]!=[follow(i) for i in range(1,5)] or code[9:]!=["g('H');","s();"]):
        raise ValueError("Unmatched task program")
    amended=[]
    for group in (SIX[:cut],SIX[cut:]):
        amended.extend(map(move,group))
        amended.append(probe(group))
    amended.extend(map(follow,range(6,0,-1) if reverse else range(1,7)))
    amended.extend(code[9:])
    if statements("".join(amended),True)!=amended:
        raise ValueError("Invalid extended stream")
    return amended,lead


@lru_cache(None)
def templates(scene,all_at_end,cut):
    n=TASKS[scene,all_at_end]
    xml=entry(n,"srdrone",protocol=study)
    grouped=entry(81,"typefly",protocol=study)
    programs={}
    for rev in (False,True):
        style="reverse" if rev else "group"
        programs["srdrone-"+style]=tree(xml,cut,rev)
        programs["typefly-"+style]=script(grouped,cut,rev)
    # Real six-point single-read programs have per-location predicates.
    # Never transfer them to an all-at-once comparison.
    if not all_at_end:
        for arm in ("srdrone","typefly"):
            programs[arm+"-single"]=old_program(4,arm)
    return programs


def execute(scene,early,all_at_end,width,cut,arm,mask,phase,interpreter,*,compiled=None):
    method=arm.split("-")[0]
    program=templates(scene,all_at_end,cut)[arm] if compiled is None else compiled
    cfg,spec,scope,_,options=transfer(scene,early,all_at_end,width)
    opts=dict(inspection=spec,timing_scope=scope,policy=dict(options),motion_budget=240.)
    details={}
    class Instrument(SixCamera):
        def __init__(self,env,schema,bits,period,*,duo):
            super().__init__(env,scene,schema,bits,phase,None)
            self.widths=[]

        def request(self,prompt,data,images):
            if self.dispatch_signal or not data.get("question_photos"):
                raise ValueError("Program requires a new controller service")
            keys=tuple(q["view"] for q in data["question_photos"])
            self.widths.append(len(keys))
            self.dispatch_signal=SimpleNamespace(sites=keys)
            self.calls+=1
            try:
                self.env.now=self.slot()
                return super().request(prompt,data,images)
            finally:
                self.dispatch_signal=None

        def required(self,delivered,records):
            if len(delivered)!=len(records):
                raise ValueError("Different public records")
            details.update(referee(self.env,self,dict(records=records),[]))
    answer=paper(None,method,tuple(b=="1" for b in mask),phase,program,interpreter,
                 dict(legs=[],photos=[]),None,install=lambda b:install(b,scene,phase),
                 protocol=lambda k:cfg,rules=lambda k:opts,instrument=Instrument)
    return dict(answer,**details)


if __name__=="__main__":
    proc=engine()
    try:
        for scene,early,group in (("equipment",False,False),("campus",True,False),("warehouse",False,True)):
            for arm in templates(scene,group,4):
                row=execute(scene,early,group,4,4,arm,"100101","ordinary",proc)
                print(scene,arm,row.get("complete"),row.get("elapsed"),row["calls"])
    finally:
        proc.close()
