"""Check the first quote before an actual observation. No service calls."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictReader
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

from scripts import flexed_v8_notice_history as source
from scripts.flexed_v8_connected import (trained,current,Camera,ACTIVE,GROUPS,study,
                          controls,digest,filled,SimulatedOpening,price,save)
from scripts.flexed_v8_program_order import entry,config,TERMS
from scripts.flexed_v8_entry_pace import opening,root

LOCK="6aab3054213bbebba45fd08cccc94a0dc007be3de71fed15544d7b31020e6787"


@lru_cache(None)
def clocks():
    return filled()[1]


def explicit():
    # The signed permission and its time come from the earlier ordinary
    # offer. No other controller receives this evidence.
    if any(config(79).get(k)!=study(86).get(k) for k in TERMS):
        raise ValueError("Cannot move an old commission to another contract")
    offer=entry(79,"flexed",protocol=config)
    with (root(79)/"flexed/private/robot/model_calls.jsonl").open() as src:
        first=json.loads(src.readline())
    if first["output"]!=offer:
        raise ValueError("Different first call")
    return offer,opening(first)[1]


def query(n,bank,signal,on,offer=None):
    def inspect(value,args):
        p,f,s,c,o,h=args
        if getattr(c,"opening_tls",None)!=signal:
            raise ValueError("Wrong initial clock")
        if offer is not None and p.follow_open:
            raise ValueError("Explicit follow order disappeared")
        seen.update(value)
    settings=dict(ACTIVE,connection_history=True,last_primary_visit=on)
    if offer is not None:
        # The earlier cross-over price script predates this common
        # safety setting. The unified controller preserves explicit order.
        from research.flexed_v8.development import FEATURES
        settings["retain_explicit"]=FEATURES["retain_explicit"]
    seen={}
    origin=source.sources
    def local(k,data,t):
        cfg,h,p,c=origin(k,data,t)
        return cfg,h,offer if offer is not None else p,c
    with patch.object(source,"sources",local),patch.object(Camera,"simulated_opening",
            SimulatedOpening(signal),create=True):
        try:
            r=price(n,bank,clocks(),flags=settings,inspect=inspect)
        except ValueError as e:
            if str(e)!="Budget clipped before any observation":
                raise
            r=dict(width=1,why="calculation-limit",checks=False,estimated_gain=None)
    note=seen.get("last_primary",{})
    if r["width"]!=1 and not r["checks"]:
        raise ValueError("Adoption without coverage")
    return dict(width=r["width"],why=r["why"],gain=r["estimated_gain"],checks=r["checks"],
                status=note.get("status","not-reached"),attempted=note.get("confirmed"),
                proof=note.get("covered"),used=note.get("priced"),credit=note.get("peak_s"),
                cpu_ms=1000*seen["compute_s"] if seen else None)


def compare(cut,n,source_id,signal,offer,old):
    bank=trained(cut)[0]
    new=query(n,bank,signal,True,offer)
    gain=new["gain"]
    if (gain is not None and old["gain"] is not None and gain>old["gain"]+.000001):
        raise ValueError("Alternative became artificially faster")
    return dict(cutoff=cut,task=n if offer is None else 79,signal=source_id,tls=signal,
         baseline=old["width"],old_gain=old["gain"],old_reason=old["why"],**new,
         changed=new["width"]!=old["width"])


def cases():
    if digest(Path("docs/FLEXED_V8_LAST_PRICE_PROTOCOL.md"))!=LOCK:
        raise ValueError("Invalid scope")
    offer,first=explicit()
    old={}
    file=Path("docs/FLEXED_V8_CONNECTED_DECISIONS.csv")
    with file.open() as src:
        for row in DictReader(src):
            k=tuple(int(row[key]) for key in ("cutoff","task","signal"))
            if k in old:
                raise ValueError("Duplicated opening")
            old[k]=row
    for cut in (80,87):
        bank,history=trained(cut)
        for n in (*GROUPS,79):
            k=86 if n==79 else n
            role=controls(study(k))["inspection"].name("S1")
            special=n==79
            for i,x in [(0,first if special else current(k))]+sorted(history[role].items()):
                if special:
                    before=query(k,bank,x,False,offer)
                else:
                    u=old.pop((cut,k,i))
                    if abs(float(u["opening"])-x)>.000001:
                        raise ValueError("Different opening")
                    before=dict(why=u["why"],width=int(u["width"]),
                                gain=float(u["estimated_gain"]) if u["estimated_gain"] else None)
                yield compare(cut,k,i,x,offer if special else None,before)
    if old:
        raise ValueError("Omitted prior cases")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    a=p.parse_args()
    result=list(cases())
    save(a.prefix,"QUOTE",result)
    print(len(result),Counter((r["task"],r["changed"]) for r in result),flush=True)
    for r in result:
        if not r["signal"] and r["gain"] is not None or r["why"]=="calculation-limit":
            print(r["task"],r["cutoff"],r["old_gain"],r["gain"],r["why"],r["credit"])
