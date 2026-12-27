"""Strict use of prior camera pairs in new development runs.

The older scalar_history.matched counts observed panels only.  Preserve
that historical measurement; an observed panel is not a quality pass.
This module cannot approve a trial, extra width, model or image source.
"""
from collections import Counter,defaultdict
from math import isfinite


def _service(t,u,limit):
    return (type(t) in (int,float) and type(u) in (int,float)
            and isfinite(t) and isfinite(u) and 0<=u<t<=limit)


def _clocks(row,primary,limit):
    chain=[]
    for name,number in (("each",4 if primary else 2),("together",1)):
        part=row[name]
        if primary:
            if len(part)!=1 or part[0].get("scope")!="instrument":
                return None
            v=part[0]
            cells=v["observations"]
            if not (len(cells)==len(v["write_s"])==len(v["duration"])==number):
                return None
            if v["status"]!="complete" or any(k.get("status")!="complete" for k in cells):
                return "missing"
            width=4 if name=="together" else 1
            if (any(k.get("scope")!="instrument" or len(k["outcome"])!=width for k in cells) or
                [a for k in cells for a in k["outcome"]]!=v["values"]):
                return None
            chain.extend(zip(v["duration"],v["write_s"]))
        else:
            if len(part)!=number:
                return None
            if any(k.get("status")!="complete" for k in part):
                return "missing"
            chain.extend((k["duration"],k["write_s"]) for k in part)
    if not all(_service(t,u,limit) for t,u in chain):
        return "unpriced"
    if primary:
        x,y=(row[k][0]["values"] for k in ("each","together"))
        equal=len(x)==len(y)==4 and all(type(i) is type(j) and i==j for i,j in zip(x,y))
        ok=equal and row.get("disagreement") is False
    else:
        ok=row.get("agree") is True
    return "complete" if ok else "conflict"


def diagnostics(bank,minimum,limit=45.):
    """A failing block vetoes the whole shape, including extra blocks."""
    if not isinstance(minimum,int) or isinstance(minimum,bool) or minimum<1 or not 0<limit<=45.:
        raise ValueError("Invalid camera support limits")
    pool=defaultdict(list)
    for role in ("series","detail"):
        for row in bank[role]:
            if not all(type(row.get(k)) is str and row[k] for k in ("shape","field","block")):
                raise ValueError("Unbound profile")
            pool[row["shape"]].append((role,row))
    for key,bucket in sorted(pool.items()):
        roles={(r,v["field"]) for r,v in bucket}
        blocks={v["block"] for r,v in bucket}
        c=Counter()
        for role,row in bucket:
            try:
                status=_clocks(row,role=="series",limit)
            except (ValueError,TypeError,KeyError,IndexError,AttributeError):
                status=None
            c[status or "invalid"]+=1
        unique=len(roles)==1 and len(bucket)==len(blocks)
        yield dict(shape=key,field=bucket[0][1]["field"],role=bucket[0][0],
                   blocks=len(blocks),complete=c["complete"],missing=c["missing"],
                   unpriced=c["unpriced"],invalid=c["invalid"],conflict=c["conflict"],
                   unique=unique,eligible=unique and c["complete"]==len(bucket)>=minimum)


def supported(bank,minimum,limit=45.):
    return tuple(v["shape"] for v in diagnostics(bank,minimum,limit) if v["eligible"])
