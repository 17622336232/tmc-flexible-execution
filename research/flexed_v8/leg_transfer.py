"""Price a missing released-ID transfer in an already surveyed static row.

These are cost hypotheses only. A surveyed waypoint does not certify a leg,
authorize a photo, change the motion reserve, or allow a read in parallel.
"""
from math import isfinite

from research.flexed_v8.mobile import distance


def estimate(a,b,sites,goals,history,opt):
    """Two separate forecasts, then an adverse stress with a fixed allowance.

    Never count a shifted observation as an observation of the target.
    Group counts for different edges may overlap, so only use their maximum
    as an independent-layout lower bound. No reflection or extrapolation to H.
    """
    span=opt.get("leg_span",0.)
    guard=opt.get("check_bound",0.)
    minimum=opt.get("min_rows",0)
    if (not isinstance(a,str) or not isinstance(b,str) or a==b or not a.startswith("D")
            or not b.startswith("D") or a not in goals or b not in goals
            or not sites or len(set(sites))!=len(sites)
            or any(k not in goals or not k.startswith("S") for k in sites)
            or not {"S"+x[1:] for x in (a,b)}<=set(sites)
            or not (isfinite(span) and span>0 and isfinite(guard) and guard>0)
            or type(minimum) is not int or minimum<2):
        return None
    def vector(x,y):
        return tuple(goals[y][k]-goals[x][k] for k in "xyz")+(goals[x].get("yaw"),goals[y].get("yaw"))
    delta=vector(a,b)
    if (any(v is None or not isfinite(v) for v in delta)
            or distance(goals[a],goals[b])<=span):
        return None
    routes=history.get("release_routes",{}).get(str(len(sites)),{})
    if routes.get(a+">"+b,{}).get("failed"):
        return None
    equivalents=[]
    for tag,row in routes.items():
        x,y=tag.split(">")
        if (tag==a+">"+b or x not in goals or y not in goals
                or not x.startswith("D") or not y.startswith("D")
                or vector(x,y)!=delta):
            continue
        if row.get("failed"):
            return None
        if (row.get("groups",0)>0 and row.get("n",0)>=row["groups"]
                and isfinite(row["max"]) and 0<row["min"]<=row["max"]):
            equivalents.append((tag,row))
    n=sum(r["n"] for _,r in equivalents)
    groups=max((r["groups"] for _,r in equivalents),default=0)
    matched=max((r["max"] for _,r in equivalents),default=None)
    lengths=[(r["meters"],r["seconds"]) for r in history.get("legs",()) if not r["returning"]]
    if any(not isfinite(t) or t<=0 for row in lengths for t in row):
        return None
    # Proxy the original controller's nearest admitted *surveyed* stop.
    # Distance here predicts price only. The actual map is not queried.
    path=[a]
    while distance(goals[path[-1]],goals[b])>span:
        here=goals[path[-1]]
        candidates=[k for k in sites if k not in path and distance(here,goals[k])<=span
                    and distance(goals[k],goals[b])+.5<distance(here,goals[b])]
        if not candidates:
            return None
        path.append(min(candidates,key=lambda x:(distance(goals[x],goals[b]),x)))
    path.append(b)
    pieces=[]
    for x,y in zip(path,path[1:]):
        if routes.get(x+">"+y,{}).get("failed"):
            return None
        meters=distance(goals[x],goals[y])
        support=[t for d,t in lengths if abs(d-meters)<=.20]
        if len(support)<minimum:
            return None
        pieces.append(max(support))
    # Do not extrapolate solely from waypoints on unobserved layouts.
    stress=None
    if n>=minimum and groups>=2:
        stress=max(sum(pieces),matched)+len(pieces)*guard
    piece_support=[]
    # For an absent end-to-end route, require at least one complete
    # same-direction translated transfer AND separate support for every
    # constituent. Never synthesize evidence by summing group counts.
    if opt.get("price_directed_parts") and stress is None and n and matched:
        for x,y in zip(path,path[1:]):
            similar=[]
            for tag,r in routes.items():
                u,v=tag.split(">")
                if (u not in goals or v not in goals or (u[0],v[0])!=(x[0],y[0])
                        or vector(u,v)!=vector(x,y)):
                    continue
                if r.get("failed"):
                    return None
                if (r.get("groups",0)>0 and r.get("n",0)>=r["groups"]
                        and isfinite(r["max"]) and 0<r["min"]<=r["max"]):
                    similar.append((tag,r))
            if not similar:
                break
            piece_support.append(dict(edge=x+">"+y,observed=[k for k,_ in similar],
                      groups=max(v["groups"] for _,v in similar),n=sum(v["n"] for _,v in similar),
                      maximum=max(v["max"] for _,v in similar)))
        if (len(piece_support)==len(pieces) and all(v["groups"]>=2 and v["n"]>=minimum
                 for v in piece_support)):
            stress=max(sum(pieces),matched,sum(v["maximum"] for v in piece_support))+len(pieces)*guard
    return dict(tag=a+">"+b,shifted=[k for k,_ in equivalents],samples=n,
        **({"parts":piece_support} if piece_support else {}),
        distinct_at_least=groups,translated_s=matched,via=path,legs=pieces,via_s=sum(pieces),
        allowance_s=len(pieces)*guard,stress_s=stress)
