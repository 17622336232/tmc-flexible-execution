"""Reconsider an earlier released close-up at a later, actual observation.

There is no request in flight at this boundary. The next local read is
unsent and consumes a slot. A nominal return tour is never a receipt.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from statistics import median
from time import perf_counter

from .inbound import hops
from .mobile import detail, distance, shell


def eligible(before, now, opening, ledger, goal, previous, held, reply):
    """A fresh, unjudged survey at the currently reached pose and an old debt."""
    if (not before.order or not now.order or ledger.offer!=now.order
            or not before.on_owed or not now.on_owed or not held or ledger.conflict
            or ledger.violations or reply.get("report") is not None
            or (reply.get("action") or {}).get("type")!="move"
            or not isinstance(goal,str) or not goal.startswith("D")
            or opening.get(shell(goal)) is not True or goal in opening
            or not ledger.permits(goal) or goal in ledger.facts or previous not in ledger.facts):
        return False
    obs=held[0]
    at=obs.get("key")
    return bool(previous!=at and at in now.order and at in before.order
                and at not in ledger.facts and obs.get("epoch")==ledger.epoch
                and obs.get("data") and obs.get("exposure")
                and sha256(obs["data"]).hexdigest()==obs.get("sha256"))


def paths(s):
    """Unresolved shells are examined before any conditional future work."""
    if not s.shutter or s.at not in s.order or s.at in s.facts or not s.order:
        return
    forward=(s.at,)+tuple(k for k in s.order if k not in s.facts and k!=s.at)
    if len(forward)>6:
        return
    for bits in product((False,True),repeat=len(forward)):
        future=dict(zip(forward,bits))
        known={**s.facts,**future}
        # Only at the last survey boundary will those receipts all exist.
        inbound=tuple(detail(k) for k in sorted(s.order,key=lambda v:int(v[1:]),reverse=True)
                      if known[k] is True and detail(k) not in s.facts)
        yield forward,inbound,future


def capacity(s,goal,opt):
    """A serial upper schedule for a held photo, including one global recovery.

    No credit for joint reads, later overlap or a promised final auto-submit.
    A terminal authorization can be withdrawn. Only this first observation
    has already been paid for. The actual map is queried before every leg.
    """
    if (not isinstance(goal,str) or not goal.startswith("D") or s.facts.get(shell(goal)) is not True or goal in s.facts
            or shell(goal) not in s.order or len(set(s.order))!=len(s.order)):
        return dict(ok=False,why="no-receipt")
    move,photo,ask,home,v=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    charges=[]
    for outer,inner,_ in paths(s):
        route=outer+inner
        legs=sum(hops(a,b) for a,b in zip(route,route[1:]))
        n=len(route)
        # One movement back and out, two replacement frames and one re-read.
        # The unsent read at the current pose and a final H confirmation count.
        time=(legs+2)*(move+v)+(n-1+2+1)*photo+(n+2)*(ask+v)+home+3*v
        charges.append((time,(legs+2)*move+home,n+2))
    if not charges:
        return dict(ok=False,why="no-held-source")
    seconds,motion,sends=map(max,zip(*charges))
    reason=("time" if seconds>=s.remaining else "motion" if motion>=s.motion_left else
            "requests" if sends>s.sends else "covered")
    return dict(ok=reason=="covered",why=reason,branches=len(charges),seconds=seconds,
                motion=motion,sends=sends)


def timing(costs,n,minimum,exclude=None):
    """Match role and payload, keeping co-occurring clocks in each run."""
    live=costs.prior.get("mobile",())
    grouped=defaultdict(lambda:defaultdict(list))
    times={"S":[],"D":[]}
    failed={"S":0,"D":0}
    for r in live:
        k=r["role"]
        if k not in times or r["n"]!=n or r["block"]==exclude:
            continue
        if r["status"] in ("timeout","network_error"):
            failed[k]+=1
        elif r["status"]=="complete":
            times[k].append(r["duration"])
            grouped[r["block"]][k].append(r["duration"])
        else:
            return None
    if any(len(v)<minimum for v in times.values()):
        return None
    paired=[tuple(median(row[k]) for k in ("S","D")) for row in grouped.values() if row["S"] and row["D"]]
    if len(paired)<minimum:
        return None
    base=tuple(median(times[k]) for k in ("S","D"))
    earlier=tuple(median([d]*3+[t for key,t in costs.feedback if key.startswith(k)])
                  for k,d in zip(("S","D"),base))
    hazard={k:failed[k]/(failed[k]+len(times[k])) for k in times}
    return dict(blocks=paired,names=[b for b,row in grouped.items() if row["S"] and row["D"]],
                local=earlier,median=base,timeout=hazard,
                counts={k:len(times[k])+failed[k] for k in times})


def itinerary(s,goal,costs,opt,path,mode,shot):
    """Common action clocks. Use a fixed, non-anticipating return rule.

    The immediate reference may read the held view *for free* with its
    close-up. It can also begin the next obligation during that same read.
    Future positives only select a tail after all surveys have returned.
    """
    forward,inbound,_=path
    launch=opt["compute_ms"]/1000.
    moves=0.
    # Each term is (service component, movement, overlaps, extra).
    # Geometry and release rules never depend on the sampled duration.
    # Keep the old left-to-right additions, including already-paid photos.
    terms=[]
    calls={"S":0,"D":0}
    current=s.at
    def transit(k,photo=True):
        nonlocal current,moves
        step=costs.travel(current,k)
        moves+=step
        current=k
        return step+(shot if photo else 0.)
    if mode!="later":
        terms.append((None,transit(goal),False,0.))
        inbound=tuple(k for k in inbound if k!=goal)
        # The stored survey is obtained and sent at D with a matching ID.
        if mode=="joint":
            forward=forward[1:]
        elif mode!="separate":
            raise ValueError("Unknown ordering")
        forward=(goal,)+forward
    for part in (forward,inbound):
        if not part:
            continue
        if current!=part[0]:
            terms.append((None,transit(part[0]),False,0.))
        for j,k in enumerate(part):
            if current!=k:
                raise AssertionError("Invalid suffix position")
            calls[k[0]]+=1
            role=0 if k[0]=="S" else 1
            if j+1==len(part):
                # No movement toward a still unknown condition. Require all
                # forward receipts before beginning the conditional tour.
                terms.append((role,0.,False,0.))
                continue
            dest=part[j+1]
            pressed=distance(costs.goals[k],costs.goals[dest])<=opt["leg_span"]
            if (mode=="joint" and j==0 and k==goal and not pressed
                    and distance(costs.goals[k],costs.goals[s.at])<=opt["leg_span"]):
                # An initially admitted return toward the already visited
                # checkpoint can overlap this read even when the next cannot.
                first=transit(s.at,False)
                terms.append((role,first+launch,True,transit(dest)))
            else:
                physical=transit(dest,not (mode=="separate" and dest==s.at))
                terms.append((role,physical+launch if pressed else physical,pressed,0.))
    terms.append((None,transit("H",False),False,0.))
    if not s.verified_finish:
        terms.append((0,shot,False,0.))
        calls["S"]+=1
    return terms,moves,calls


def evaluate(route,clocks):
    terms,moves,calls=route
    seconds=0.
    for role,body,overlap,extra in terms:
        if role is None:
            seconds+=body
        else:
            ask=clocks[role]
            seconds+=max(ask,body)+extra if overlap else ask+body
    return seconds,moves,calls


def price_route(s,goal,costs,opt,path,clocks,mode):
    return evaluate(itinerary(s,goal,costs,opt,path,mode,median(costs.shots)),clocks)


def decide(s,goal,costs,opt,method):
    """Paired continuation pricing after arrival. No future receipt is an input."""
    begin=perf_counter()
    proof=capacity(s,goal,opt)
    out=dict(selected="follow",why="joint-"+proof["why"],proof=proof,at=s.at,goal=goal)
    def finish():
        out["compute_s"]=perf_counter()-begin
        if out["compute_s"]>opt["compute_ms"]/1000:
            out.update(selected="follow",why="calculation-limit")
        return out
    if not proof["ok"]:
        return finish()
    if method!="flexed":
        if method=="without-history":
            out.update(selected="later",why="fixed-legal")
        else:
            out["why"]="follow-action"
        return finish()
    support=timing(costs,s.images,opt["min_rows"])
    if support is None:
        out["why"]="no-support"
        return finish()
    shot=median(costs.shots)
    routes=[tuple(itinerary(s,goal,costs,opt,path,mode,shot)
                  for mode in ("later","separate","joint")) for path in paths(s)]
    out["support"]=dict(rows=support["counts"],blocks=len(support["blocks"]),timeout=support["timeout"])
    paired={}
    scores={}
    def score(clocks,hazards):
        key=clocks,hazards["S"],hazards["D"]
        if key in scores:
            return scores[key]
        if clocks not in paired:
            paired[clocks]=[]
            for later,separate,joint in routes:
                a=evaluate(later,clocks)
                for ref in (separate,joint):
                    paired[clocks].append((a,evaluate(ref,clocks)))
        def exposure(v):
            ok=(1-hazards["S"])**v[2]["S"]*(1-hazards["D"])**v[2]["D"]
            return v[0]*ok+(1-ok)*s.remaining,1-ok
        delta=[]
        risk=[]
        for a,b in paired[clocks]:
            if max(a[0],b[0])>s.remaining or max(a[1],b[1])>s.motion_left:
                return -s.remaining,1.
            pa,ra=exposure(a)
            pb,rb=exposure(b)
            delta.append(pb-pa)
            risk.append(ra-rb)
        scores[key]=min(delta),max(risk)
        return scores[key]
    def profile(table):
        blocks=table["blocks"]
        estimates={c:score(c,table["timeout"]) for c in dict.fromkeys(blocks+[table["median"],table["local"]])}
        slow=sorted(blocks,key=sum,reverse=True)[:(len(blocks)+3)//4]
        values=dict(matched=sum(estimates[c][0] for c in blocks)/len(blocks),median=estimates[table["median"]][0],
                    slow=sum(estimates[c][0] for c in slow)/len(slow),local=estimates[table["local"]][0])
        return values,max(q for v,q in estimates.values())
    values,risk=profile(support)
    # One complete trajectory can supply multiple readings and a deadline
    # failure. Deleting that block must remove its exposure denominators,
    # status and durations together. Never refit on the active mission.
    if opt.get("stable_recourse"):
        drops=[]
        for name in support["names"]:
            table=timing(costs,s.images,opt["min_rows"],exclude=name)
            if not table:
                out["why"]="no-influence-support"
                return finish()
            if perf_counter()-begin>opt["compute_ms"]/1000:
                return finish()
            values_i,risk_i=profile(table)
            drops.append((min(values_i.values()),risk_i))
        values["held-out-run"]=min(g for g,_ in drops)
        risk=max(risk,max(q for _,q in drops))
        out["dropped_run_passes"]=sum(g-opt["compute_ms"]/1000>opt["margin"] and q<=0. for g,q in drops)
    gain=min(values.values())-opt["compute_ms"]/1000
    out.update(gains=values,gain_s=gain,risk_delta=risk,why="preserve")
    if gain>opt["margin"] and risk<=0.:
        out.update(selected="later",why="paired-bound")
    return finish()
def packet_eligible(before,now,opening,ledger,goal,packet,held,reply):
    """The two fresh judgments have equal standing, regardless of image order.

    Require the previously delegated on-return option and its continuing
    validity. A fresh positive alone releases its detail, never a right to
    postpone a requested visit. Both judgments must use this exact packet.
    """
    if (not before.order or not before.on_owed or not now.on_owed
            or before.order!=now.order or ledger.offer!=now.order or len(packet)!=2
            or not isinstance(goal,str) or not goal.startswith("D") or not held
            or ledger.conflict or ledger.violations or reply.get("report") is not None
            or (reply.get("action") or {}).get("type")!="move"
            or (reply.get("action") or {}).get("immediate") is True):
        return False
    keys={r.get("station") for r in packet}
    sources={r.get("image_id") for r in packet}
    if (len(keys)!=2 or len(sources)!=2 or None in sources or shell(goal) not in keys
            or not ledger.permits(goal) or goal in ledger.facts):
        return False
    for r in packet:
        k=r["station"]
        if (k not in now.order or k in opening or type(ledger.facts.get(k)) is not bool
                or r.get("field")!="cracked" or ledger.rows[k]["evidence_image_id"]!=r["image_id"]):
            return False
    image=held[0]
    at=image.get("key")
    return bool(at in now.order and at not in ledger.facts and at not in keys
                and image.get("epoch")==ledger.epoch and image.get("exposure")
                and image.get("data") and sha256(image["data"]).hexdigest()==image.get("sha256"))
