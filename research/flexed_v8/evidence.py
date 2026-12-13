"""Ordinary-model work offers, per-field permissions and receipt-scoped evidence.

The compatibility parser is a veto for a bounded set of explicit inspection
contracts. It cannot propose a schedule, supply the model with an answer,
or authorize an intervention without an actual earlier model proposal.
"""
from dataclasses import dataclass
from math import atan2, cos, sin, pi
from research.flexible_scheduling.natural_frontier import discover, UNCONDITIONAL

HEADINGS={"正面":0,"左侧":1,"右侧":-1}
VIEWS={"front":"正面","left":"左侧","right":"右侧","side":"侧面"}


def heading(yaw,origin,degrees=90):
    for v,n in HEADINGS.items():
        delta=yaw-origin-pi*n*degrees/180
        if abs(atan2(sin(delta),cos(delta)))<.02:
            return v
    return None


@dataclass(frozen=True)
class Photo:
    name: str
    view: str
    digest: str
    clock: float
    epoch: str
    quality: bool = True
    subjects: tuple = ()
    expires: float = float("inf")
    source: str = "onboard"

    def usable(self,subject,view,epoch,now,after=0.,digest=None):
        return (self.source=="onboard" and self.epoch==epoch and self.quality and bool(self.digest)
                and self.view==view and (not self.subjects or subject in self.subjects)
                and 0<=after<=self.clock<=now<=self.expires and (digest is None or digest==self.digest))


@dataclass(frozen=True)
class Requirement:
    name: str
    view: str
    gate: tuple = ()                 # (prior field name, desired boolean)
    report_gate: tuple = ()
    allow_early: bool = False
    fresh_after: float = 0.

    def permits(self,phase,facts):
        gate=(self.report_gate or self.gate) if phase=="report" else self.gate
        if phase not in ("move","photo","read","report"):
            return False
        if not gate:
            return True
        if phase in ("move","photo") and self.allow_early and gate[0] not in facts:
            return True
        return facts.get(gate[0]) is gate[1]


@dataclass(frozen=True)
class Contract:
    work: tuple
    finish: str

    @property
    def fields(self):
        return {q.name:q for q in self.work}

    def required(self,facts):
        status={}
        for q in self.work:
            if not q.gate:
                status[q.name]=True
            elif status.get(q.gate[0]) is False:
                status[q.name]=False
            elif status.get(q.gate[0]) is True and type(facts.get(q.gate[0])) is bool:
                status[q.name]=facts[q.gate[0]] is q.gate[1]
            else:
                status[q.name]=None
        return status

    def remaining(self,facts):
        active=self.required(facts)
        return [r for r in self.work if r.name not in facts and active[r.name] is not False]

    def covered(self,facts):
        active=self.required(facts)
        return not self.remaining(facts) and all(active[r.name] is False or not r.report_gate
               or r.report_gate[0] in facts for r in self.work)


def inspect_contract(task,degrees_per_turn=90):
    """Conservative verifier. Unknown scopes and compound gates stay with GPT."""
    plan=discover(task)
    if plan is None or len(plan.fields)>8 or len(set(f.name for f in plan.fields))!=len(plan.fields):
        return None
    if not 0<degrees_per_turn<=90:
        return None
    mapping={}
    for view,degrees,allowed in plan.viewpoints:
        if degrees not in (0,-degrees_per_turn,degrees_per_turn):
            return None
        mapping[view]=next(k for k,n in HEADINGS.items() if degrees_per_turn*n==degrees)
    work=[]
    for q in plan.fields:
        if len(q.views)!=1:
            return None
        gates=[]
        for guard in (q.any_of,q.required_if):
            if guard==UNCONDITIONAL:
                gates.append(())
            elif len(guard)==1 and len(guard[0])==1:
                i,target=guard[0][0]
                if i>=len(work) or type(target) is not bool:
                    return None
                gates.append((work[i].name,target))
            else:
                return None
        work.append(Requirement(q.name,mapping[q.views[0]],gates[0],gates[1],plan.capture_granted(q.views[0])))
    return Contract(tuple(work),mapping[plan.finish])


def proposals(reply,contract):
    """An instruction-matched proposal is actionable only after its receipt."""
    accepted=[]
    if contract is not None and isinstance(reply,dict) and isinstance(reply.get("work"),list):
        for row in reply["work"][:12]:
            if not isinstance(row,list) or len(row) not in (2,4) or type(row[0]) is not str:
                continue
            declared=contract.fields.get(row[0])
            if not declared or row[1]!=declared.view or tuple(row[2:])!=declared.gate:
                continue
            if len(row)==4 and type(row[3]) is not bool:
                continue
            if declared not in accepted:
                accepted.append(declared)
    return tuple(accepted)


def view_of_image(payload,image_id,origin):
    views=[v for v in payload["view_history"] if v["image_id"]==image_id]
    return heading(views[0]["yaw"],origin) if len(views)==1 else None


class Ledger:
    def __init__(self,contract,epoch):
        self.contract=contract
        self.epoch=epoch
        self.facts={}
        self.photos={}
        self.sources={}
        self.conflict=set()
        self.receipts=[]
        self.offers=set()
        self.unbound=False

    def bind(self,items,now,epoch):
        if epoch!=self.epoch:
            self.unbound=True
            self.facts.clear()
            self.offers.clear()
            self.photos.clear()
            self.sources.clear()
            return None
        pinned={}
        for photo in items:
            prev=self.photos.get(photo.name)
            if prev and prev!=photo:
                self.unbound=True
                return None
            self.photos[photo.name]=photo
            pinned[photo.name]=photo.digest
        self.expire(now)
        released=tuple(q.name for q in self.contract.work if q.permits("read",self.facts))
        return {"epoch":epoch,"at":now,"allowed":released,"attachments":pinned}

    def expire(self,now):
        for name,(image,_) in list(self.sources.items()):
            q=self.contract.fields[name]
            if (not self.photos[image].usable(name,q.view,self.epoch,now,q.fresh_after)
                    or not q.permits("read",self.facts)):
                self.sources.pop(name)
                self.facts.pop(name,None)

    def accept(self,receipt,reply,now,epoch):
        if (not receipt or receipt["epoch"]!=epoch or epoch!=self.epoch or self.unbound
                or now<receipt["at"]):
            self.unbound=True
            self.facts.clear()
            self.offers.clear()
            return []
        self.expire(now)
        self.offers.update(proposals(reply,self.contract))
        entries=[]
        rows=reply.get("records",[]) or []
        report=reply.get("report") or {}
        if isinstance(report,dict):
            rows=list(rows)+list(report.get("records",[]) or [])
        for row in rows:
            if not isinstance(row,dict) or not isinstance(row.get("facts"),dict):
                continue
            name,image,v=row.get("object_id"),row.get("evidence_image_id"),row["facts"].get("visible")
            if not isinstance(name,str) or not isinstance(image,str) or type(v) is not bool:
                continue
            q=self.contract.fields.get(name)
            photo=self.photos.get(image)
            if (q is None or name not in receipt["allowed"] or image not in receipt["attachments"]
                    or not photo or not photo.usable(name,q.view,epoch,now,q.fresh_after,
                                                     receipt["attachments"][image])
                    or photo.clock>receipt["at"] or not q.permits("read",self.facts)):
                continue
            if name in self.facts and v is not self.facts[name]:
                self.conflict.add(name)
                self.facts.pop(name)
                self.sources.pop(name,None)
            if name not in self.conflict:
                self.sources[name]=(image,now)
                self.facts[name]=v
                entries.append(name)
        self.expire(now)
        entries=sorted(set(entries)&self.facts.keys())
        self.receipts.append({**receipt,"returned":now,"accepted":entries,"conflicts":sorted(self.conflict)})
        return entries

    def active(self):
        if self.unbound or self.conflict:
            return []
        return [r for r in self.contract.remaining(self.facts) if r in self.offers]

    def report_ready(self,report):
        if (self.unbound or self.conflict or not self.contract.covered(self.facts)
                or not isinstance(report,dict) or report.get("outcome")!="accepted"):
            return False
        expected={q.name for q in self.contract.work if q.permits("report",self.facts)}
        seen=set()
        for row in report.get("records",[]):
            if not isinstance(row,dict):
                return False
            name=row.get("object_id")
            if (name not in expected or name in seen or self.facts.get(name) is None
                    or (row.get("facts") or {}).get("visible") is not self.facts[name]
                    or self.sources[name][0]!=row.get("evidence_image_id")):
                return False
            seen.add(name)
        return seen==expected
def pending_mentions(contract,facts,reply,accepted,view):
    """Proposals from the unmodified controller's own short task memory.

    Ground mentions, never facts or permissions. Only a record that has just
    released a second read of the held source can open this two-work-item
    scope. Require exact unique subject mentions for *all* remaining work,
    and a single explicit off-source destination consistent with the task.
    A summary never establishes a field, a gate or completion on its own.
    """
    if (not contract or not accepted or view not in HEADINGS or not isinstance(reply,dict)
            or not isinstance(reply.get("action"),dict) or reply["action"].get("type")!="record"
            or reply.get("report") or "work" in reply):
        return ()
    memo=reply.get("memory")
    if (not isinstance(memo,str) or not 0<len(memo)<=1500
            or not any(x in memo for x in ("待","尚未","剩余","还需","仍需","接下来","下一步"))
            or any(x in memo for x in ("取消","跳过","放弃","不用","无需","不得","禁止","不再",
                                              "拒绝","不允许","已完成","查完"))):
        return ()
    tasks=contract.remaining(facts)
    if (len(tasks)!=2 or not all(t.name in memo and t.gate==t.report_gate and not t.fresh_after
                                 and t.permits("read",facts) for t in tasks)
            or any(a.name in b.name for a in tasks for b in contract.work if a!=b)):
        return ()
    source=[w for w in tasks if w.view==view]
    other=[w for w in tasks if w.view!=view]
    if len(source)!=1 or len(other)!=1:
        return ()
    gate=source[0].gate
    destination=other[0]
    if (not gate or gate[0] not in accepted or destination.view!=contract.finish
            or destination.gate or not destination.allow_early
            or {direction for direction in HEADINGS if direction!=view and direction in memo}!={destination.view}):
        return ()
    return tuple(tasks)
