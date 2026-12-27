"""Task-scoped material revision notifications and common camera receipts.

The optional platform interface exposes (task digest, epoch, after) only.
Each value is an already observed local time. No class values, correct
answers, future service times or notification calendar are accepted.
"""
from hashlib import sha256
from dataclasses import dataclass,replace
from math import isfinite

from .evidence import Ledger,Photo,HEADINGS


class LostTask(RuntimeError):
    pass


def disturbed(book,previous,dispatched,at):
    """Did a notification touch material used in the current command?

    Revisions to an as-yet unseen item cannot revoke the first ordinary
    move to collect that item. Use actual source exposure, not pose or the
    time the program happened to poll. Also cover a dependent lost field.
    """
    if book.unbound or book.conflict or previous-set(book.facts):
        return True
    for name,stamp in book.after.items():
        if stamp<=at.get(name,-1.) or name in book.facts:
            continue
        item=book.contract.fields[name]
        if any(book.photos[p].view==item.view and
               (book.photos[p].began if book.photos[p].began is not None
                else book.photos[p].clock)<=stamp for p in dispatched):
            return True
    return False


def one_missing(book,questions):
    """A bounded one-question repair must not schedule an unasked sibling."""
    if book.conflict or book.unbound:
        return None
    missing=[q for q in book.contract.remaining(book.facts) if q.name in questions]
    if len(missing)!=1 or missing[0].view not in HEADINGS:
        return None
    item=missing[0]
    if not all(item.permits(p,book.facts) for p in ("photo","move","read")):
        return None
    return item


@dataclass(frozen=True)
class Recovery:
    """The same bounded remeasurement service for each camera client.

    Only a previously exercised, independent reading can be renewed. If
    another issued reading was omitted it already consumes the sole retry.
    """
    generation: int
    due: tuple
    retries: int

    @classmethod
    def begin(cls,book,allowed):
        todo=book.contract.remaining(book.facts)
        changed=[q for q in todo if q.name in book.after and any(
                 p.view==q.view and p.clock<=book.after[q.name] for p in book.photos.values())]
        if (len(changed)!=1 or not 1<=len(todo)<=2 or book.conflict or book.unbound
                or any(q.name not in allowed or q.gate or q.report_gate or q.view not in HEADINGS
                       for q in todo) or len(set(q.view for q in todo))!=len(todo)):
            return None
        ordered=(changed[0],)+tuple(q for q in todo if q!=changed[0])
        return cls(book.generation,ordered,2-len(ordered))

    def accept(self,book):
        if (self.generation!=book.generation or book.unbound or book.conflict or not self.due):
            raise LostTask("Recheck not bound to active state")
        first=self.due[0]
        if first.name not in book.facts:
            if not self.retries:
                raise LostTask("Recheck allowance exhausted")
            return replace(self,retries=self.retries-1)
        due=tuple(q for q in self.due[1:] if q.name not in book.facts)
        if set(due)!=set(book.contract.remaining(book.facts)):
            raise LostTask("Outstanding obligations changed")
        return replace(self,due=due)

    def admits(self,book,here,slots,remaining,limits):
        if (not self.due or self.generation!=book.generation or book.conflict or book.unbound
                or here not in HEADINGS or book.contract.finish not in HEADINGS
                or set(self.due)!=set(book.contract.remaining(book.facts))):
            return False
        route=(here,)+tuple(q.view for q in self.due)+(book.contract.finish,)
        photos=len(self.due)+self.retries
        movements=sum(abs(HEADINGS[a]-HEADINGS[b]) for a,b in zip(route,route[1:]))
        required=movements*limits["turn_limit"]+photos*(limits["shutter_limit"]+limits["service_limit"])
        required+=(photos+len(route))*limits["check_limit"]
        return slots>=photos and remaining>required


class Notices:
    def __init__(self,backend,ledger,task,log):
        self.backend=backend
        self.ledger=ledger
        self.task=sha256(task.encode()).hexdigest()
        self.log=log
        if not ledger or not ledger.epoch or not callable(getattr(backend,"evidence_scene_epoch",None)):
            raise LostTask("No established revision scope")

    @classmethod
    def bind(cls,backend,ledger,task,log):
        if not callable(getattr(backend,"evidence_updates",None)):
            return None
        return cls(backend,ledger,task,log)

    def refresh(self,now):
        l=self.ledger
        event=self.backend.evidence_updates()
        if (type(event) is not dict or set(event)!={"epoch","task","after"}
                or event["task"]!=self.task or self.backend.evidence_scene_epoch()!=l.epoch):
            l.disconnect()
            raise LostTask("Changed mission or scene")
        before=l.generation
        lost=l.revise(event["after"],now,event["epoch"])
        if lost is None:
            raise LostTask("Unbound update or changed scene")
        if l.generation!=before:
            self.log("material-revised",observed=now,generation=l.generation,
                     changed_after=dict(l.after),withdrawn=lost,retained=sorted(l.facts))
        return l.generation

    def rows(self,subset=None):
        book=self.ledger
        return [dict(object_id=q.name,evidence_image_id=book.sources[q.name][0],
                     facts={"visible":book.facts[q.name]}) for q in book.contract.work
                if q.name in book.facts and (subset is None or q.name in subset)]

    def payload(self,data,now):
        """Replace stale working records with live ones, retaining the raw log."""
        ledger=self.ledger
        if (self.task!=sha256(data.get("authorized_task","").encode()).hexdigest() or ledger.unbound):
            raise LostTask("Unmatched instruction")
        if not ledger.generation:
            return data
        valid={}
        for image in data.get("view_history",()):
            photo=ledger.photos.get(image["image_id"])
            if photo:
                valid[photo.name]=[q.name for q in ledger.contract.work if ledger.usable(photo,q,now)
                                   and q.permits("read",ledger.facts)]
        # Old prose, plans and skipped operations are not independent
        # sources. The current command remains the model's decision.
        note=dict(confirmed=list(ledger.facts),needed=[q.name for q in ledger.contract.remaining(ledger.facts)],
                  permitted_sources=valid,after=dict(ledger.after))
        return dict(data,records=self.rows(),memory="",recent_actions=[],current_evidence=note,
                    last_tool_feedback="现场有更新，仅使用 current_evidence 仍许可的来源。缺项请重新观察。")

    def admit(self,report,pose,now):
        self.refresh(now)
        return (pose==self.ledger.contract.finish and self.ledger.report_ready(report,now=now))


def baseline_watch(robot,spec,task,log):
    if not callable(getattr(robot,"evidence_updates",None)):
        return None
    if not spec or not callable(getattr(robot,"evidence_scene_epoch",None)):
        raise LostTask("No observable scene version")
    return Notices(robot,Ledger(spec,robot.evidence_scene_epoch()),task,log)


def baseline_open(watch,params,attachments,now):
    """All paper interpreters see notices through the same attachment check."""
    book=watch.ledger
    watch.refresh(now)
    info=params.get("view_history",[])
    if len(info)!=len(attachments) or len(info)>4:
        raise LostTask("Unknown attachment group")
    photos=[]
    for meta,attachment in zip(info,attachments):
        digest=sha256(attachment["data"]).hexdigest()
        if meta["capture_ros"]>now or not isfinite(meta["capture_ros"]):
            raise LostTask("Unreceived exposure")
        photos.append(Photo(meta["image_id"],meta["view"],digest,meta["capture_ros"],book.epoch,
                            began=meta.get("camera_begin")))
    bound=book.bind(photos,now,book.epoch)
    if not bound:
        raise LostTask("Unbound camera")
    for q in params.get("question_photos",()):
        field=book.contract.fields.get(q["name"])
        if (not field or q["name"] not in bound["allowed"]
                or not book.usable(book.photos.get(q["image_id"]),field,now)
                or q["image_id"] not in bound["attachments"]):
            return None
    return bound,watch.payload(params,now)
