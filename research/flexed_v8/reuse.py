"""Satisfy an idempotent single-run sensor query with an accepted, live claim.

Not a transport cache. Resolve only the public read skill on a contract
which explicitly allows a single measurement to serve repeated lookups.
A confirmation, new exposure, changed task, new epoch or missing binding
always requires its own normal path. Never rewrite an original packet.
"""
from dataclasses import dataclass
from hashlib import sha256
from json import dumps,loads

from .attachments import shown_ids


def identity(row):
    return dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))


@dataclass(frozen=True)
class Accepted:
    call: int
    epoch: str
    token: str
    image: str
    digest: str
    site: str
    field: str
    observation: str
    received: float


def live(r,*,accepting=False):
    return (getattr(r,"single_measurement",False) and r.dual_reader and r.typed_camera and r.timing_scope
            and r.timing_scope==r.original_measurement_scope and r.timing_scope.reusable is True
            and r.epoch==r.ledger.epoch and r.fresh()
            and (accepting or not (r.pending_confirmation or r.confirming or r.owed_rechecks))
            and not r.ledger.violations and not r.ledger.conflict
            and r.scene["catalog"]["scene_conditions"].get("dynamic") is False)


def remember(r,number,received,result,accepted,shown):
    """Only observed records from the actual response accepted by the ledger."""
    # A successful recheck may be ingested while its outer guard is
    # clearing. Lookups remain forbidden until the guard is clear.
    if not live(r,accepting=True):
        return
    for site in accepted:
        r.received_evidence.pop(site,None)
        row=r.ledger.rows.get(site)
        if not row or type(result) is not dict or type(result.get("records")) is not list:
            continue
        matches=[item for item in result["records"] if type(item) is dict and item.get("object_id")==site]
        if len(matches)!=1 or identity(row)!=identity(matches[0]):
            continue
        field=r.inspection.name(site)
        key=row.get("evidence_image_id")
        meta=shown.get(key)
        if (not meta or meta.get("key")!=site or meta.get("epoch")!=r.epoch
                or set(row.get("facts",{}))!={field} or not r.ledger.permits(site)
                or not 0<=meta["camera_begin"]<=meta["received"]<=received):
            continue
        names=[k for k,v in r.flight.frames.items() if v is meta]
        if len(names)==1:
            r.received_evidence[site]=Accepted(number,r.epoch,names[0],key,meta["sha256"],site,
                                                field,identity(row),received)


def match(r,data,images,*,number,require_new=False):
    """All or none. The unmodified skill must still see the original facts."""
    if require_new or not live(r) or not r.timing_scope.applies(data.get("authorized_task"),r):
        return ()
    qs=data.get("question_photos") or ()
    ids=shown_ids(data)
    if not (1<=len(qs)==len(images)==len(ids)==len(set(ids))<=4):
        return ()
    views=[q["view"] for q in qs]
    if len(set(views))!=len(qs) or [q["image_id"] for q in qs]!=ids:
        return ()
    if len(qs)>1 and not r.timing_scope.combine:
        return ()
    # Both clients use the original public question constructor. The
    # wire adapter expands the canonical typed field in a later step.
    from .mobile_baselines import probe_questions
    expected=getattr(r.inspection,"questions",probe_questions)(views,ids)
    if qs!=expected:
        return ()
    proven=[]
    for k,key,image in zip(views,ids,images):
        record=r.received_evidence.get(k)
        if (record is None or key!=record.image or record.epoch!=r.epoch or not 0<record.call<=number
                or not r.ledger.permits(k) or k!=record.site or r.inspection.name(k)!=record.field
                or not key.startswith("onboard_") or not key[8:].isalnum()
                or record.observation!=identity(r.ledger.rows.get(k))
                or [identity(x) for x in data.get("records",()) if x.get("object_id")==k]!=[record.observation]
                or sha256(image["data"]).hexdigest()!=record.digest):
            return ()
        raw=r.flight.frames.get(record.token)
        if not raw or raw.get("key")!=k or raw.get("epoch")!=r.epoch or raw.get("sha256")!=record.digest:
            return ()
        path=r.root/(key+".json")
        picture=r.root/(key+".jpg")
        if not path.is_file() or not picture.is_file():
            return ()
        meta=loads(path.read_text(encoding="utf8"))
        if (meta.get("exposure")!=record.token or meta.get("image_id")!=key
                or any(meta.get(x)!=raw.get(x) for x in ("key","epoch","received","camera_begin","after",
                                                            "ros_stamp","sha256","position","yaw"))
                or not raw["ros_stamp"]>raw["after"] or raw["received"]>record.received
                or sha256(picture.read_bytes()).hexdigest()!=record.digest):
            return ()
        proven.append(record)
    return tuple(proven) if live(r) else ()
