"""Verify a separate list of remaining jobs against a copy of the receiver.

Current image evidence is the sole source of new measurements. This
verifier neither interprets a proposed action nor releases any duty. It
recognizes exact site lists and a small, whole-message return reminder.
Unstructured evidence caveats and conditional prose are not parsed.
"""
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

from .dual_sensor import PairLedger
from .inspection import Inspection


@dataclass(frozen=True)
class Notice:
    asked: tuple
    left: tuple
    origin: str
    finish: bool


def terminal(text):
    """Recognize the entire clause; no extraction from unknown prose."""
    if type(text) is not str or not text or len(text)>100:
        return False
    # No control characters, line joining, Unicode folding or OCR correction.
    if not text.isprintable() or text!=text.strip():
        return False
    label=text.replace(" ","")
    if label.endswith("。"):
        label=label[:-1]
    for prefix in ("尚未","还未","未"):
        for verb in ("返回","回到"):
            for origin in ("起点","起点H","出发点","出发点H","H"):
                for heading in ("","并恢复原朝向","并恢复起始朝向","并恢复朝向"):
                    if label==prefix+verb+origin+heading:
                        return True
    return False


def normal_form(reply):
    if type(reply) is not dict or "records" not in reply or len(reply)!=2:
        return None
    field,=set(reply)-{"records"}
    item=reply[field]
    if field=="status":
        if type(item) is str and item.startswith("未完成：") and terminal(item[4:]):
            return (),True,"return"
        return None
    if field not in ("pending","remaining","未完成","未完成事项","incomplete"):
        return None
    if type(item) is not list or not 1<=len(item)<=9 or any(type(v) is not str for v in item):
        return None
    if len(set(item))!=len(item):
        return None
    finish=item[-1]=="H" or terminal(item[-1])
    return tuple(item[:-1] if finish else item),finish,"ids"


def witness(reply,questions,book,shown,now):
    """Accept no question that could have licensed its own input material."""
    form=normal_form(reply)
    if form is None:
        return None
    return checked_notice(reply,questions,book,shown,now,lambda _:form)


def checked_notice(reply,questions,book,shown,now,resolve):
    """Project only newly verified records, then check the entire residual."""
    if (type(reply) is not dict or not isinstance(book.schema,Inspection)
            or isinstance(book,PairLedger) or book.finish!="H" or book.violations or book.conflict
            or type(now) not in (int,float) or not isfinite(now)
            or not isinstance(questions,(tuple,list)) or not 1<=len(questions)<=4
            or type(shown) is not dict or not all(isinstance(v,dict) for v in shown.values())
            or type(reply.get("records")) is not list):
        return None
    prior={q.name for q in book.outstanding}
    if any(type(v) is not dict or set(v)!={"object_id","view","image_id","field"}
           or any(type(x) is not str or not x for x in v.values()) for v in questions):
        return None
    asked=tuple(q["view"] for q in questions)
    if (len(set(asked))!=len(asked) or not set(asked)<=prior or set(asked)&set(book.rows)
            or any(k not in book.sites for k in asked)
            or any(q["view"]!=q["object_id"] or q["field"]!=book.schema.name(q["view"])
                   or not book.permits(q["view"]) for q in questions)):
        return None
    for row in reply["records"]:
        if (type(row) is not dict or set(row)!={"object_id","facts","evidence_image_id"}
                or type(row["facts"]) is not dict or type(row["object_id"]) is not str):
            return None
    only=dict(records=reply["records"])
    if not PairLedger.matches_question(book,only,questions,shown):
        return None
    for pic in shown.values():
        a,b=pic.get("camera_begin"),pic.get("received")
        if (type(a) not in (int,float) or type(b) not in (int,float)
                or not 0<=a<=b<=now or not pic.get("sha256")):
            return None
    shadow=deepcopy(book)
    accepted=shadow.accept(only,shown,now)
    if (shadow.conflict or shadow.violations or sorted(accepted)!=sorted(asked)
            or set(shadow.rows)!=set(book.rows)|set(asked)):
        return None
    result=resolve(shadow)
    if result is None:
        return None
    sites,finish,kind=result
    left={q.name for q in shadow.outstanding}
    if (set(asked)&set(sites) or len(set(sites))!=len(sites)
            or set(sites)!=left or "H" in sites or (not left and not finish)
            or bool(shadow.permits("H"))!=bool(not left)):
        return None
    # The real controller will still need to accept the records, execute
    # all remaining jobs and independently verify its actual return home.
    return Notice(asked,tuple(sorted(left)),kind,finish)
