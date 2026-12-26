"""One paid-from-the-existing-limit clarification for a read-only observation.

No text from the first answer grants a fact, drives a motion, or reaches a
second prompt. Unknown envelopes go to the ordinary controller. Reuse
exactly the already issued questions, bytes and order. No transport retries.
"""
from dataclasses import dataclass
from .inspection import Inspection
from .scalar_read import validated


@dataclass(frozen=True)
class Pending:
    first: int
    signature: tuple
    values: tuple


def signature(questions,shown):
    return tuple((q["view"],q["field"],q["image_id"],shown[q["image_id"]]["sha256"],
                  shown[q["image_id"]]["epoch"]) for q in questions)


def pending(schema,questions,reply,shown,call):
    """Recognise only a complete typed measurement with inert status fields.

    A list of outstanding items is *never* used as a controller action or
    an observation. Do not convert cancellations, commands, uncertainty or
    a malformed field to a new spend. Unknown shapes fail closed.
    """
    if (not isinstance(schema,Inspection) or not questions or not isinstance(reply,dict)
            or len({q["field"] for q in questions})!=1
            or {q["image_id"] for q in questions}!=set(shown) or len(shown)!=len(questions)):
        return None
    extras=set(reply)-{"records"}
    if not extras or extras-{"status","未完成","未完成事项","remaining","pending"}:
        return None
    if "status" in extras and reply["status"] not in ("未完成","incomplete","unfinished"):
        return None
    for key in extras-{"status"}:
        notes=reply[key] if type(reply[key]) is list else [reply[key]]
        if not 1<=len(notes)<=16:
            return None
        # Additional vetoes only. Never derive positive authority from prose.
        for note in notes:
            if (type(note) is not str or not 0<len(note.strip())<=500 or
                    any(k in note.casefold() for k in ("stop","cancel","abort","halt","immediate",
                          "停止","终止","取消","暂停","中止","撤销","立即","禁止","不确定","看不清","无法辨认",
                          "uncertain","unreadable","conflict","{","}"))):
                return None
    facts=validated(schema,questions,{"records":reply.get("records")})
    if not facts or len(facts)!=len(questions):
        return None
    return Pending(call,signature(questions,shown),tuple(facts[q["view"]] for q in questions))


def exact(token,questions,shown,number):
    return (token.first+1==number and set(shown)=={q["image_id"] for q in questions}
            and token.signature==signature(questions,shown))


def differences(token,questions,values):
    if not values or len(values)!=len(questions) or len(questions)!=len(token.values):
        return None
    return {q["view"] for q,old in zip(questions,token.values)
            if type(values[q["view"]])!=type(old) or values[q["view"]]!=old}
