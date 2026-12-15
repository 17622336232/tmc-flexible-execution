"""Verify a returned typed measurement condition against the public camera.

Only a complete parse is usable. The grammar contains measurement operators,
receipt timing and reading effects, never object names, thresholds, mission
IDs or particular locations. It cannot issue or relax physical permissions.
"""
from dataclasses import dataclass
import re
from unicodedata import normalize

from .inspection import KINDS


@dataclass(frozen=True)
class Guard:
    source: str
    comparison: str
    value: object

    def canonical(self):
        """The two non-strict variants are equalities over integer counts."""
        if type(self.value) is int:
            op,value=self.comparison,self.value
            if op=="le":
                op,value="lt",value+1
            if op=="ge":
                op,value="gt",value-1
            if op=="lt" and value==1:
                op,value="eq",0
            return Guard(self.source,op,value)
        return self


_OPERATORS={
    "lt":("<","小于","少于","不足","低于"),
    "le":("<=","≤","小于等于","不超过","至多"),
    "gt":(">","大于","多于","超过","高于"),
    "ge":(">=","≥","大于等于","不少于","至少"),
    "eq":("=","==","等于","恰为"),
}
_SYMBOLS={v:k for k,values in _OPERATORS.items() for v in values}
_OP="|".join(re.escape(k) for k in sorted(_SYMBOLS,key=len,reverse=True))
_READ="(?:读取|判读|抄写|记录|核实|核对|识别)"
_SENSE="(?:判读|判断|确认|读数)"
_VIEW="(?:近照|照片|图像|复核图|材料)"


def word(s):
    return normalize("NFKC",s).strip().casefold()


def field_token(name):
    return r"[ _]+".join(re.escape(piece) for piece in name.casefold().split("_"))


def structured(data,schema):
    if set(data)!={"field","op","value"} or data.get("field")!=schema.first:
        return None
    op=data.get("op")
    if type(op) is not str:
        return None
    op=_SYMBOLS.get(op,op)
    return Guard(schema.first,op,data["value"])


def sentence(text,schema):
    """One measured field, one comparator and optionally one read effect.

    There is deliberately no arbitrary-text capture, substring matching,
    action inference, general negation rewriting or permissive trailing text.
    Whitespace cannot join two numbers into a different threshold.
    """
    s=word(text)
    if not s or any(c in s for c in ("\n","\r","\t","\x00")):
        return None
    field=field_token(schema.first)
    second=field_token(schema.second)
    # Parentheses of an explicitly typed total-row operation are required.
    aggregate=re.fullmatch(r"(all_min|all_max) *\( *"+field+r" *\)",s)
    if aggregate:
        return Guard(schema.first,aggregate[1],None)
    front=r"(?:(?:对应|同一处|该处)? *sn *(?:的)? *)?"
    back=r"(?:(?:对应|同一处|该处)? *dn *(?:的)? *)?"
    receipt=rf"(?:已?{_SENSE}(?:返回|完成|确认)(?:且|后)?)?"
    target=rf"(?:时|后)? *[,：:]? *(?:才|则|只)?{_READ} *{back}{second}"
    # An optional negative branch may only withhold the same kind of
    # material. A movement/capture, different object or positive alternative
    # cannot be made safe by ignoring the end of the sentence.
    forbidden=rf"(?:发送|{_READ})"
    deny=rf"(?:[;,] *否则 *(?:不|禁止|不得){forbidden}(?:(?:或|和|、){forbidden})? *(?:该|对应的)?{_VIEW})?"
    pattern=(rf"(?:若|当|仅当|仅在)? *{front}{field} *{receipt} *(?P<op>{_OP}) *"
             rf"(?P<val>0|[1-9][0-9]{{0,8}}|true|false|真|假)(?: *{target}{deny})?[。.]?")
    match=re.fullmatch(pattern,s)
    if not match:
        return None
    raw=match["val"]
    value=int(raw) if raw.isascii() and raw.isdigit() else raw in ("true","真")
    return Guard(schema.first,_SYMBOLS[match["op"]],value)


def verified(condition,schema):
    """Return a diagnostic kind only when the same typed guard is proved."""
    if not hasattr(schema,"limit") or schema.first not in KINDS or schema.second not in KINDS:
        return None
    if type(condition) is dict:
        term=structured(condition,schema)
        kind="typed"
    elif type(condition) is str and 0<len(condition)<=256:
        if condition==schema.rule:
            return "literal"
        term=sentence(condition,schema)
        kind="expression"
    else:
        return None
    if not term or type(term.value) is not type(schema.limit):
        return None
    if term.comparison in ("all_max","all_min"):
        if term.value is not None or not schema.collective:
            return None
    elif (term.comparison not in _OPERATORS or KINDS[schema.first] not in (int,bool)
          or type(term.value) is int and not 0<=term.value<10**9
          or type(term.value) is bool and term.comparison!="eq"):
        return None
    expected=Guard(schema.first,schema.op,schema.limit).canonical()
    return kind if term.canonical()==expected else None
