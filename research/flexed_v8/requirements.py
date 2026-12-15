"""Optional work offered by GPT. No task identifier, oracle, action or permission.

The caller admits only identity-bound observations already accepted by the
instrumented ledger. A closed roster needs independent coverage evidence.
The result can suggest unfinished work. It cannot authorize a movement, a
reading, a report, or the omission of a mandatory site.
"""
from dataclasses import dataclass
from math import isfinite
import operator


TYPES = dict(cracked=bool, temperature=float, box_count=int, order_count=int,
             vehicle_present=bool, restricted=bool, color=str, blocked=bool,
             extinguisher_present=bool)
COMPARE = {"=":operator.eq,"!=":operator.ne,">":operator.gt,
           "<":operator.lt,">=":operator.ge,"<=":operator.le}
EXTREME = {"min":min,"max":max}


def valid(name, value):
    kind = TYPES.get(name)
    if kind is float:
        return type(value) in (int,float) and abs(value)<1e100 and isfinite(value)
    if kind is int:
        return type(value) is int and value>=0
    if kind is str:
        return type(value) is str and value.isalpha() and value.isascii() and value.islower()
    return kind is bool and type(value) is bool


def _identity(name, text, tail=""):
    if type(name) is not str or not name or not name.isascii() or not all(
            x.isalnum() or x in "-_" for x in name):
        return False
    # Bound a literal ID, not a prefix of a different user-supplied ID.
    def boundary(ch):
        return not ch.isascii() or not (ch.isalnum() or ch in "-_")
    padded=" "+text+" "
    return any(padded.startswith(name+tail,i) and boundary(padded[i-1])
               and boundary(padded[i+len(name)]) for i in range(1,len(text)+1))


@dataclass(frozen=True)
class Progress:
    selected: tuple
    rejected: tuple
    pending: tuple
    needs: tuple
    known_scope: bool
    conflicts: tuple

    @property
    def settled(self):
        return self.known_scope and not (self.pending or self.conflicts)


@dataclass(frozen=True)
class Goal:
    """Conjunctions, named subjects, supplied quantities and global extrema."""
    target: object
    fields: tuple
    tests: tuple
    rank: tuple
    orders: tuple

    @classmethod
    def parse(cls, proposal, text):
        if (not isinstance(proposal,dict)
                or set(proposal)!={"target","fields","tests","rank","orders"}
                or not isinstance(text,str) or not text.strip()):
            raise ValueError("Incomplete or extraneous fields")
        target=proposal["target"]
        if target is not None and not _identity(target,text):
            raise ValueError("Target absent from instruction")
        fields=proposal["fields"]
        if (not isinstance(fields,list) or not fields
                or any(not isinstance(f,str) or f not in TYPES for f in fields)
                or len(set(fields))!=len(fields)):
            raise ValueError("Unknown or duplicate requirements")
        tests=proposal["tests"]
        if not isinstance(tests,list) or len(tests)>2*len(fields):
            raise ValueError("Malformed conditions")
        predicates=[]
        for term in tests:
            if not isinstance(term,list) or len(term)!=3:
                raise ValueError("Condition arity")
            field, op, rhs=term
            if (field not in fields or not isinstance(op,str) or op not in COMPARE
                    or TYPES[field] in (str,bool) and op not in ("=","!=")):
                raise ValueError("Condition type or operation")
            if rhs=="order_count":
                if field!="box_count" or rhs not in fields:
                    raise ValueError("Mismatched reference")
            elif not valid(field,rhs):
                raise ValueError("Invalid comparison value")
            predicates.append(tuple(term))
        rank=proposal["rank"]
        if rank is not None and (
            target is not None or predicates or not isinstance(rank,list) or len(rank)!=2
            or rank[0] not in fields or TYPES[rank[0]] not in (int,float)
            or not isinstance(rank[1],str) or rank[1] not in EXTREME):
            raise ValueError("Ambiguous comparison scope")
        orders=proposal["orders"]
        if (not isinstance(orders,dict) or bool(orders)!=("order_count" in fields)
                or any(not _identity(i,text) or not valid("order_count",v) for i,v in orders.items())
                or target and orders and target not in orders):
            raise ValueError("Missing or extraneous supplied quantity")
        # Bind the paired literal, never infer a quantity from another object.
        # This validates the public generator's order format. Other formats
        # remain with GPT and cannot release any work through this interface.
        if any(not _identity(i,text,"需要"+str(v)+"箱") for i,v in orders.items()):
            raise ValueError("Unbound supplied quantity")
        return cls(target,tuple(sorted(fields)),tuple(predicates),tuple(rank or ()),
                   tuple(sorted(orders.items())))

    @property
    def sensed(self):
        return tuple(f for f in self.fields if f!="order_count")

    def progress(self, roster, admitted, *, closed=False):
        """admitted contains (identity, field, value, exposure) from the caller.

        False and zero are real measurements. Missing facts never count as
        negatives. Conflicts block settlement even if a different conjunct
        could have excluded an object. Discard unrelated fields, never use
        reported order quantities as observations.
        """
        roster=tuple(roster)
        if (any(type(k) is not str or not k for k in roster)
                or len(roster)!=len(set(roster)) or type(closed) is not bool):
            raise ValueError("Invalid roster")
        scope=(self.target,) if self.target else roster
        present=set(roster)
        known=(self.target in present if self.target else bool(roster) and closed)
        values={k:{} for k in scope}
        conflicts=set()
        for i,field,value,picture in admitted:
            if i not in present or i not in values or field not in self.sensed:
                continue
            if type(picture) is not str or not picture.strip() or not valid(field,value):
                continue
            if field in values[i] and value!=values[i][field]:
                conflicts.add((i,field))
            else:
                values[i][field]=value
        for i,field in conflicts:
            values[i].pop(field,None)
        for i,qty in self.orders:
            if i in values and i in present:
                values[i]["order_count"]=qty
        best=None
        if self.rank and known:
            field,direction=self.rank
            if all(field in v for v in values.values()):
                best=EXTREME[direction](v[field] for v in values.values())
        chosen,excluded,open_items,needs=[],[],[],[]
        for i,v in values.items():
            out=False
            for field,op,rhs in self.tests:
                other=v.get(rhs) if rhs=="order_count" else rhs
                if field in v and other is not None and not COMPARE[op](v[field],other):
                    out=True
            if self.rank and best is not None and v[self.rank[0]]!=best:
                out=True
            missing=tuple(f for f in self.fields if f not in v)
            if any(k==i for k,_ in conflicts):
                open_items.append(i)
                needs.append((i,missing))
            elif out:
                excluded.append(i)
            elif missing or self.rank and best is None or i not in present:
                open_items.append(i)
                if missing:
                    needs.append((i,missing))
            else:
                chosen.append(i)
        return Progress(tuple(chosen),tuple(excluded),tuple(open_items),tuple(needs),
                        known,tuple(sorted(conflicts)))
