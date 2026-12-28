"""Recognize a closed measurement routine already present in an accepted plan.

This transformer takes an existing validated behavior tree, a public task
and a signed timing scope. It cannot invent a task, action, grouping,
declaration or visibility predicate. Unsupported trees stay with their
existing interpreter. The observer and final grader are unchanged.
"""
from hashlib import sha256
from research.flexed_v8.dual_sensor import opposite
from research.flexed_v8.filter_proof import verify
from research.flexed_v8.inspection import Inspection
from research.flexed_v8.relation_terms import verified


def leaf(node,tag,site=None):
    attrs={} if site is None else {"name":site}
    return node.tag==tag and node.attrib==attrs and not len(node)


def batch_contract(tree):
    if (tree.tag!="Sequence" or tree.attrib or len(tree)!=11 or
        any((v.text or "").strip() or (v.tail or "").strip() for v in tree.iter())
        or not leaf(tree[-2],"Goto","H") or not leaf(tree[-1],"Submit")):
        return None
    visits=tuple(node.get("name") for node in tree[:4])
    if (set(visits)!={"S%d"%k for k in range(1,5)} or
        any(not leaf(node,"Visit",s) for s,node in zip(visits,tree)) or
        not leaf(tree[4],"Probe","|".join(visits))):
        return None
    after=[]
    for test in tree[5:-2]:
        if (test.tag!="Fallback" or test.attrib or len(test)!=2 or
                test[0].tag!="Inverter" or test[0].attrib or len(test[0])!=1):
            return None
        key=test[0][0].get("name")
        if (key not in visits or not leaf(test[0][0],"Visible",key)
                or not leaf(test[1],"Inspect",opposite(key)) or opposite(key) in after):
            return None
        after.append(opposite(key))
    return visits,tuple(after)


def convert(tree,task,scope):
    """Return a structural copy of the same proposal. No facts are supplied."""
    if not scope or not scope.combine or sha256(task.encode()).hexdigest()!=scope.instruction_hash:
        return None
    orders=batch_contract(tree)
    if not orders:
        return None
    front,back=orders
    camera=scope.camera
    if getattr(camera,"single_target",False):
        return None
    work=dict(sweep=list(front),after_survey=list(back),coverage="all",finish="H",
              on_read="together",on_follow="each")
    if isinstance(camera,Inspection):
        # Visible is precisely the corresponding released follow-up of
        # this camera. Never assume an observation has a particular value.
        spec=dict(field=camera.first,op=camera.op,value=camera.limit)
        if not verified(spec,camera):
            return None
        work["detail_if"]=spec
    elif getattr(camera,"pair_sources",False):
        rule=verify(task,scope)
        if not rule or set(dict(rule.tests))!=set(camera.properties):
            return None
        work["keep_if"]=dict(rule.tests)
    else:
        return None
    return dict(records=[],work=work,action=dict(type="move",goal=front[0]))
