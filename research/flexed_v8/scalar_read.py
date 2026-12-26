"""A read-only instrument used by any client with a bound scalar question."""
from hashlib import sha256

from .attachments import shown_ids
from .inspection import Inspection


def shape(sensor, field):
    from scripts.flexed_v8_sensor_projection import VERSION, prompt
    return VERSION + "/" + sha256(prompt(sensor,field).encode()).hexdigest()


def enabled(robot, field):
    enabled=getattr(robot,"scalar_shapes",None)
    return (getattr(robot,"scalar_camera",False) and robot.typed_camera and robot.dual_reader
            and isinstance(robot.inspection,Inspection) and not getattr(robot.inspection,"pair_sources",False)
            and field in (robot.inspection.first,robot.inspection.second)
            and (enabled is None or shape(robot.inspection,field) in enabled))


def applies(robot, data):
    # A mixed authorised packet must stay one request on the standard reader.
    # Never decide eligibility from its first photograph alone.
    qs=data.get("question_photos") or ()
    if not qs or not getattr(robot,"scalar_camera",False):
        return False
    fields={q["field"] for q in qs}
    return len(fields)==1 and enabled(robot,next(iter(fields)))


def envelope(robot, full, shown, images):
    """Verify local state first. Keep the same archived role as calibration.

    Re-labelling is one-way. Never show a historical observation as current.
    Store the complete local permission journal outside the service payload.
    """
    from experiments.task_attack.model import observation_attachment
    from scripts.flexed_v8_sensor_projection import project, packet, digest_json
    instruction,_,proof=project(robot,full,shown,images)
    prompt,wire=packet(robot.inspection,full["question_photos"])
    ids=shown_ids(wire)
    if ids!=shown_ids(full) or instruction!=prompt:
        raise ValueError("Changed scalar binding")
    attachments=[observation_attachment(i,v["data"],current=False) for i,v in zip(ids,images)]
    proof.update(external_digest=digest_json(wire),local=full,
                 issued_ids=ids,image_digest=[shown[k]["sha256"] for k in ids])
    return prompt,wire,attachments,proof


def validated(sensor, questions, reply):
    """No extra advice, coercion, conflicts, duplicate rows or invented sources.

    Correct, explicitly bound partial answers remain available to the original
    receiver. A partial packet cannot authorize completion of a whole group.
    """
    if type(reply) is not dict or set(reply)!={"records"} or type(reply["records"]) is not list:
        return None
    wanted={q["object_id"]:(q["field"],q["image_id"]) for q in questions}
    if len(wanted)!=len(questions) or not wanted:
        return None
    found={}
    for r in reply["records"]:
        if (type(r) is not dict or set(r)!={"object_id","facts","evidence_image_id"}
                or type(r["object_id"]) is not str or r["object_id"] not in wanted
                or r["object_id"] in found or type(r["facts"]) is not dict):
            return None
        site=r["object_id"]
        field,image=wanted[site]
        if (r["evidence_image_id"]!=image or set(r["facts"])!={field}
                or not sensor.valid(field,r["facts"][field])):
            return None
        found[site]=r["facts"][field]
    return found
