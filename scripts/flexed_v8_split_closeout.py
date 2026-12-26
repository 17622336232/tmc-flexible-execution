"""Verify the closed, unsuccessful split-camera experiment after code changes.

Check the archived sources and each of the 48 measured positions. An
incomplete role stays ineligible. No path here reserves a service slot.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from scripts.flexed_v8_split_resume import position
from scripts.flexed_v8_split_gate import (ROOT,GATE,QUALITY,PREVIOUS,SENSORS,read,
    write,digest,digest_json,passed,summarize)
from scripts.flexed_v8_split_trial import record

REVISION="10ad2661f90f40581617699330887e2ad462053b"
FIXED={"registration.json":"b6b20109f4fd0ebcb3e4a0d5b12dd46dfad9e51baf254bda48aaeaf5d111d277",
       "remaining/start.json":"4b6e3b3d17e68a73c07dd3bb84a61517418cc83b00b904edd43ceef1641c1477",
       "observed.json":"3d058000a6367421c8436981a3fcc53292e387ced8970480756ee2f9eaf7dd46",
       "quality.json":"a56d7e597e4ec640ac9bba3c4da3b1123fefe6de8eee26edbb2859aeaf24fd63",
       "accuracy.csv":"f67c01b387bc110bde79f9eb8091bfe4cde938512dff870ca8cf5bed811b1a0a",
       "gate/start.json":"acce98219a0149ef1a77f848bf8af871f9dc78da39bd9218a09024dddae4323b",
       "gate/decision.json":"40bcd8c56263e75df9fe9a1b6c011392d6b2dc3cf97f527bc2a66fbca595a42e"}
CLOSED=ROOT/"closeout.json"


def verify_revision(registration,gate):
    actual={}
    for files,number in ((registration["files"],23),(gate["files"],123)):
        if len(files)!=number:
            raise ValueError("Incomplete frozen source list")
        for key,expected in files.items():
            name=Path(key).resolve().relative_to(Path.cwd()).as_posix()
            if name not in actual:
                data=check_output(["git","show",REVISION+":"+name])
                actual[name]=sha256(data).hexdigest()
            if actual[name]!=expected:
                raise ValueError("Unexpected source of "+name)
    return len(actual),digest_json(actual)


def check():
    if any(digest(ROOT/k)!=v for k,v in FIXED.items()):
        raise ValueError("The closed measurement was changed")
    reg=read(ROOT/"registration.json")
    plan=read(GATE/"start.json")
    quality=read(QUALITY)
    decision=read(GATE/"decision.json")
    if (passed(quality) or plan["roles"] or decision!=summarize(GATE,plan)
            or decision["eligible"] or decision["compared"] or decision["approved"]):
        raise ValueError("Not the unsuccessful primary study")
    if len(reg["jobs"])!=SENSORS or reg["previous"]!=PREVIOUS:
        raise ValueError("Invalid number of positions")
    closed=[]
    failures=[]
    for i,job in enumerate(reg["jobs"]):
        ep=position(i)
        r=record(ep,job,FIXED["registration.json"])
        if r["attempts"]!=1 or r!=read(ep/"sealed.json"):
            raise ValueError("Changed service receipt")
        if not r["returned"]:
            failures.append(i+1)
        closed.append(digest(ep/"sealed.json"))
    receipts=digest_json(closed)
    if (receipts!=quality["receipts"] or receipts!=read(ROOT/"observed.json")["receipts"]
            or quality["spent"]!=PREVIOUS+len(closed) or failures!=[25,26,34,36,41,47]):
        raise ValueError("Changed evidence or charges")
    return dict(version=REVISION,sha256=FIXED,allowed=False,attempts=len(closed),total=quality["spent"],
             receipts=receipts,missing=failures,approved=[],new_episodes=0)


def archived():
    outcome=check()
    if read(CLOSED)!=outcome:
        raise ValueError("Incorrect camera closeout")
    return outcome


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--seal",action="store_true")
    args=p.parse_args()
    size,key=verify_revision(read(ROOT/"registration.json"),read(GATE/"start.json"))
    if args.seal:
        from scripts.flexed_v8_split_gate import confirmed
        if CLOSED.exists() or confirmed()!=read(GATE/"decision.json"):
            raise ValueError("Unmatched or already archived")
        write(CLOSED,check())
    result=archived()
    print("verified",size,key,"closeout",digest(CLOSED),"used",result["total"],
          "missing",result["missing"],"approved",result["approved"])
