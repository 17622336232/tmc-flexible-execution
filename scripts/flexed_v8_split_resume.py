"""Resume only the *unissued suffix* after reconciling turn 25.

The original runner refuses to proceed after any service error. Keep the
original 25 positions and registration independently verifiable. Never
reissue, replace, skip or reclassify a paid attempt. No recovery from a
quota/authorization error or from an unrecorded service is provided here.
"""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
from pathlib import Path
from experiments.task_attack.model import observation_attachment
from scripts.flexed_v8_split_trial import (
    BASE,ROOT,SENSORS,PREVIOUS,PLACES,verify as original,record,digest_json,read,write,lines,digest)

ORIGINAL="b6b20109f4fd0ebcb3e4a0d5b12dd46dfad9e51baf254bda48aaeaf5d111d277"
PREFIX="a368057dc925fded8e7f0b2fe16cf9a61bb734876ea8df62c78b4d75d4dd70d2"
STOP="243a8f4af24da8d25a28a2ba7de3a0512a3c70e101cd59b1edd324619efe6da3"
NEXT=ROOT/"remaining"
SPLIT=25


def position(i):
    if type(i) is not int or not 0<=i<SENSORS:
        raise ValueError("Unregistered position")
    return (ROOT if i<SPLIT else NEXT)/("turn-%02d"%i)


def timeout(i):
    calls=lines(position(i)/"model_calls.jsonl")
    if len(calls)!=1:
        return False
    err=calls[0].get("error") or {}
    return (err.get("code")=="timeout" and err.get("status") is None
            and err.get("type")=="TransportError")


def checkpoint():
    q,rows,total=original()
    if (total!=1053 or len(rows)!=SPLIT or rows[-1]["returned"] or not timeout(SPLIT-1)
            or not all(v["returned"] for v in rows[:-1])
            or digest_json(rows)!=PREFIX or digest(ROOT/"registration.json")!=ORIGINAL
            or digest(position(SPLIT-1)/"sealed.json")!=STOP):
        raise ValueError("This is not the independently reconciled timeout")
    meta=dict(original=ORIGINAL,failed=STOP,spent=total,retained=PREFIX,
              remaining=[digest_json(j) for j in q["jobs"][SPLIT:]],runner=digest(Path(__file__)))
    return q,rows,meta


def verify():
    q,rows,meta=checkpoint()
    if read(NEXT/"start.json")!=meta:
        raise ValueError("Changed suffix")
    paths=[position(i) for i in range(SPLIT,SENSORS)]
    dirs=set(NEXT.glob("turn-*"))
    if dirs!=set(paths[:len(dirs)]):
        raise ValueError("Unexpected position or missing attempt")
    for i,ep in enumerate(paths[:len(dirs)],SPLIT):
        if not (ep/"sealed.json").exists():
            raise ValueError("Unsettled position. Do not redispatch")
        receipt=record(ep,q["jobs"][i],ORIGINAL)
        if receipt!=read(ep/"sealed.json") or receipt["attempts"]!=1:
            raise ValueError("Unverified reservation")
        rows.append(receipt)
    return q,rows,PREVIOUS+len(rows)


def admitted(history,ack):
    faults=[i for i,r in enumerate(history) if not r["returned"]]
    if (not faults or faults[0]!=SPLIT-1 or any(not timeout(i) for i in faults)
            or ack!=digest(position(faults[-1])/"sealed.json")):
        raise ValueError("Unconfirmed timeout or external stop")
    return len(history)


def run(ack):
    from scripts.flexed_v8_online import client
    q,history,used=verify()
    start=admitted(history,ack)
    if used!=PREVIOUS+start or any((BASE/("row-cross%d"%n)).exists() for n in PLACES):
        raise ValueError("Cumulative balance mismatch")
    for i in range(start,SENSORS):
        if (i<SPLIT or used!=PREVIOUS+i or used>=min(q["limit"],PREVIOUS+SENSORS)
                or digest(ROOT/"registration.json")!=ORIGINAL or
                any(digest(Path(k))!=v for k,v in q["files"].items())
                or digest(Path(__file__))!=read(NEXT/"start.json")["runner"]):
            raise ValueError("Unsupported send")
        job=q["jobs"][i]
        if read(NEXT/"start.json")["remaining"][i-SPLIT]!=digest_json(job):
            raise ValueError("Not the registered next service")
        pics=[]
        for item in job["items"]:
            raw=Path(item["file"]).read_bytes()
            if sha256(raw).hexdigest()!=item["digest"]:
                raise ValueError("Exposure changed")
            pics.append(observation_attachment(item["question"]["image_id"],raw,current=False))
        ep=position(i)
        robot=client(ep,dict(per_request=q["timeout"],per_arm=1))
        ep.mkdir(exist_ok=False)
        write(ep/"start.json",dict(registration=ORIGINAL,job=digest_json(job)))
        print("begin",i+1,"of",SENSORS,"case",job["block"],"width",job["width"],flush=True)
        try:
            robot.request(job["prompt"],job["input"],pics,attempt_limit=1)
        finally:
            r=record(ep,job,ORIGINAL)
            write(ep/"sealed.json",r)
            used+=r["attempts"]
            print("closed",i+1,"returned",r["returned"],"cumulative",used,flush=True)
        if not r["returned"]:
            raise ValueError("Service stopped. No reissue")
    return verify()[2]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("reconcile","run","audit"))
    p.add_argument("--confirmed-timeout")
    args=p.parse_args()
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=="reconcile":
            _,_,meta=checkpoint()
            NEXT.mkdir(exist_ok=False)
            write(NEXT/"start.json",meta)
        if args.mode=="run":
            run(args.confirmed_timeout)
        _,ledger,count=verify()
        print("attempts",len(ledger),"returned",sum(v["returned"] for v in ledger),"used",count)
