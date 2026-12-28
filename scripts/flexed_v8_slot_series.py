"""One offline controller at a time per worker, with a resumable journal."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import fcntl
import json
from scripts import flexed_v8_clock_probe as probe
from scripts import flexed_v8_cross_version as historical
from scripts.flexed_v8_chronology import build,first,checked_write
from scripts.flexed_v8_integrated_trials import identity,lines,digest

LOCK="fd0ac3ca8ee8d5e13aae2c42a4e4922569844c244a15e80a4cede42eaa7f0f5c"


def signature(*,archived_launcher=None):
    if digest(Path("docs/FLEXED_V8_DELAY_LOCATION.md"))!=LOCK:
        raise ValueError("Clock study changed")
    # The first journal predates renaming the protocol to avoid collision
    # with a different pre-existing study. Recheck its actual source bytes.
    if archived_launcher is not None and digest(archived_launcher)!="c4d560aec21a783873444e90a55a9d8d81ce86399bbebdbef652e791348d8579":
        raise ValueError("Different historical launcher")
    sources=(archived_launcher or __file__,probe.__file__,probe.source.__file__,historical.__file__)
    return sha256(json.dumps([LOCK,build(),probe.timings(),*[digest(Path(f)) for f in sources]],
                             sort_keys=True,allow_nan=False).encode()).hexdigest()


def checksum(key,r):
    return sha256((key+json.dumps(r,allow_nan=False,sort_keys=True)).encode()).hexdigest()


def verify(path,agenda,key):
    if len(agenda)!=len(set(agenda)) or not agenda:
        raise ValueError("Invalid job list")
    previous=key
    rows=lines(path) if path.is_file() else []
    if len(rows)>len(agenda):
        raise ValueError("Unexpected trials")
    for j,(v,job) in enumerate(zip(rows,agenda)):
        code=v.pop("chain")
        if v["actual_requests"] or identity(v)!=job or code!=checksum(previous,v):
            raise ValueError("Trial mismatch at position %d"%j)
        previous=code
    return rows,previous


def run(target,jobs,evaluate,version,workers,stop_after=None):
    if not 1<=workers<=4 or stop_after is not None and stop_after<=0:
        raise ValueError("Invalid offline run size")
    start=perf_counter()
    agenda=list(jobs())
    tag=version()
    target.parent.mkdir(exist_ok=True,parents=True)
    with Path(str(target)+".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,previous=verify(target,agenda,tag)
        begin=len(rows)
        rest=agenda[begin:][:stop_after]
        print("sealed",begin,"new",len(rest),"of",len(agenda),flush=True)
        if not rest:
            return
        begin_cpu=perf_counter()
        with target.open("a") as f,get_context("fork").Pool(workers) as pool:
            for job,v in zip(rest,pool.imap(evaluate,rest,chunksize=3)):
                if identity(v)!=job or v["actual_requests"]:
                    raise ValueError("Unregistered observation")
                previous=checksum(previous,v)
                print(json.dumps(dict(v,chain=previous),allow_nan=False),file=f,flush=True)
        done=perf_counter()
        rows,final=verify(target,agenda,tag)
        if final!=previous or len(rows)!=len(rest)+begin:
            raise ValueError("Inconsistent journal")
        run=dict(build=tag,workers=workers,old=begin,new=len(rest),rows=len(rows),requests=0,
            hash=digest(target),elapsed_s=done-start,setup_s=begin_cpu-start,signature=final)
        with Path(str(target)+".times").open("a") as f:
            print(json.dumps(run,allow_nan=False),file=f)
        print(len(rows),round(done-start,3),Counter(x["arm"] for x in rows if not x["complete"]),flush=True)


def sealed(path,agenda,key):
    rows,last=verify(path,agenda,key)
    records=lines(Path(str(path)+".times"))
    meta=records[-1]
    if (len(rows)!=len(agenda) or meta["signature"]!=last or meta["build"]!=key
        or meta["hash"]!=digest(path) or meta["requests"] or meta["rows"]!=len(rows)):
        raise ValueError("Incomplete or altered series")
    return rows,records


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("target",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--stop-after",type=int)
    a=p.parse_args()
    run(a.target,probe.tasks,probe.evaluate,signature,a.workers,a.stop_after)
