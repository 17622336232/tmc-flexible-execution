"""Read-only full attempts for the second registered seven-layout development study."""
from argparse import ArgumentParser
from pathlib import Path
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_field_protocol import BASE,GROUPS,SOURCES,study,VERSION,inputs
from scripts.flexed_v8_joint_control import NAMES as FIRST
from scripts.flexed_v8_joint_report import summary,verify,group_audit,save_table
from scripts.flexed_v8_material_report import record,verify_protocol

SNAPSHOT="7c0b331a2ea5645218279d0182503434938e3cc32b3caef8e4ec0d9103ff5877"
NAMES={n:FIRST[src] for n,src in zip(GROUPS,SOURCES)}
PUBLIC=Path("docs/FLEXED_V8_FIELD_METRICS.csv")


def audit(groups):
    if not groups or tuple(groups)!=GROUPS[:len(groups)]:
        raise ValueError("Audit all completed groups in order")
    verify_protocol(groups,SNAPSHOT)
    for n in groups:
        cfg=study(n)
        path=BASE/cfg["id"]
        inputs(cfg,read(path/"registration.json"))
        for m in cfg["order"]:
            if not (path/m/"digests.json").is_file():
                raise ValueError("Pending arm is not a result")
            row=record(n,m,VERSION)
            extra=group_audit(cfg,path/m,row)
            yield dict(row,task=NAMES[n],**extra)


def public(table,groups):
    rows=verify(table,groups,VERSION,NAMES)
    for v in rows:
        if (not 0<=int(v["confirmations"])<=int(v["repairs"])<=1 or
                int(v["confirmations"])>int(v["status_holds"]) or
                sum(int(v[k]) for k in ("confirmed","conflicts","unconfirmed"))!=int(v["confirmations"]) or
                v["passed"]=="True" and int(v["conflicts"]) or
                not 0<=float(v["confirmation_ms"])<=float(v["service_s"])*1000+.1):
            raise ValueError("Incorrect recheck accounting")
    return rows


def main():
    p=ArgumentParser()
    p.add_argument("--end",type=int,choices=GROUPS,default=GROUPS[-1])
    p.add_argument("--table",type=Path)
    p.add_argument("--summary",type=Path)
    p.add_argument("--from-logs",action="store_true")
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    groups=GROUPS[:GROUPS.index(a.end)+1]
    if a.from_logs:
        rows=list(audit(groups))
        if a.table:
            save_table(a.table,rows)
        if a.verify or a.table:
            actual=public(a.table or PUBLIC,groups)
            if actual!=[{k:str(v) for k,v in r.items()} for r in rows]:
                raise ValueError("Sealed records and public output disagree")
    else:
        rows=public(a.table or PUBLIC,groups)
    result=list(summary(rows))
    for r in result:
        print(*(r[k] for k in ("method","strict","positions","restricted_s","wait_s","dispatched","flexed_pct")))
    if a.summary:
        save_table(a.summary,result)


if __name__=="__main__":
    main()
