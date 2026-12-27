"""Hold width, placement decision and source constant; intervene only at the shutter."""
from argparse import ArgumentParser
from pathlib import Path
import json
from scripts.flexed_v8_profile_binding import (run_case,Binding,review,cfg,root,digest,read,lines,
                                               save,Unsupported,compare,library,canonical)

SEAL="9a4c5886b9b0aa609e68abf1d5c9acce0d76e649c545e83ffbaa174964c31745"
PREVIOUS="0605d1bc9397bde8663b9e2b128e144da623cf09c75cc216b5c5653f3f3be849"


def meter(env,camera,events,exposures):
    starts=[q for q in events if q["event"]=="advance" and q["selected"].startswith("P")]
    if len(starts)!=1:
        raise ValueError("Different number of advances")
    first,=starts
    j=first["step"]
    site=first["site"]
    leave=first["t"]
    decision,=[e for e in events if e["event"]=="selection" and e.get("stage")=="pending"
                   and e.get("step")==j and e.get("selected")==first["selected"]
                   and e.get("target")==site and e["t"]<=leave]
    reply=camera.ends[j]
    write=camera.starts[j]+camera.submissions[j]
    arrival,=[b for a,b,k,v in env.spans if k=="move" and v==site and a>=leave]
    eligible,=[e for e in events if e["event"]=="receipt" and e["call"]==j]
    if not (decision["proof"]["ok"] and write<=leave<reply and arrival>leave and
          eligible["t"]>=reply and len(eligible["accepted"])==4):
        raise ValueError("Unsupported physical overlap or release")
    photos=[e for e in events if e["event"]=="advance-photo" and e["step"]==j and e["site"]==site]
    stops=[e for e in events if e["event"]=="held-shutter" and e["step"]==j and e["site"]==site]
    key=exposures.get(site)
    if (len(photos)+len(stops)!=1 or photos and key!=photos[0]["exposure"] or
           (site in eligible["remaining"])!=(key is not None)):
        raise ValueError("Missing photo or ambiguous intervention")
    shutter=env.frames[key] if key else None
    ask=None
    if key:
        ask,=[camera.starts[k] for k,g in enumerate(camera.packets,2) if site in g]
        if (shutter["received"]>ask or ask<eligible["t"] or shutter["camera_begin"]<arrival
          or stops and shutter["camera_begin"]<eligible["t"] or
          photos and shutter["received"]!=photos[0]["received"]):
            raise ValueError("Premature or changed evidence")
    def after(v):
        return v-reply if v is not None else None
    return dict(site=site,written=after(write),depart=after(leave),arrival=after(arrival),
          shutter_begin=after(shutter["camera_begin"] if key else None),
          photograph=after(shutter["received"] if key else None),
          eligible=after(eligible["t"]),released=site in eligible["remaining"],send=after(ask),
          delivered=bool(key),early=bool(photos and photos[0]["received"]<reply),held=bool(stops))


def observations(path,output):
    if (digest(Path("docs/FLEXED_V8_PROFILE_ACTIONS.md"))!=SEAL or digest(path)!=PREVIOUS):
        raise ValueError("Incorrect baseline")
    original=lines(path)
    old={(v["public"]["panel"],v["public"]["arm"]):v for v in original}
    panels={n for (n,k),row in old.items() if k=="four-without-P" and row["public"]["supported"]}
    if panels!={59,68}:
        raise ValueError("Previous camera support changed")
    if not output.exists():
        with output.open("x") as f:
            for n in sorted(panels):
                template=old[n,"fixed-four"]
                for move in ((True,False) if template["public"]["supported"] else (True,)):
                    info={}
                    def inspect(*args):
                        info.update(meter(*args))
                    item=run_case(n,"fixed-four",binding=Binding(),movement=move,inspect=inspect)
                    current=item["public"]
                    if current["supported"] and not info:
                        raise ValueError("Missing flight evidence")
                    if not move and (template["receipts"]!=item["receipts"] or any(
                              current[k]!=template["public"][k] for k in ("physical","asks","early",
                              "travel_s","calls","fields","adopted","shots","received"))):
                        raise ValueError("Changed original choice")
                    item["meter"]=info
                    item["public"]["arm"]="movement" if move else "clock-only"
                    print(json.dumps(item,allow_nan=False),file=f,flush=True)
    probes=lines(output)
    if [(r["public"]["panel"],r["public"]["arm"]) for r in probes]!=[
             (59,"movement"),(68,"movement"),(68,"clock-only")]:
        raise ValueError("Incomplete intervention")
    rows=compare(original)
    by={(r["panel"],r["arm"]):r for r in rows}
    details=[]
    from research.flexed_v8.inspection_referee import expected
    from scripts.flexed_v8_sensor_report import sealed
    for item,r in zip(probes,review(probes)):
        n=r["panel"]
        ep=root(n)/"srdrone"
        f="simulation/private/truth.json"
        if digest(ep/f)!=read(ep/"digests.json")[f]:
            raise ValueError("Changed evaluation")
        need=expected(cfg(n),read(ep/f)["devices"])
        got={k:v for i in item["receipts"] for k,v in sealed(library()[i],i)["values"].items()}
        if (not r["source_delivery"] or canonical(need)!=canonical(got) or
                     item["meter"]["held"]!=(r["arm"]=="movement")):
            raise ValueError("Unverified outcome")
        row=by[n,r["arm"]]=dict(r,complete_report=True)
        details.append(dict(panel=n,probe=r["arm"],**item["meter"],elapsed_s=r["elapsed_s"],
                  fields=r["fields"],questions=r["calls"],reviewed=True))
    def costs():
        for n in sorted(panels):
            def value(k):
                x=by[n,k]
                return x["elapsed_s"] if x["complete_report"] else None
            def spent(k):
                return by[n,k]["travel_s"]
            s,g,m,p=(value(k) for k in ("each-without-P","four-without-P","movement","fixed-four"))
            yield dict(panel=n,single_s=s,group_s=g,move_s=m,photo_s=p,group_gain_s=s-g,
                   move_gain_s=g-m,photo_gain_s=m-p if p is not None else None,
                   travel_delta_s=spent("movement")-spent("four-without-P"),
                   overlap_gain_s=by[n,"four-without-P"]["wait_s"]-by[n,"movement"]["wait_s"])
    save(output.with_suffix(""),"METER",details)
    print(details)
    save(output.with_suffix(""),"GAIN",costs())
    print(list(costs()))


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("prior",type=Path)
    a.add_argument("output",type=Path)
    args=a.parse_args()
    observations(args.prior,args.output)
