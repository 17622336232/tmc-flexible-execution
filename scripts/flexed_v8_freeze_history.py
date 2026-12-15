"""One offline entry point for the rolling ordinary mobile history.

Each stage consumes previously sealed outputs only, without testing or
replacing a model. This command is for the original private development
workspace; generated files are excluded from publication.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts import (flexed_v8_mobile_prior as samples,flexed_v8_response_context as responses,
      flexed_v8_detail_transfer as details,flexed_v8_front_photos as fronts,
      flexed_v8_release_order as released,flexed_v8_role_history as roles,
      flexed_v8_packet_history as packet,flexed_v8_return_experience as commands,
      flexed_v8_double_reads as clocks)
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_diagnostics import write


def append_calibration(h):
    # This is a service/quality calibration. Its answers, route, names,
    # IDs and sequence-level advantages are never features for a new job.
    from scripts import flexed_v8_released_pair_probe as pair
    plan=read(pair.ROOT/"registration.json")
    results=pair.verify(plan)
    if (results!=read(pair.ROOT/"summary.json") or results["not_dispatched"] or
            plan["order"]!=list(pair.GROUPS) or plan["max_sends"]!=5):
        raise ValueError("Unsettled fixed-photo measurements")
    samples=h["released_detail_pairs"]
    if len(samples)!=6:
        raise ValueError("Unexpected earlier calibration")
    for i,v in enumerate(results["rows"],len(samples)):
        samples.append(dict(group=i,duration=v["seconds"],ok=bool(v["usable"])))
    for path in [pair.ROOT/"registration.json",pair.ROOT/"summary.json",Path(pair.__file__),
                 Path(pair.fixed.__file__),*pair.ROOT.glob("*/digests.json")]:
        k=str(path.resolve().relative_to(Path.cwd()))
        h["sources"][k]=digest(path)


def carry_motion(root,last):
    """Maintain existing motion support after updating the ordinary inputs.

    Keep only the three previously registered action-price tables. Activity
    from pressure trials cannot enter ordinary question, trigger or risk
    counts. All hashes of both source sets are checked before signing.
    """
    from scripts.flexed_v8_guarded_reads import compile_sources
    current=root/"prior.json"
    manifest=read(root/"manifest.json")
    prior=BASE/("row-dev%02d"%last)/"registration.json"
    if (manifest["through"]!=last or manifest["earlier"][str(prior)]!=digest(prior)
            or not 21<=last<=98):
        raise ValueError("Unmatched historical cutoff")
    registration=read(prior)
    cfg=registration["config"]
    old=Path(cfg["history"])
    if (cfg["id"]!=prior.parent.name or cfg["study"]!="development"
            or registration["files"][str(old)]!=digest(old)):
        raise ValueError("Different registered price inputs")
    before=read(old)
    h=compile_sources(current,"row-dev%02d"%(last+1))
    keep=("many_read_updates","tail_windows","tail_transfers")
    if (set(before)-set(h)!=set(keep) or
            any(k in h or not before.get(k) for k in keep)):
        raise ValueError("Unexpected extra historical support")
    for source in (h,before):
        if any(digest(Path(k))!=d for k,d in source["sources"].items()):
            raise ValueError("Changed cost history")
    h["sources"].update(before["sources"])
    h["sources"][str(old)]=digest(old)
    h.update({k:before[k] for k in keep})
    h["scope"]+=" Retain the previously verified motion-price tables only. Ordinary survey likelihoods use ordinary records."
    write(root/"supported.json",h)
    return h


def build(last,root):
    if not 16<=last<99 or BASE.resolve() not in root.resolve().parents:
        raise ValueError("Expected a local ordinary mobile history")
    groups=["row-dev%02d"%i for i in range(1,last+1)]
    sealed={}
    for g in groups:
        folder=BASE/g
        file=folder/"registration.json"
        cfg=read(file)["config"]
        if (cfg["study"]!="development" or cfg["id"]!=g or cfg.get("calibration_cracks") is not None
                or cfg["effort"]!="medium" or cfg["model"]!="gpt-6.1-terra"):
            raise ValueError("Mixed sources")
        sealed[str(file)]=digest(file)
        for k in cfg["order"]:
            ep=folder/k
            if not ep.exists() and g=="row-dev01" and k!="original":
                continue  # explicitly closed with only the first dispatch
            if read(ep/"start.json")["registration"]!=sealed[str(file)]:
                raise ValueError("Historical registration mismatch")
            sealed[str(ep/"digests.json")]=digest(ep/"digests.json")
    root.mkdir(exist_ok=False)
    cal=["row-cal%02d"%i for i in range(1,9)]
    data=samples.prior(groups,cal)
    data=samples.calibrated_surveys(data,BASE/"row-pair-dev01")
    data=samples.include_returned_packets(data,groups)
    data=samples.include_detail_history(data,groups)
    data=samples.calibrated_details(data,BASE/"row-detail-dev01")
    write(root/"both.json",data)
    write(root/"context.json",responses.augment(root/"both.json",groups))
    details.extend(root/"context.json",root/"transfer.json")
    fronts.extend(root/"transfer.json",root/"width.json")
    h,cuts=released.audit(root/"width.json",last)
    write(root/"order.json",h)
    write(root/"cut-review.json",cuts)
    h,tail=roles.extend(root/"order.json",last)
    write(root/"role.json",h)
    write(root/"complete-returns.json",tail)
    write(root/"packets.json",packet.extend(root/"role.json",last))
    write(root/"qualified.json",commands.enrich(root/"packets.json"))
    final=clocks.include_joint(clocks.clocks(root/"qualified.json"),groups)
    if last>=22:
        from scripts import flexed_v8_stage_check as stage
        final["front_release_delays"]=roles.followup_delays(final)
        rows=stage.prefix_records(["row-dev%02d"%i for i in range(6,last+1)])
        final["single_clock_profile"]=stage.registered_service_profile(final,rows)
        final["sources"][str(Path(stage.__file__).resolve().relative_to(Path.cwd()))]=digest(Path(stage.__file__))
    if last>=23:
        from scripts import flexed_v8_deferred_leg as deferred
        final.update(deferred.approach_history(final,last))
        producer=Path(deferred.__file__).resolve().relative_to(Path.cwd())
        final["sources"][str(producer)]=digest(producer)
    if last>=19:
        append_calibration(final)
    if any("row-pressure" in p or "row-d17-" in p or "row-landing-" in p
            for p in final["sources"]):
        raise ValueError("Only registered ordinary observations and earlier calibrations")
    code=[Path(s.__file__) for s in (samples,responses,details,fronts,released,roles,packet,commands,clocks)]
    manifest=dict(earlier=sealed,through=last,calls=Counter(r["status"] for r in final["read_pairs"]),
        programs={str(k):digest(k) for k in code+[Path(__file__)]},
        stages={str(k):digest(k) for k in sorted(root.glob("*.json"))})
    write(root/"manifest.json",manifest)
    # Bind every production price to its provenance without passing
    # the held-out audit or any written semantic reports to the model.
    final["sources"][str(root/"manifest.json")]=digest(root/"manifest.json")
    write(root/"prior.json",final)
    return final


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--through",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--carry-motion",action="store_true",help="Retain the last registered six-bay motion tables")
    a=p.parse_args()
    h=build(a.through,a.out)
    if a.carry_motion:
        h=carry_motion(a.out,a.through)
    print(digest(a.out/("supported.json" if a.carry_motion else "prior.json")),len(h["sources"]),Counter(t["status"] for t in h["read_pairs"]))
