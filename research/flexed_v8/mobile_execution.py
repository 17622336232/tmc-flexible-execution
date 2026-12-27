"""Execute only proposed, released and jointly affordable work on the original loop."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import monotonic
from math import isfinite
from pathlib import Path

from experiments.flexible_execution.adapters.original_controller import upstream
from .attachments import shown_ids,bound_pair_images
from .departure import launch,Pending,enabled as check_pending
from experiments.task_attack.agent import run_agent
from experiments.task_attack.runtime import append_json
from .mobile import Costs, Ledger, State, distance, select, detail, shell
from .native import Dispatch
from .read_rejoin import ReturnWindow,permitted as rejoin_permitted
from .intent import Intention,local_action,local_grant,release_finish

CARD="""本场使用公开检修工位，仅开放表内 move。可直接把字符串工位名作为 goal，也可用表内完整坐标。
H 是出发点。Sn 是第 n 个机柜的正面全幅拍摄位，Dn 是同一机柜下方 ASSET ID 的近拍位。
每个 S 位置只判正中整台机柜，侧边入镜的机柜不算检查。门板中央的分叉裂缝与直边、缝隙不同。
不要解读正面远图的文字。判读回包已记录本柜 cracked=true 才能移动至对应 D、近拍并读下方编号。
用 S 工位名作 object_id，事实 cracked 为布尔值，只由对应 S 的正面图支持。asset_id 为完整字符串，
只由对应 D 的事后近拍图支持。每一事实单独一行，各自写 evidence_image_id。历史照片仍然有效。
每次可在 records 写入当前判读并同时发起下一步 move。全部检查和读号完成才可 move 到 H，回到 H 后交付。"""

ADD="""保留正常的观察、判断和行动。推理期间机体可以先做你已提出的其它工作。图像及照片编号不随移动改变。
首次普通回复如清楚全部待查范围，请在 JSON 顶层额外给出 work，内含 sweep 数组（你决定的所有常规检查位置顺序）、
detail_if（只有裂纹触发近拍时写 cracked）和 finish（要求的终点）。不清楚可省略，不另发规划请求。
只需提供本次新 records 和 action，简写或省略记忆与理由。若本次完成最后一项并要返回，可随 move 至 H 提供
"report":{"outcome":"accepted","include_verified":true} 授权到位后提交全部已核实记录。
submit 也可这样简写。保留未完成的项目，历史照片可接续使用。"""


class InactiveScope(RuntimeError):
    """A previously authorized episode lost its user or camera binding."""


class RowRobot:
    """Public capability adapter shared by all arms. No hidden assets available."""
    def __init__(self,flight,history,settings,root):
        self.flight=flight
        self.root=Path(root)
        self.epoch=flight.epoch
        self.inspection=settings.get("inspection")
        self.choice_mode=False
        self.camera_order=()
        self.read_filter=None
        self.read_access=False
        self.plan_access=False
        self.stage_plan=None
        self.separate_grants=False
        self.probe_basis=None
        self.timing_scope=settings.get("timing_scope")
        self.staged=settings.get("staged")
        if self.staged and not all(settings["policy"].get(k) for k in
                 ("observation_reduction","typed_guards","relation_binding","guarded_departure",
                  "require_write","typed_camera","material_schedule","separate_outstanding")):
            raise ValueError("Capacity program requires a bound camera and visible duties")
        self.observation_reduction=False
        self.control_group_width=False
        if self.timing_scope:
            self.repair_bound=settings["policy"]["service_bound"]
            self.used_clarification=False
        self.dual_reader=bool(self.timing_scope or getattr(self.inspection,"pair_sources",False))
        self.typed_camera=settings["policy"].get("typed_camera",False)
        self.confirm_status=settings["policy"].get("confirm_status",False)
        self.verify_remaining=settings["policy"].get("verify_remaining") is True
        self.prove_duties=settings["policy"].get("prove_duties") is True
        self.single_measurement=settings["policy"].get("single_measurement") is True
        self.original_measurement_scope=self.timing_scope
        self.owed_rechecks={}
        self.renewed={}
        self.received_evidence={}
        self.pending_confirmation=self.confirming=None
        self.scalar_camera=settings["policy"].get("scalar_camera",False)
        self.scalar_shapes=settings["policy"].get("scalar_shapes")
        self.packet_ok=None
        self.separate_outstanding=settings['policy'].get('separate_outstanding',False)
        book=Ledger
        if getattr(self.inspection,"pair_sources",False):
            from .dual_sensor import PairLedger
            book=PairLedger
        self.ledger=book(tuple(k for k in flight.goals if k.startswith("S")),self.epoch,schema=self.inspection)
        self.return_boundary=self.last_return=None
        self.presented=set()
        self.intent=Intention()
        self.update_work=settings['policy'].get('reconcile_updates',False) and not self.dual_reader
        self.many_order=bool(settings["policy"].get("many_order") and settings["policy"].get("released_order"))
        self.dispatch_clock=settings['policy'].get('dispatch_clock',False)
        if self.scalar_camera:
            from .scalar_history import calibration
            if "scalar_bank" not in history:
                raise ValueError("A different instrument requires a separate history")
            if self.typed_camera and self.dual_reader and not getattr(self.inspection,"pair_sources",False):
                history=calibration(history,history["scalar_bank"],self.inspection,settings["policy"])
                if getattr(self.inspection,"first",None):
                    from .paired_support import align_primary
                    history=align_primary(history,self.inspection.first,settings["policy"])
        if settings["policy"].get("strict_search_history"):
            from .finite_search import calibrated
            history=calibrated(history,self.inspection,history["identity_bank"])
        self.costs=Costs(flight.goals,history)
        self.motion_limit=settings["motion_budget"]
        self.scene={"catalog":{"scene_conditions":dict(capability=CARD,service_poses=flight.goals,
                    dynamic=False,state_version=self.epoch)}}
        if self.inspection:
            card=self.scene["catalog"]["scene_conditions"]
            card["capability"]=self.inspection.card()
            if self.timing_scope:
                card["capability"]+=self.timing_scope.capability()
            if getattr(self.inspection,"survey_only",False):
                card["service_poses"]={k:v for k,v in flight.goals.items() if k=="H" or k in self.ledger.sites}
        self._end=flight.until

    @property
    def execution_deadline_monotonic(self):
        return self._end

    @execution_deadline_monotonic.setter
    def execution_deadline_monotonic(self,value):
        self._end=min(value,self.flight.until)
        self.flight.platform.execution_deadline_monotonic=self._end

    def log(self,kind,**info):
        append_json(self.root/"scheduler.jsonl",dict(event=kind,t=info.pop("_issued_at",monotonic()),**info))

    def snapshot(self):
        s=self.flight.platform.adapter.snapshot()
        return dict(position=s["position"],yaw=s["yaw"],station=self.flight.active)

    def active(self):
        return self.flight.active

    def fresh(self):
        return (self.current_task() and self.epoch and self.epoch==self.flight.platform.evidence_scene_epoch()
                and self.flight.motion<self.motion_limit and monotonic()<self._end)

    def current_task(self):
        before=self.original_measurement_scope
        scope=self.timing_scope
        return before is None or bool(scope and before.instruction_hash==scope.instruction_hash
                                      and before.camera==scope.camera==self.inspection==self.ledger.schema)

    def require_scope(self):
        # A fallback is allowed after an ordinary bad answer. A revoked
        # mission must not even fall back to a camera or movement command.
        if not self.current_task() or (self.original_measurement_scope and
                                       self.timing_scope!=self.original_measurement_scope):
            raise InactiveScope("Inactive task or changed camera authority")

    def resolve(self,g):
        from .mobile import resolve_station
        return resolve_station(g,self.flight.goals)

    def may_capture(self,k):
        from .conditional_material import may_capture
        return may_capture(self,k)

    def single_leg(self,k):
        if not self.may_capture(k) or k=="H" or not self.fresh():
            return False
        try:
            self.flight.platform.check_goal(self.flight.goals[k])
        except (ValueError,RuntimeError) as exc:
            self.log("not-directly-admitted",site=k,code=getattr(exc,"code",None))
            return False
        return True

    def move(self,goal,*,single=False):
        self.require_scope()
        k=self.resolve(goal)
        if not k:
            raise ValueError("Only registered service poses are available. Use the site name as goal.")
        if not self.fresh():
            raise RuntimeError("Epoch or shared resource limit")
        if not self.may_capture(k):
            self.log("denied",requested=k,missing=[v.name for v in self.ledger.outstanding])
            if getattr(self.inspection,"survey_only",False):
                raise ValueError("Finish the independent survey before returning. Only Sn and H exist.")
            if getattr(self.inspection,"pair_sources",False):
                raise ValueError("Before returning, resolve outstanding observations "+str([w.name for w in self.ledger.outstanding]))
            if self.inspection:
                raise ValueError("The matching survey must have returned and triggered review. Finish all evidence before H.")
            raise ValueError("Position is not released. Check this cabinet's returned positive or finish all readings before H.")
        before=self.active()
        start=monotonic()
        if k!=before:
            self.flight.move(k,single=single)
            self.costs.update(before,k,monotonic()-start)
        if not self.fresh():
            raise RuntimeError("Motion time, scene or episode limit")
        return self.snapshot()

    def approach(self,*a):
        raise ValueError("Use move with a service pose. Close-ups require a positive receipt.")

    def observe(self):
        self.require_scope()
        if not self.fresh() or (self.active().startswith("D") and not self.may_capture(self.active())):
            raise RuntimeError("No permission for this exposure")
        name=self.flight.photograph()
        self.received_evidence.pop(self.active(),None)
        raw=self.flight.frames[name]
        data=(self.flight.root/(name+".jpg")).read_bytes()
        if sha256(data).hexdigest()!=raw["sha256"]:
            raise ValueError("Camera digest changed")
        obs={**raw,"exposure":name,"data":data}
        # The same sensor/geometry interface is available to every controller.
        g=dict(self.flight.geometry[name],station=self.active())
        self.costs.update(self.active(),self.active(),0.,photo=raw["received"]-raw["camera_begin"])
        return obs,g

    def bind(self,model):
        """Bind actual returned records to the exact photos shown. Never alter GPT output."""
        request=model.request
        def witnessed(instructions,data,images=(),*args,**kwargs):
            self.require_scope()
            if self.owed_rechecks:
                # During explicit remeasurement there is no valid basis
                # for a downstream claim or an unrelated controller turn.
                issued=data.get("question_photos",())
                if (not issued or any(self.owed_rechecks.get(q.get("view"))!=q.get("image_id")
                                      for q in issued)):
                    raise RuntimeError("Independent check has not finished")
            shown={}
            exposures={}
            ids=shown_ids(data)
            if len(ids)==len(images):
                for key,item in zip(ids,images):
                    # Bind by issued exposure, not just by identical pixel values.
                    if not isinstance(key,str) or not key.startswith("onboard_") or not key[8:].isalnum():
                        continue
                    import json
                    file=self.root/(key+".json")
                    if not file.is_file():
                        continue
                    meta=json.loads(file.read_text())
                    source=self.flight.frames.get(meta.get("exposure"))
                    if (source and source["sha256"]==meta["sha256"]==sha256(item["data"]).hexdigest()
                            and source["key"]==meta["key"] and source["received"]==meta["received"]):
                        shown[key]=source
                        exposures[key]=meta["exposure"]
            if getattr(self.inspection,"precollect",False):
                from .conditional_material import limit_payload
                data,images=limit_payload(self,data,images,shown)
            t=monotonic()
            if self.inspection:
                instructions,data=self.inspection.adapt_request(instructions,data,self.inspection.offer() in instructions)
            if self.typed_camera and self.dual_reader and data.get("question_photos"):
                from .measurement import simplify_camera
                data=simplify_camera(self,data,shown)
            # Preserve the unabridged, permission-checked input locally. A
            # typed camera never changes a control, planning or critic call.
            from .scalar_read import applies,envelope,validated
            from .confirm_read import pending,exact,differences
            token=self.confirming
            if token is not None and (not self.confirm_status or not self.used_clarification or
                    self.pending_confirmation!=token or not exact(token,data.get("question_photos",()),shown,model.calls+1)):
                raise ValueError("Confirmation is not bound to the original question")
            narrow=token is not None or applies(self,data)
            binding=None
            guarded=bool(self.typed_camera and self.dual_reader and self.original_measurement_scope
                         and data.get("question_photos"))
            if guarded:
                from .measurement import receipt_state
                original=receipt_state(self,data,shown,exposures,t)
                if not original:
                    raise ValueError("Inactive task or withdrawn camera source before read")
            if (self.prove_duties and self.verify_remaining and not narrow
                    and self.typed_camera and self.separate_outstanding
                    and self.confirm_status and data.get("question_photos")):
                from .duty_proof import issued
                digest=sha256(instructions.encode()).hexdigest()
                binding=issued(self,digest,data,shown,t)
            self.pending_confirmation=None
            if narrow:
                prompt,wire,photos,proof=envelope(self,data,shown,images)
                # The transport, including failures, owns the reservation
                # number. The simulator reserves before delivering a reply.
                try:
                    result=request(prompt,wire,photos,*args,**kwargs)
                finally:
                    self.log("camera-contract",call=model.calls,bound_at=t,**proof)
            else:
                result=request(instructions,data,images,*args,**kwargs)
            now=monotonic()
            clock=getattr(model,"last_experiment_clock",None)
            finished=(clock[2] if clock and clock[0]==model.calls and t<=clock[1]<clock[2]<=now else now)
            self.return_boundary=(model.calls,finished)
            if guarded and (getattr(model,"external_error",None) or now<t or
                    original!=receipt_state(self,data,shown,exposures,t)):
                self.packet_ok=(model.calls,False)
                self.pending_confirmation=None
                self.log("withdrawn-camera-receipt",call=model.calls)
                self.log("receipt",call=model.calls,source_ids=list(shown),accepted=[],feedback_s=None,
                         offer=self.ledger.offer,remaining=[v.name for v in self.ledger.outstanding],
                         violations=self.ledger.violations,conflict=sorted(self.ledger.conflict))
                return {"records":[],"invalid_camera_contract":True}
            if token is not None:
                mismatch=differences(token,data["question_photos"],
                                     validated(self.inspection,data["question_photos"],result))
                if mismatch:
                    self.ledger.conflict.update(mismatch)
                self.log("status-confirmation",call=model.calls,previous=token.first,
                         outcome="incomplete" if mismatch is None else "conflict" if mismatch else "consistent")
                if mismatch is None or mismatch or not exact(token,data["question_photos"],shown,model.calls):
                    result={"records":[],"invalid_camera_contract":True}
            elif (self.confirm_status and self.typed_camera and self.dual_reader and not narrow
                    and self.separate_outstanding and self.timing_scope and not self.used_clarification
                    and data.get("question_photos") and now<self._end and self.fresh()
                    and not self.ledger.conflict and not self.ledger.violations and not getattr(model,"external_error",None)
                    and all(q["view"] not in self.ledger.rows for q in data["question_photos"])):
                from .task_constraints import scoped_measurements
                projected=scoped_measurements(result,data["question_photos"],self.ledger,shown)
                if (self.verify_remaining and projected is result
                        and self.timing_scope.applies(data.get("authorized_task"),self)):
                    from .remaining_notice import witness
                    notice=witness(result,data["question_photos"],self.ledger,shown,now)
                    if not notice and binding:
                        from .duty_proof import confirm
                        notice=confirm(self,binding,digest,data,shown,result,now)
                    if notice is not None:
                        self.log("verified-remaining-notice",call=model.calls,asked=notice.asked,
                                 remaining=notice.left,form=notice.origin,home_pending=notice.finish)
                        projected=result={"records":result["records"]}
                hold=pending(self.inspection,data["question_photos"],projected,shown,model.calls)
                if hold:
                    self.pending_confirmation=hold
                    self.log("status-withheld",call=model.calls,width=len(hold.signature))
                    result={"records":[]}
                elif (isinstance(result,dict) and projected is result and
                      set(result)&{"status","未完成","未完成事项","remaining","pending"}):
                    # Do not let the legacy commentary projection erase a
                    # veto (e.g. status=cancel) and then reissue this call.
                    self.log("unsupported-status",call=model.calls)
                    result={"records":[],"invalid_camera_contract":True}
            if narrow and validated(self.inspection,data["question_photos"],result) is None:
                self.log("invalid-camera-contract",call=model.calls)
                # Preserve the invalid-envelope status. A contradictory
                # answer cannot be converted to a repairable omission.
                result={"records":[],"invalid_camera_contract":True}
            # A dedicated read cannot command the controller. Retain its raw
            # receipt and let only the earlier explicit grant supply an action.
            stage=self.stage_plan is not None and bool(data.get("question_photos"))
            reader=self.read_access and bool(data.get("question_photos"))
            dual=self.dual_reader and bool(data.get("question_photos"))
            if dual and self.separate_outstanding and self.timing_scope:
                from .task_constraints import safe_observations
                observed=safe_observations(result,data["question_photos"],self.ledger,shown)
                if observed is not result:
                    dropped=len(result["records"])-len(observed["records"])
                    self.log("uncertain-reading" if dropped else "verified-disjoint-work",
                             call=model.calls,withheld=dropped)
                    result=observed
            if dual or (reader or stage) and self.separate_grants:
                from .continuation import sensor_only
                observation=sensor_only(result,self.ledger.sites)
                if observation is not result:
                    self.log("sensor-advice-ignored",call=model.calls)
                    result=observation
            a={} if reader or stage or dual else ((result.get("action") or {}) if isinstance(result,dict) else {})
            self.last_return=dict(step=model.calls,at=data.get("geometry",{}).get("station"),
                id=data.get("current_image_id"),type=a.get("type"),to=self.resolve(a.get("goal")),
                stop=a.get("immediate") is True or bool(result.get("report"))) if isinstance(a,dict) and isinstance(result,dict) else None
            accept=now<self._end and self.fresh()
            group=reader and len(data["question_photos"])>1
            if dual:
                from .dual_sensor import PairLedger
                self.packet_ok=(model.calls,accept and PairLedger.matches_question(self.ledger,result,data["question_photos"],shown))
            elif stage:
                from .continuation import checked,stop
                accept=accept and checked(self,result,data,shown)
                if not accept:
                    stop(self,"invalid-sensor-response")
            elif group:
                from .read_plan import validate
                from .commission import clear
                accept=accept and validate(self,result,data,shown)
                if not accept:
                    clear(self,"invalid-group-reading")
            elif reader:
                from .commission import reader_shape,agrees,FilterSurvey,evidence_reply
                observed=data["geometry"]["station"]
                reading=evidence_reply(self,result,observed)
                if reading is not result:
                    self.log("reader-echo",call=model.calls,station=observed)
                    result=reading
                accept=accept and reader_shape(result,data["current_image_id"])
                if accept and isinstance(self.inspection,FilterSurvey):
                    accept=self.read_filter is not None and agrees(self.read_filter,result,data["current_image_id"])
            observation=dict(records=result["records"]) if (reader or stage) and accept else result
            if dual:
                # All three camera clients keep valid partial answers.
                # An incomplete envelope never grants program continuation.
                observation={"records":result.get("records")} if isinstance(result,dict) else {}
            added=self.ledger.accept(observation,shown,now) if accept else []
            for k in added:
                if k in self.owed_rechecks and self.ledger.rows[k].get("evidence_image_id")==self.owed_rechecks[k]:
                    self.renewed[k]=model.calls
            if self.single_measurement and added:
                from .reuse import remember
                remember(self,model.calls,now,result,added,shown)
            if self.update_work and not group and not stage and now<self._end and self.fresh():
                if self.read_access:
                    from .commission import update
                    self.intent=update(self,result,self.last_return.get("to") if self.last_return else None,
                                       first=model.calls==1)
                elif self.choice_mode:
                    from .choice import permission
                    self.intent=permission(result,self.ledger.sites,
                          self.last_return.get("to") if self.last_return else None,
                          self.intent,self.ledger.facts,self.ledger.conflict or self.ledger.violations,
                          first=model.calls==1)
                else:
                    proposal=result
                    if self.separate_grants and model.calls==1:
                        from .continuation import plan_references
                        proposal=plan_references(result,self.ledger.sites)
                        if proposal is not result:
                            self.log("recheck-alias-resolved",call=model.calls)
                    self.intent=self.intent.update(self.ledger.sites,proposal,self.ledger.facts,self.ledger.conflict,
                        rule=self.inspection.rule if self.inspection else "cracked")
                self.ledger.offer=self.intent.order
                if self.separate_grants:
                    from .continuation import authorize
                    authorize(self,result,first=model.calls==1)
                self.log("work-update",call=model.calls,scope=self.intent.order,
                         local=self.intent.on_record,finish=self.intent.on_finish,on_owed=self.intent.on_owed,
                         on_survey=self.intent.on_survey,after_survey=self.intent.after_survey,
                         on_order=self.intent.on_order,many_order=self.many_order,on_pair=self.intent.on_pair,on_pair_leg=self.intent.on_pair_leg)
            self.presented.update((v["key"],v["received"],v["sha256"]) for v in shown.values())
            source=shown.get(data.get("current_image_id"))
            seconds=None
            if (not group and not stage and not dual and source and source["key"] in added and not data.get("pending_surveys")
                    and not data.get("pending_recheck") and not data.get("pending_details")):
                if not self.dispatch_clock:
                    seconds=now-t
                else:
                    clock=getattr(model,"last_experiment_clock",None)
                    if clock and clock[0]==model.calls and t<=clock[1]<clock[2]<=now:
                        seconds=clock[2]-clock[1]
                if seconds is not None:
                    self.costs.feedback.append((source["key"],seconds))
            self.log("receipt",call=model.calls,source_ids=list(shown),accepted=added,feedback_s=seconds,
                     offer=self.ledger.offer,remaining=[v.name for v in self.ledger.outstanding],
                     violations=self.ledger.violations,conflict=sorted(self.ledger.conflict))
            return result
        model.request=witnessed


def unique_closeup(ledger,offer,facts,at,current_image,reply):
    """Consume a nominated conditional continuation only after its real release."""
    # In the explicit interface a single remaining D is still a task
    # obligation, but it never implies permission to replace a record turn.
    if getattr(getattr(ledger,"schema",None),"max_surveys",3)==4:
        return None
    if (not offer or ledger.offer!=offer or at not in offer or at in facts or
            ledger.conflict or ledger.violations or ledger.facts.get(at) is not True
            or not isinstance(reply.get("action"),dict) or reply["action"].get("type")!="record"
            or reply.get("report") or ledger.rows[at]["evidence_image_id"]!=current_image):
        return None
    k=detail(at)
    if ledger.permits(k) and [x.name for x in ledger.outstanding]==[k]:
        return k
    return None


class Loop:
    def __init__(self,robot,root,method,settings):
        self.robot=robot
        self.root=root
        self.method=method
        self.policy_method="flexed" if method in ("without-merge","without-transit","without-detail-merge") else method
        self.options=dict(settings["policy"],single_pass_camera=bool(
            getattr(getattr(robot,"inspection",None),"survey_only",False)))
        if self.options.get("second_visit") or self.options.get("row_material"):
            scope=getattr(robot,"timing_scope",None)
            # Neither an omitted route nor a delay grant permits arbitrary
            # reordering. Bind this option to the actual, immutable scope.
            independent=bool(scope and scope.defer and scope.parallel and
                             getattr(scope,"independent_follow",False) is True)
            self.options.update(independent_follow=independent)
            if not independent:
                self.options.update(row_material=False,second_visit=False)
        self.options["single_target"]=getattr(getattr(robot,"inspection",None),"single_target",False)
        if settings.get("explicit_choice"):
            if not getattr(robot.inspection,"survey_only",False):
                raise ValueError("Explicit survey choice requires a one-pass camera")
            robot.choice_mode=True
        if settings.get("read_access"):
            from .commission import Camera
            if not robot.choice_mode or not isinstance(robot.inspection,Camera):
                raise ValueError("No authorized single-view contract")
            robot.read_access=True
            robot.plan_access=settings.get("plan_access") is True
            self.options["unknown_position"]=True
            self.options["match_field_demand"]=True
        robot.separate_grants=settings.get("separate_grants") is True
        self.options["stage_controls"]=robot.separate_grants and not self.options["single_pass_camera"]
        self.combine=bool(self.options.get("pair_survey") and method in ("flexed","without-history","without-transit","without-detail-merge"))
        self.model=None
        self.pair=None
        self.arrival_pair=None
        self.single_arrival=None
        self.standby=None
        self.cover=None
        from .detail_pair import DetailContinuation
        self.ids=DetailContinuation()
        self.native_views=()
        self.recovery_due=None
        self.protected=0
        self.retained=[]
        self.ask_held=None
        self.represent=None
        self.ledger=robot.ledger
        base_system=upstream().SYSTEM
        self.system=base_system+"\n"+ADD
        if self.options.get("unique_closeup"):
            self.system+=("\n仅在你已提出条件计划、确认裂纹并选择 record、且唯一欠项就是本台近拍时，"
                          "工具会在记录后直接按该计划前往它的 D 位。如果需要重查请明确用 observe。"
                          "已有 work 无变化时可省略。")
        if self.options.get("standing_offer"):
            self.system+=("""
可选续行授权只按你的明示执行。在首次 work 中可同时放入
"on_record":"local_detail"（仍停在正面且新确认裂纹又只选择 record 时，按本柜条件计划直接近拍），
"on_finish":"return_verified"（所有授权证据齐全且你已决定返航或仅记录最后一项时，允许到位自动提交已核实记录）。
无需时可省略，变更时将相应字段写为 cancel。再次给出 sweep 可以只列剩余正面工位，不能漏掉任何未查工位。
""")
        if self.options.get("reconsider_owed"):
            self.system+=("""
若允许将早已确认裂纹、但仍欠读号的回访调整到返程，可在首次 work 内附 "on_owed":"on_return"。
仅在已经取得另一项必查正面实拍时，才可调整你后续建议的这类回访。未完成的编号始终欠查，
必须在飞回 H 前逐一近拍读号。如果必须立即回访，在 work 中将 on_owed 改为 cancel。可省略未变的 work。
""")
        if self.options.get("packet_routing"):
            self.system+=("""
无论判读一个或两个正面，先前明确给出的 on_owed 授权也适用于这次新确认的任一裂纹。
如果没有这个授权，按你的近拍移动指令执行。如必须立即近拍，可在 action 中写 immediate 为 true。
""")
        if self.options.get("strict_sweep_receipt"):
            self.system=self.system.replace("无论判读一个或两个正面","无论判读一、二或三个正面").replace(
                "仅在已经取得另一项必查正面实拍时","仅在该回包返回之前已经收到另一项必查正面实拍时")
        if self.options.get("released_order"):
            if self.options.get("many_order"):
                from .many_released import NOTICE as order_notice
            else:
                from .released_order import NOTICE as order_notice
            self.system+=order_notice
        if self.options.get("pair_survey"):
            from .survey_pair import NOTICE
            self.pair_prompt=self.system+NOTICE
            if self.options.get("flexible_width"):
                self.system+="\n你已明确给出的整排计划，可按时间依次拍好一至三个必查正面，再一起判读。所有近拍仍须等到对应裂纹判读已返回。\n"
            else:
                self.system+="\n你已明确给出的整排必查计划，可按实际时间在同一问前依次取得两个必查正面，再等待你的判读。所有近拍仍须等到对应裂纹判读已返回。\n"
        if self.options.get("guarded_detail_route"):
            from .detail_route import notice
            self.system+=notice(self.options)
        self.held=None
        self.releases=[]
        self.step=0
        self.sweep=None
        self.sweep_return=None
        self.return_window=ReturnWindow()
        self.front_repairs=[]
        self.repair_front=None
        self.survey_retry=None
        self.survey_tail=frozenset()
        self.packet_repairs=self.repair_at=self.packet_tail=self.repair_grant=None
        self.current_geometry=None
        self.paused=None
        if self.options.get("resume_paused_sweep"):
            from .survey_pause import NOTICE
            self.system+=NOTICE
        schema=getattr(robot,"inspection",None)
        if schema:
            self.system=base_system+"\n"+schema.offer()
            self.pair_prompt=self.system+"\n"+schema.query()
        self.linked=None
        if getattr(robot,"timing_scope",None):
            from .task_constraints import plan_prompt
            self.ordinary_system=base_system+"\n未开启计划委托。请按已取得的证据直接完成普通观察、判读和行动。"
            self.system=base_system+"\n"+plan_prompt(schema)
        if getattr(schema,"pair_sources",False) or getattr(robot,"timing_scope",None):
            from .paired_execution import PairedWork
            if self.options.get("material_schedule") and robot.timing_scope:
                from .task_constraints import material_prompt
                from .material_execution import MaterialWork
                if self.options.get("relation_binding"):
                    from .task_constraints import relation_prompt
                    self.system=relation_prompt(schema,base_system,typed=self.options.get("typed_guards",False),
                                                constrained=self.options.get("separate_outstanding",False),
                                                width_preference=self.options.get("width_preference") is True)
                else:
                    self.system=base_system+"\n"+material_prompt(schema)
                if (self.options.get("observation_reduction") and self.options.get("typed_guards")
                        and self.options.get("relation_binding") and method=="flexed"):
                    from .observed_work import ObservedWork
                    robot.observation_reduction=True
                    self.linked=ObservedWork(self)
                else:
                    robot.observation_reduction=False
                    self.linked=MaterialWork(self)
            else:
                self.linked=PairedWork(self)

    def release(self):
        if getattr(self,"linked",None):
            return self.linked.release()
        if self.paused:
            from .survey_pause import restart
            restart(self)
        if self.sweep and self.sweep.variable and self.sweep.queued:
            return self.sweep.release(self)
        if self.arrival_pair:
            # Already collected the second source on the controller's last
            # decision. Do not reprice or abandon half of that decision.
            saved=self.arrival_pair
            self.arrival_pair=None
            if (not self.pair or not self.held or len(self.releases)!=1
                    or self.standby or self.retained or self.ask_held
                    or self.ledger.conflict or self.ledger.violations
                    or self.ledger.facts!=saved["facts"] or self.robot.intent!=saved["intent"]
                    or self.model.calls!=saved["calls"] or not self.robot.fresh()
                    or self.robot.active()!=self.pair[2]["key"]
                    or self.held[0]["exposure"]!=self.pair[2]["exposure"]
                    or self.releases[0]["image_id"]!=self.pair[0]["image_id"]):
                raise RuntimeError("Changed after committing a released survey pair")
            items,self.releases=self.releases,[]
            return items
        if self.single_arrival is not None:
            # The joint comparison may prefer the current one-photo question.
            # The decision remains valid only on that exact exposure.
            saved,self.single_arrival=self.single_arrival,None
            self.pair=self.cover=None
            if (self.held and self.held[0]["exposure"]==saved and not self.releases
                    and self.robot.active()==self.held[0]["key"] and self.robot.fresh()):
                return []
            raise RuntimeError("Changed after scheduling an individual survey")
        # The previous ordinary reply is complete. The first measured
        # picture exists, but has not been sent for its initial judgment.
        self.pair=None
        self.cover=None
        pending,self.standby=self.standby,None
        self.ask_held=None
        self.repair_front=None
        if self.packet_repairs:
            from .packet_stage import offer_spares
            offer_spares(self)
        if self.front_repairs:
            from .sweep_runtime import release_front,authorized_repairs
            if authorized_repairs(self):
                return release_front(self)
            self.repair_at=None
        if self.retained:
            self.release_retained()
        self.ids.consider(self)
        # A normal GPT move can also reach the first source. Use the one
        # observation this iteration would take, with the same true pose.
        if (self.combine and self.model and not self.held and not self.releases and self.ledger.offer
                and not self.recovery_due and self.robot.active() in self.ledger.offer
                and self.robot.active() not in self.ledger.facts and self.robot.fresh()
                and self.step and not self.ledger.conflict and not self.ledger.violations):
            self.held=self.robot.observe()
            self.robot.log("normal-arrival",step=self.step+1,site=self.robot.active(),
                           exposure=self.held[0]["exposure"])
        if (self.combine and self.model and not self.releases and self.held and self.ledger.offer
                and self.robot.fresh() and not self.ledger.conflict and not self.ledger.violations):
            self.consider_survey(pending)
        items,self.releases=self.releases,[]
        return items

    def consider_survey(self,pending=None):
        from .pair_schedule import select as pair_select
        one,geometry=self.held
        here=self.robot.active()
        if (here not in self.ledger.offer or here in self.ledger.facts or one["key"]!=here
                or one["epoch"]!=self.robot.epoch or sha256(one["data"]).hexdigest()!=one["sha256"]):
            return
        state=State(self.ledger.offer,self.ledger.facts,here,0.,
                   self.robot.execution_deadline_monotonic-monotonic(),
                   self.model.request_budget.limit-self.model.calls,3,
                   self.robot.motion_limit-self.robot.flight.motion,
                   verified_finish=self.robot.intent.on_finish,
                   local_detail=local_grant(self.options,self.robot.intent),
                   retry_window=rejoin_permitted(self,self.robot.intent),
                   retry_spent=self.return_window.spent(self,self.robot.intent),
                   collective_tails=self.ledger.continuations())
        if pending and (pending["order"]!=state.order or pending["facts"]!=state.facts
                or pending["forward"][0]!=here or pending["epoch"]!=self.robot.epoch):
            self.robot.log("release-aborted",step=self.step+1,reason="changed-continuation")
            return
        one_pass=getattr(self.ledger.schema,"survey_only",False)
        if getattr(self.robot,"separate_grants",False) and not self.robot.intent.on_survey:
            self.robot.log("survey-veto",step=self.step+1,reason="no-group-permission")
            return
        if one_pass and (self.robot.last_return or {}).get("stop"):
            self.robot.log("survey-veto",step=self.step+1,reason="immediate-or-reported")
            return
        precheck=0.
        if pending and pending.get("committed") and not pending["unanswered"]:
            from .survey_reserve import reserve
            start=monotonic()
            one_by_one=reserve(state,self.options,committed=True,separate=True)
            precheck=monotonic()-start
            self.robot.log("renew-suffix",step=self.step+1,separate=one_by_one,
                           included_in_choice_s=precheck,obligations=state.work())
            if (one_by_one["ok"] and one_by_one["seconds"]<self.robot.execution_deadline_monotonic-monotonic()
                    and one_by_one["motion"]<self.robot.motion_limit-self.robot.flight.motion):
                # Only an equally complete witness can retire a prior booking.
                pending=None
        choice=None
        if (self.options.get("sweep_pipeline") and not pending and not self.recovery_due and not self.releases
                and self.robot.scene["catalog"]["scene_conditions"].get("dynamic") is False):
            # The previous per-pair and triple models were calibrated on
            # single-field checks and a possible conditional itinerary.
            if getattr(self.robot,"stage_plan",None):
                from .continuation import whole_choice
                trial=whole_choice(state,self.robot.costs,self.options,self.robot,self.policy_method)
                if trial and trial["selected"]=="combine":
                    choice=trial
                else:
                    if trial:
                        self.robot.log("stage-declined",step=self.step+1,decision=trial)
                    return
            if (not choice and not one_pass and self.options.get("flexible_width") and not self.options.get("disable_width_plan")
                    and (not state.facts or self.options.get("resume_width") and not self.protected
                         and not self.survey_tail and not self.sweep and not self.front_repairs
                         and not self.repair_front and not self.retained and not self.ids.debt)):
                from .frontier_batches import propose as variable_plan
                from .detail_route import authorized
                trial=variable_plan(state,self.robot.costs,self.options,self.policy_method,self.robot.intent.on_owed,
                          released_pair=not state.collective_tails and authorized(self.robot.intent) and self.ids.misses==3
                          and not (self.ids.blocked or self.ids.debt or self.ids.book or self.ids.suffix))
                if trial["selected"]=="combine":
                    choice=trial
                else:
                    precheck+=trial["compute_s"]
                    self.robot.log("front-schedule-declined",step=self.step+1,decision=trial)
            from .sweep import applicable,propose
            if (not choice and self.ledger.schema and self.ledger.schema.max_surveys==4
                    and not self.protected and not self.sweep and not self.survey_tail
                    and not self.front_repairs and not self.repair_front and not self.retained and not self.ids.debt):
                if self.options.get("stage_controls"):
                    from .continuation import controller_choice as whole
                else:
                    from .survey_completion import whole
                decision=whole(state,self.robot.costs,self.options,self.robot.intent,self.policy_method)
                if one_pass and self.policy_method=="flexed" and "decision_clocks" in self.robot.costs.prior:
                    from .decision_clocks import adjust
                    price_options=(dict(self.options,commissioned=True)
                                   if getattr(self.robot,"camera_order",()) else self.options)
                    decision=adjust(decision,state,self.robot.costs,price_options)
                    if getattr(self.robot,"probe_basis",None):
                        from .read_plan import authorized,price
                        if authorized(self.robot):
                            decision=price(decision,state,self.robot.costs,price_options,self.robot.probe_basis)
                            if decision.get("probe"):
                                decision["proof"]=dict(decision["proof"],probe=True)
                if decision["selected"]=="combine":
                    choice=decision
                else:
                    precheck+=decision["compute_s"]
                    self.robot.log("whole-declined",step=self.step+1,decision=decision)
            if not choice and not state.collective_tails and applicable(state,self.options):
                trial=propose(state,self.robot.costs,self.options,self.policy_method,self.robot.intent.on_owed)
                if trial["selected"]=="combine":
                    choice=trial
                else:
                    precheck+=trial["compute_s"]
                    self.robot.log("sweep-rejected",step=self.step+1,reason=trial["why"],
                                   estimate=trial.get("value"),proof=trial["proof"])
        if not choice and state.collective_tails:
            # The old two-site shortcut depends on independent local triggers.
            # Preserve the general packet search or re-evaluate a single in flight.
            choice=dict(selected="single",why="await-collective-release",compute_s=0.)
        if not choice:
            choice=pair_select(state,self.robot.costs,self.options,self.policy_method,recovery=pending,
                              can_redirect=self.robot.intent.on_owed)
        choice["compute_s"]+=precheck
        if choice["compute_s"]>self.options["compute_ms"]/1000.:
            choice.update(selected="single",why="calculation-limit")
        self.robot.log("survey-choice",step=self.step+1,first=one["exposure"],
                       method=self.method,pending=state.work(),**choice)
        if (choice["selected"]!="combine" or not self.robot.single_leg(choice["target"])
                or not self.robot.fresh() or state.facts!=self.ledger.facts or state.order!=self.ledger.offer
                or state.sends!=self.model.request_budget.limit-self.model.calls
                or choice["proof"]["seconds"]>=self.robot.execution_deadline_monotonic-monotonic()
                or choice["proof"]["motion"]>=self.robot.motion_limit-self.robot.flight.motion):
            return
        if choice["proof"].get("mode")=="variable-fronts":
            from .sweep_runtime import VariableBooking
            self.sweep=VariableBooking(self,state,choice["proof"])
            self.sweep.prepare(self)
            return
        if choice["proof"].get("mode")=="sweep":
            from .sweep_runtime import Booking
            self.sweep=Booking(self,state,choice["proof"])
            from .sweep import figures
            _,p,_,_,c=figures(self.options)
            if (not self.sweep.valid(self)
                    or choice["proof"]["seconds"]-(p+c)*int(choice["proof"]["preserve"])>=self.robot.execution_deadline_monotonic-monotonic()
                    or not self.robot.single_leg(choice["target"])):
                self.sweep.abandon(self,"first-spare-cost")
                return
        self.collect_pair(choice,one,geometry,here)

    def collect_pair(self,choice,one,geometry,here):
        # Archive the first source before moving. The native loop registers
        # it as actual history and issues the second frame as current.
        self.archive()
        old=self.releases[-1]["image_id"]
        self.robot.log("collect-before-send",step=self.step+1,origin=here,site=choice["target"],
                       source=old,exposure=one["exposure"])
        self.robot.move(choice["target"],single=True)
        self.held=self.robot.observe()
        self.pair=(dict(one,image_id=old),geometry,self.held[0],
                   (here,choice["target"],choice["next_site"]))
        if choice["proof"].get("mode")=="survey-fallback":
            self.cover=choice["proof"]
            if self.cover.get("protect_before_departure"):
                self.protected=self.cover["recover_fields"]-len(self.cover.get("unanswered",[]))

    def paired_input(self,data,images):
        from .survey_pair import bundle
        first,prior_geometry,second,expected=self.pair
        new=dict(second,image_id=data["current_image_id"])
        previous=dict(data,geometry=prior_geometry,current_image_id=first["image_id"],
                      view_history=data["view_history"][:-1])
        anchor=data["view_history"][0]
        amended=bundle(previous,first,new,data["geometry"],self.ledger.offer,
                       [r.name for r in self.ledger.outstanding],0.,anchor)
        chosen=bound_pair_images(self.robot,data,images,amended)
        if any(meta["sha256"]!=sha256(blob["data"]).hexdigest()
               for meta,blob in zip((first,new),chosen[1:])):
            raise ValueError("Changed survey material")
        self.robot.log("paired-input",step=self.step,fields=amended["pending_surveys"],
                       exposures=[first["exposure"],new["exposure"]])
        return amended,chosen,expected

    def release_retained(self):
        one,geometry=self.retained.pop(0)
        key=one["key"]
        if (not self.robot.fresh() or not self.held or not self.ledger.offer or not self.ledger.permits(key)
                or self.ledger.conflict or self.ledger.violations or key in self.ledger.facts
                or key!=self.recovery_due or self.robot.epoch!=one["epoch"] or not key.startswith("D")
                or self.robot.scene["catalog"]["scene_conditions"]["dynamic"] is not False
                or one["camera_begin"]<self.ledger.released[shell(key)]
                or one["sha256"]!=sha256(one["data"]).hexdigest()):
            raise ValueError("Unusable retained evidence")
        current=self.held
        self.held=one,geometry
        self.archive()
        self.held=current
        self.ask_held=dict(station=key,image_id=self.releases[-1]["image_id"])
        self.robot.log("release-retained",step=self.step+1,site=key,exposure=one["exposure"],
                       image_id=self.ask_held["image_id"])

    def observe(self):
        # A previous photograph is being read from storage. Keep the
        # current observation for the next ordinary turn at this same pose.
        self.robot.require_scope()
        if getattr(getattr(self,"linked",None),"historical",None):
            return self.linked.current()
        self.represent=None
        if self.held:
            item,self.held=self.held,None
            if self.robot.fresh() and item[0]["key"]==self.robot.active():
                if self.ask_held or self.repair_front:
                    self.represent=item
                self.robot.log("adopt-exposure",exposure=item[0]["exposure"],site=item[0]["key"])
            else:
                raise RuntimeError("Saved observation no longer at reached pose")
        else:
            item=self.robot.observe()
        linked=getattr(self,"linked",None)
        return linked.observed(item) if hasattr(linked,"observed") else item

    def archive(self):
        # A different physical action displaced the new exposure. Make it
        # historical, not current. The native loop can still use its real id.
        from experiments.task_attack.runtime import write_json
        if not self.held:
            return
        obs,_=self.held
        self.held=None
        stem="onboard_lag%04d"%self.step
        name=stem
        ordinal=0
        while (self.root/(name+".json")).exists() or (self.root/(name+".jpg")).exists():
            ordinal+=1
            name=stem+"v"+str(ordinal)
        (self.root/(name+".jpg")).write_bytes(obs["data"])
        meta={k:v for k,v in obs.items() if k!="data"}
        write_json(self.root/(name+".json"),{**meta,"image_id":name})
        self.releases.append(dict(image_id=name,position=obs["position"],yaw=obs["yaw"],
                             capture_ros=obs["ros_stamp"],data=obs["data"]))
        self.robot.log("defer-exposure",exposure=obs["exposure"],name=name,site=obs["key"])

    def reconsider(self,model,prior,facts,at,goal,reply,n,packet=()):
        """Only the next inference on a real held survey may be committed here."""
        if (not self.options.get("reconsider_owed") or self.policy_method not in ("flexed","without-history")
                or (reply.get("action") or {}).get("immediate") is True):
            return False
        from .recourse import eligible,packet_eligible,decide
        current=self.robot.active()
        intent=self.robot.intent
        permitted=bool(packet and packet_eligible(prior,intent,facts,self.ledger,goal,packet,self.held,reply))
        if not (self.robot.fresh() and (permitted or eligible(prior,intent,facts,self.ledger,goal,at,self.held,reply))
                and current==self.held[0]["key"]):
            return False
        available=model.request_budget.limit-model.calls
        state=State(intent.order,self.ledger.facts,current,0.,
                    self.robot.execution_deadline_monotonic-monotonic(),available,n,
                    self.robot.motion_limit-self.robot.flight.motion,verified_finish=intent.on_finish,
                    local_detail=local_grant(self.options,intent))
        started=monotonic()
        coordinated=None
        if (self.options.get("joint_return") and self.combine and self.policy_method=="flexed"
                and not self.releases and not self.standby and not self.retained and not self.ask_held
                and not self.ids.debt and not self.recovery_due and prior.order==intent.order
                and self.robot.scene["catalog"]["scene_conditions"].get("dynamic") is False):
            from .return_pair import decide as coordinate
            coordinated=coordinate(state,goal,self.robot.costs,self.options)
        if coordinated and coordinated["selected"]=="pair-later":
            return self.commit_return_pair(coordinated,state,intent,model,started,permitted)
        if coordinated and coordinated["selected"]=="single-later":
            proof=coordinated["single_proof"]
            ok=(self.robot.fresh() and state.order==self.ledger.offer and intent==self.robot.intent
                and state.facts==self.ledger.facts and self.robot.active()==current and intent.on_owed
                and not self.ledger.conflict and not self.ledger.violations
                and self.robot.ledger.permits(goal)
                and proof["seconds"]<self.robot.execution_deadline_monotonic-monotonic()
                and proof["motion"]<self.robot.motion_limit-self.robot.flight.motion
                and available==model.request_budget.limit-model.calls)
            decision=dict(coordinated,proof=proof,compute_s=monotonic()-started)
            if not ok or decision["compute_s"]>self.options["compute_ms"]/1000.:
                decision.update(selected="follow",why="not-admitted")
            self.robot.log("arrival-choice",step=self.step,method=self.method,
                           exposure=self.held[0]["exposure"],pending=state.work(),from_packet=bool(permitted),**decision)
            if decision["selected"]=="single-later":
                self.single_arrival=self.held[0]["exposure"]
                return True
            return False
        if coordinated and coordinated["why"] in ("preserve","calculation-limit","unpriced-time","unpriced-reference"):
            # A completed comparison covers both delayed orders already.
            # Do not re-open it under a more favorable clock.
            self.robot.log("arrival-choice",step=self.step,method=self.method,exposure=self.held[0]["exposure"],
                           pending=state.work(),from_packet=bool(permitted),**coordinated)
            return False
        # If a bundle is outside the recorded scope, keep the older single
        # comparison. Both computations share a single local time budget.
        choice=decide(state,goal,self.robot.costs,self.options,self.policy_method)
        if coordinated is not None:
            choice.update(combined=coordinated,compute_s=monotonic()-started)
            if choice["compute_s"]>self.options["compute_ms"]/1000.:
                choice.update(selected="follow",why="calculation-limit")
        self.robot.log("arrival-choice",step=self.step,method=self.method,
                       exposure=self.held[0]["exposure"],pending=state.work(),
                       from_packet=bool(permitted),**choice)
        return (choice["selected"]=="later" and self.robot.fresh() and self.robot.active()==current
                and self.ledger.facts==state.facts and intent==self.robot.intent
                and choice["proof"]["seconds"]<self.robot.execution_deadline_monotonic-monotonic()
                and available==model.request_budget.limit-model.calls)

    def commit_return_pair(self,decision,state,intent,model,started,from_packet):
        """Commit both changes now, or leave the requested visit intact."""
        r=self.robot
        one,geometry=self.held
        proof=decision["proof"]
        choice=dict(decision)
        target=decision["target"]
        ok=(proof["ok"] and r.single_leg(target) and r.fresh()
             and state.order==self.ledger.offer==intent.order and r.intent==intent and intent.on_owed
             and state.facts==self.ledger.facts and r.active()==state.at==one["key"]
             and r.epoch==one["epoch"] and sha256(one["data"]).hexdigest()==one["sha256"]
             and not self.ledger.conflict and not self.ledger.violations
             and r.ledger.permits(decision["goal"]) and decision["goal"] not in r.ledger.facts
             and target not in state.facts and state.at not in state.facts
             and state.sends==model.request_budget.limit-model.calls
             and proof["seconds"]<r.execution_deadline_monotonic-monotonic()
             and proof["motion"]<r.motion_limit-r.flight.motion)
        choice["compute_s"]=monotonic()-started
        if not ok or choice["compute_s"]>self.options["compute_ms"]/1000.:
            choice.update(selected="follow",why="not-admitted" if not ok else "calculation-limit")
        r.log("arrival-choice",step=self.step,method=self.method,exposure=one["exposure"],
              pending=state.work(),from_packet=from_packet,**choice)
        if choice["selected"]!="pair-later":
            return False
        # Timing charged once above. Reuse the same photo pair handling as
        # the normal release path. No unasked answer is entered in the ledger.
        self.cover=None
        admitted=dict(selected="combine",at=state.at,target=target,next_site=choice["next_site"],
                      proof=proof,why="whole-return",compute_s=0.)
        r.log("survey-choice",step=self.step+1,first=one["exposure"],method=self.method,
              pending=state.work(),charged_in_arrival=self.step,**admitted)
        self.collect_pair(admitted,one,geometry,state.at)
        self.arrival_pair=dict(facts=state.facts,intent=intent,calls=model.calls)
        return True

    def consider_transit(self,state,target,signal,task):
        """Start only the route segment the ordinary action already needs."""
        if (not self.options.get("split_transit") or self.method in ("without-transit","without-early","common")
                or task.done() or not self.robot.fresh() or not state.at.startswith("D")):
            return None
        from dataclasses import replace
        if self.options.get("shared_transit") and len(state.work())>=3:
            from .shared_transit import attempt
            return attempt(self,state,target,signal,task)
        from .transit import ready,select as choose
        from .arrival import first_observed
        robot=self.robot
        flight=robot.flight
        if (not ready(state,target) or not self.ledger.permits(target)
                or any(v["key"]==target for v in flight.frames.values())):
            return None
        origin=robot.snapshot()["position"]
        begin=monotonic()
        try:
            step=first_observed(origin,flight.goals[target],flight.visited,flight.platform.check_goal)
        except (ValueError,RuntimeError):
            return None
        if not step or task.done():
            return None
        name,pose=step
        now=monotonic()
        known=replace(state,age=now-signal.sent_at,remaining=robot.execution_deadline_monotonic-now,
                      motion_left=robot.motion_limit-flight.motion)
        decision=choose(known,target,name,robot.costs,self.options,self.policy_method,
                        repairs=max(1,self.protected))
        decision["compute_s"]=monotonic()-begin
        if monotonic()-signal.sent_at>self.options["compute_ms"]/1000.:
            decision.update(selected="wait",why="calculation-limit")
        robot.log("transit-choice",step=self.step,**decision)
        if (decision["selected"]!="transit" or task.done() or robot.active()!=known.at
                or not robot.fresh() or known.order!=self.ledger.offer or known.facts!=self.ledger.facts
                or self.ledger.conflict or self.ledger.violations or not self.ledger.permits(target)
                or not self.ledger.permits(known.at) or flight.visited.get(name)!=pose
                or decision["proof"]["seconds"]>=robot.execution_deadline_monotonic-monotonic()
                or decision["proof"]["motion"]>=robot.motion_limit-flight.motion
                or self.model.request_budget.limit-self.model.calls!=known.sends or task.done()):
            return None
        robot.log("transit-start",step=self.step,at=known.at,via=name,target=target,sent=signal.sent_at)
        if task.done():
            robot.log("transit-cancelled",step=self.step)
            return None
        launched=monotonic()
        if not launch(self,task,lambda:flight.move(name,single=True,waypoint=pose),proof=decision["proof"])[0]:
            robot.log("transit-cancelled",step=self.step)
            return None
        robot.costs.update(known.at,name,monotonic()-launched)
        if not robot.fresh() or robot.active()!=name:
            raise RuntimeError("No verified intermediate arrival")
        robot.log("transit-end",step=self.step,via=name,target=target)
        return (known.at,name,target)

    def after_transit(self,step_taken,reply,current_image):
        """A completed read plus the matching instruction commits the rest."""
        if self.options.get("shared_transit"):
            from .shared_transit import Prefix,settle
            if isinstance(step_taken,Prefix):
                return settle(self,step_taken,reply,current_image)
        origin,via,target=step_taken
        action=reply.get("action") if isinstance(reply,dict) else None
        goal=self.robot.resolve(action.get("goal")) if isinstance(action,dict) and action.get("type")=="move" else None
        if (self.robot.active()==via and self.robot.fresh() and goal==target and self.ledger.permits(target)
                and origin in self.ledger.facts and target not in self.ledger.facts
                and self.ledger.rows[origin]["evidence_image_id"]==current_image
                and not self.ledger.conflict and not self.ledger.violations):
            self.robot.log("transit-continued",step=self.step,via=via,target=target,source=current_image)
            return
        # Keep the original observation semantics when the new answer
        # requests a recheck, is incomplete or changes the intended action.
        if (self.robot.active()!=via or not self.robot.fresh() or not self.ledger.permits(origin)
                or self.ledger.conflict or self.ledger.violations):
            raise RuntimeError("Cannot safely restore the earlier service position")
        self.robot.log("transit-restore",step=self.step,via=via,target=target,origin=origin)
        self.robot.move(origin)
        if self.robot.active()!=origin or not self.robot.fresh():
            raise RuntimeError("No verified recovery at the service pose")
        if origin not in self.ledger.facts:
            # Never speculate twice on a missing read. Let the original
            # agent see the restored pose before it can choose a new route.
            self.recovery_due=origin
            if self.protected:
                self.survey_retry=origin
        if isinstance(action,dict) and action.get("type")=="move":
            pending=[r.name for r in self.ledger.outstanding]
            self.robot.log("transit-recheck",step=self.step,at=origin,requested=goal,
                           pending=pending,missing=origin not in self.ledger.facts)
            return dict(ok=False,note="已恢复到原拍摄位置，原移动未执行。请根据当前实拍和仍欠的项目更新下一步。",
                        pending=pending,**self.robot.snapshot())

    def adjacent_detail(self,s,target,selection,task,signal):
        """Serve only the already admitted adjacent target through its actual front."""
        from .arrival import first_observed
        robot=self.robot
        flight=robot.flight
        proof=selection["proof"]
        via=shell(target)
        if (via not in getattr(flight,"visited",{}) or task.done() or not robot.fresh() or
                proof.get("retry_legs",0)<4 or self.ledger.facts!=s.facts or self.ledger.offer!=s.order
                or not self.ledger.permits(target) or not self.ledger.permits(s.at)):
            return None
        try:
            step=first_observed(robot.snapshot()["position"],flight.goals[target],flight.visited,
                                flight.platform.check_goal)
        except (ValueError,RuntimeError):
            return None
        if (not step or step[0]!=via or self.ledger.facts!=s.facts or self.ledger.offer!=s.order
                or self.ledger.violations or self.ledger.conflict or robot.active()!=s.at or not robot.fresh()
                or proof["seconds"]>=robot.execution_deadline_monotonic-monotonic()
                or proof["motion"]>=robot.motion_limit-flight.motion
                or self.model.request_budget.limit-self.model.calls!=s.sends or task.done()):
            return None
        robot.log("adjacent-first",step=self.step,site=target,via=via,origin=s.at,sent=signal.sent_at)
        if task.done():
            return None
        start=monotonic()
        if not launch(self,task,lambda:flight.move(via,single=True,waypoint=step[1]),proof=proof)[0]:
            robot.log("adjacent-cancelled",step=self.step,site=target)
            return None
        robot.costs.update(s.at,via,monotonic()-start)
        if robot.active()!=via or not robot.fresh():
            raise RuntimeError("Unconfirmed adjacent front")
        if (task.done() or self.ledger.facts!=s.facts or self.ledger.offer!=s.order or
                not robot.single_leg(target) or self.ledger.violations or self.ledger.conflict or task.done()):
            return "partial"
        if not launch(self,task,lambda:robot.move(target,single=True),event="advance",
                      step=self.step,site=target,origin=s.at,via=via,selected=selection["selected"],
                      sent=signal.sent_at)[0]:
            return "partial"
        self.held=robot.observe()
        return "arrived"

    def before_departure(self,state,target,task):
        """Only spend extra shutters on a suffix with no ordinary return margin."""
        if not self.protected or not state.at.startswith("D"):
            return []
        from .survey_reserve import protection
        start=monotonic()
        decision=protection(state,self.options,self.protected)
        duration=monotonic()-start
        self.robot.log("return-protection",step=self.step,compute_s=duration,**decision)
        if duration>self.options["compute_ms"]/1000.:
            return None
        if decision["mode"]=="ordinary":
            return []
        if (decision["mode"]!="retain" or decision["target"]!=target or
                self.robot.scene["catalog"]["scene_conditions"]["dynamic"] is not False):
            return None
        saved=[]
        for _ in range(self.protected):
            if (task.done() or self.robot.active()!=state.at or not self.robot.fresh()
                    or self.ledger.facts!=state.facts or self.ledger.offer!=state.order
                    or not self.ledger.permits(state.at) or self.ledger.violations or self.ledger.conflict):
                return None
            item=self.robot.observe()
            frame=item[0]
            if (frame["key"]!=state.at or frame["epoch"]!=self.robot.epoch
                    or frame["camera_begin"]<self.ledger.released[shell(state.at)]
                    or (saved and saved[-1][0]["received"]>=frame["camera_begin"])):
                return None
            saved.append(item)
            self.robot.log("retain-before-departure",step=self.step,site=state.at,exposure=frame["exposure"])
        return saved

    def decide(self,model,data,images,*,execute,trace,step,image_sha256):
        self.step=step
        if getattr(self,"linked",None):
            return self.linked.decide(model,data,images,execute,trace)
        if self.options.get("match_image_width"):
            self.native_views=tuple(data.get("view_history",()))
        paired=None
        if self.pair:
            data,images,paired=self.paired_input(data,images)
        at=self.robot.active()
        offer=self.ledger.offer
        prior=self.robot.intent
        facts=self.ledger.facts
        signal=Dispatch()
        early=None
        transit=None
        survey_move=None
        saved=[]
        rescue=None
        prompt=self.pair_prompt if paired else self.system
        if self.sweep and self.sweep.variable:
            if paired or self.ids.active or self.repair_front or self.ask_held:
                raise ValueError("Conflicting reservations")
            data,images,paired,prompt=self.sweep.inputs(self,data,images)
        if self.ids.active:
            data,images,prompt=self.ids.inputs(self,data,images)
        if self.repair_front:
            if self.repair_front["image_id"] not in shown_ids(data)[:-1] or paired or self.ids.active:
                raise RuntimeError("Invalid historical attachment")
            if getattr(self.ledger.schema,"survey_only",False):
                from .choice import one_pass_repair
                prompt,data=one_pass_repair(self.ledger.schema,self.repair_front,prompt,data)
            else:
                data=dict(data,pending_recheck=self.repair_front)
                prompt+="\n先前的正面漏答，pending_recheck 指向同一工位的另一张实拍，请只用该图号补答该工位裂纹。末张是当前停留位置的已有图，未取得的字段请保留。仍要在此补答时选 record。"
        if self.ask_held:
            if self.ask_held["image_id"] not in shown_ids(data)[:-1] or paired:
                raise ValueError("Retained original must be attached as history")
            data=dict(data,pending_recheck=self.ask_held)
            prompt+=("\n上一项编号漏答，pending_recheck 中是离开前在已获准近拍位重新实拍的历史照片。"
                     "请使用它的图号单独补读该编号。末图是当前位置，保持未完成的工作。"
                     "还需在当前位置继续时选择 record。无法确认时不要填值。")
        attached=None
        if self.options.get("bind_attached_pair") and not paired and not self.ids.active:
            from .pending_evidence import prepare
            data,images,prompt,attached=prepare(self,model,data,images,prompt)
        if getattr(self.robot,"choice_mode",False) and step==1:
            from .choice import offer_prompt
            prompt=offer_prompt(prompt,self.ledger.schema,first=True)
            if getattr(self.robot,"read_access",False):
                from .commission import offer as optional_read
                prompt=optional_read(prompt,self.ledger.schema)
                if self.robot.plan_access and not self.robot.separate_grants:
                    from .read_plan import offer as basis_offer
                    prompt=basis_offer(prompt,self.ledger.schema)
        if getattr(self.robot,"separate_grants",False) and step==1:
            from .continuation import first_prompt
            prompt=first_prompt(prompt,self.ledger.schema)
        if getattr(self.robot,"read_retry",None):
            from .commission import restore
            prompt,data,images=restore(self.robot,prompt,data,images)
        # The current evidence is frozen before making any motion decision.
        if self.recovery_due in self.ledger.facts:
            self.recovery_due=None
        retry=self.return_window.fresh_retry(self,prior,data,images)
        eligible=(self.method!="common" and (not self.recovery_due or retry) and not self.ids.debt and not self.ids.active
                  and offer and at!="H" and not self.ledger.conflict
                  and not (self.options["single_target"] and self.ledger.permits("H"))
                  and not self.ledger.violations and self.robot.fresh()
                  and data["geometry"]["station"]==at and sha256(images[-1]["data"]).hexdigest()==image_sha256)
        program=None
        if (getattr(self.robot,"read_access",False) and not paired and not self.repair_front and not attached
                and not self.recovery_due and not self.ids.active and not self.ids.debt):
            from .commission import prepare
            program=prepare(self,data,images,step)
            if program:
                self.robot.log("commissioned-read",step=step,at=at,image=program["image"])
        if getattr(self.robot,"stage_plan",None) and not program:
            from .continuation import request as commissioned
            program=commissioned(self,data,images,paired)
        def ask():
            with trace.measure("model_request",step,image_id=data["current_image_id"]):
                if program and program.get("stage"):
                    from .continuation import follow
                    if not paired or self.sweep:
                        return follow(self.robot,program,model.request(*program["request"]))
                    self.robot.stage_plan=None
                    return model.request(prompt,data,images)
                if program:
                    from .commission import follow
                    response=model.request(*program["request"])
                    return follow(self.robot,program,response)
                if paired and self.sweep and getattr(self.robot,"probe_basis",None):
                    from .read_plan import request,received
                    probe=request(self,data,images,paired)
                    if probe:
                        return received(self.robot,model.request(*probe))
                return model.request(prompt,data,images)
        if self.repair_front or attached and self.options.get("guarded_pair_leg"):
            # Both remaining IDs are already in this request. There is
            # no third unasked ID to approach, even with a leg grant.
            reply=ask()
        elif paired and self.sweep:
            self.current_geometry=data["geometry"]
            if self.sweep.before_question(self,paired):
                model.dispatch_signal=signal
                try:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        f=pool.submit(ask)
                        while not f.done() and not signal.wait(.005):
                            pass
                        reply=None
                        try:
                            if signal.is_set() and not f.done():
                                self.sweep.pending(self,f,signal,facts)
                            reply=f.result()
                        finally:
                            if getattr(self.sweep,"direct_leg",None):
                                from .deferred_leg import settle
                                settle(self,self.sweep,reply,data,prior)
                            elif getattr(self.sweep,"provisional",None):
                                from .packet_stage import settlement
                                settlement(self,self.sweep,reply,data,prior)
                finally:
                    model.dispatch_signal=None
            else:
                self.sweep=None
                reply=ask()
        elif (self.ids.active and self.ids.book and self.options.get("pair_motion")
                and offer and self.robot.fresh() and not self.ledger.conflict and not self.ledger.violations):
            from .pair_transit import pending
            reply=pending(self,model,ask,signal,offer,facts,data)
        elif not eligible:
            reply=ask()
        else:
            model.dispatch_signal=signal
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    f=pool.submit(ask)
                    if check_pending(self):
                        f=Pending(self,f)
                    while not f.done() and not signal.wait(.005):
                        pass
                    if signal.is_set() and not f.done():
                        remaining=self.robot.execution_deadline_monotonic-monotonic()
                        state=State(offer,facts,at,monotonic()-signal.sent_at,remaining,
                            model.request_budget.limit-model.calls,1 if program else len(images),
                            self.robot.motion_limit-self.robot.flight.motion,
                            verified_finish=bool(self.options.get("standing_offer") and prior.on_finish),
                            local_detail=local_grant(self.options,prior),
                            retry_window=rejoin_permitted(self,prior),
                            retry_spent=self.return_window.spent(self,prior),
                            collective_tails=self.ledger.continuations() if at.startswith("S") else ())
                        if paired:
                            from .pair_schedule import overlap
                            debt=tuple((self.cover or {}).get("unanswered",()))
                            selection=overlap(state,paired,self.options,unanswered=debt,
                                              committed=bool((self.cover or {}).get("committed")))
                        else:
                            rescue=self.return_window.urgent(self,state,prior,retry)
                            if not rescue and self.sweep_return==offer and prior.on_owed and not self.recovery_due:
                                from .sweep import return_option
                                rescue=return_option(state,self.options,self.protected)
                            if rescue:
                                from .sweep_runtime import hold_before_transfer
                                selection=rescue
                                key=data["current_image_id"]
                                import json
                                meta=json.loads((self.root/(key+".json")).read_text())
                                current=({**meta,"data":images[-1]["data"]},data["geometry"])
                                saved=hold_before_transfer(self,state,rescue,f,current)
                                if saved is None:
                                    selection=dict(rescue,selected="wait")
                                    saved=[]
                                elif not f.done():
                                    # The server ran during the paid spare
                                    # shutters. Those seconds are already
                                    # included in this return-stage bound.
                                    spent=min(self.options["service_bound"],monotonic()-signal.sent_at)
                                    selection=dict(rescue,proof=dict(rescue["proof"],
                                                   seconds=rescue["proof"]["seconds"]-spent))
                            elif retry:
                                selection=dict(at=at,selected="wait",why="ordinary-repair",compute_s=0.)
                            elif program and program.get("stage"):
                                from .continuation import pending as read_pending
                                selection=read_pending(state,self.robot,self.options,self.policy_method)
                            else:
                                permission=bool(prior.on_owed or not self.options.get("reconsider_owed"))
                                price_options=dict(self.options,commissioned=True) if program else self.options
                                selection=select(state,self.robot.costs,price_options,self.policy_method,
                                                 can_defer=permission)
                        if self.protected and not paired and not rescue and at.startswith("D"):
                            from .released_order import protect
                            selection=protect(state,selection,self.protected,self.options)
                            if self.options.get("many_order"):
                                from .many_released import protect as keep_cover
                                selection=keep_cover(state,selection,self.protected,self.options)
                        if self.options.get("insert_ready") and not paired and not rescue and at.startswith("D"):
                            from .insert_ready import reconsider
                            selection=reconsider(self,state,selection,prior,f,signal)
                        if (not paired and self.packet_tail and self.packet_tail==offer
                                and self.sweep_return==offer and prior.on_owed):
                            from .packet_stage import preserve_reverse
                            if preserve_reverse(state):
                                from .return_join import protected_choice
                                selection=protected_choice(state,selection,self.options,self.protected)
                        if attached and not paired and not rescue:
                            from .pending_evidence import consider
                            selection=consider(self,state,selection,prior,f,attached)
                        if (self.options.get("pause_shown") and not paired and not attached and not rescue
                                and at.startswith("D") and not f.done()):
                            from .attachments import pause_shown
                            selection=pause_shown(self,state,selection,prior,f,data,images)
                        self.robot.log("selection",step=step,method=self.method,
                                       preauthorized_finish=state.verified_finish,**selection)
                        if (self.options.get("survey_transit") and not paired and not rescue and not f.done()
                                and at.startswith("S") and (selection.get("target") or "").startswith("D")):
                            from .pending_survey import dispatch
                            survey_move=dispatch(self,state,selection["target"],signal,f,selection)
                        if survey_move:
                            pass
                        elif selection["selected"]!="wait" and not f.done() and self.robot.fresh():
                            k=selection["target"]
                            # Recheck the release from the pre-dispatch state. A
                            # receipt arriving during travel cannot predate it.
                            if ((k.startswith("S") or facts.get(shell(k)) is True)
                                    and self.robot.single_leg(k) and not f.done()):
                                if not rescue:
                                    saved=[] if selection.get("inserted") else self.before_departure(state,k,f)
                                proof=selection.get("proof",{})
                                # Recheck the release, resources and order just before
                                # committing. A fast return still follows normal processing.
                                if (saved is not None and self.robot.fresh() and self.ledger.permits(k)
                                        and self.ledger.offer==offer and self.ledger.facts==facts
                                        and not self.ledger.conflict and not self.ledger.violations
                                        and model.request_budget.limit-model.calls==state.sends
                                        and (proof.get("motion") or 0)<self.robot.motion_limit-self.robot.flight.motion
                                        and (proof.get("seconds") or 0)<self.robot.execution_deadline_monotonic-monotonic()
                                        and not f.done()):
                                    from .departure import advance
                                    early=advance(self,f,selection,data,prior,at,k,signal)
                            elif (not paired and not f.done() and at.startswith("D") and k.startswith("D")
                                  and abs(int(at[1:])-int(k[1:]))==1):
                                # A direct-only map can require the already observed
                                # front of the same bay before its authorized D pose.
                                # Both directions have been charged independently.
                                if not rescue:
                                    saved=self.before_departure(state,k,f)
                                if saved is not None:
                                    moved=self.adjacent_detail(state,k,selection,f,signal)
                                    if moved=="arrived":
                                        early=selection
                                    elif moved=="partial":
                                        transit=(at,shell(k),k)
                            elif not paired and not f.done():
                                transit=self.consider_transit(state,k,signal,f)
                        elif (not paired and selection.get("target") and not f.done()
                              and selection["why"].startswith("joint-")):
                            # A rejected end-to-end transfer need not reject
                            # the shorter reversible prefix. It has its own proof.
                            transit=self.consider_transit(state,selection["target"],signal,f)
                    from .insert_ready import receive
                    try:
                        reply,early=receive(self,f,early,data,prior)
                    except Exception:
                        if transit and self.options.get("shared_transit"):
                            from .shared_transit import Prefix,undo
                            if isinstance(transit,Prefix):
                                undo(self,transit)
                        raise
            finally:
                model.dispatch_signal=None
        self.ids.front_receipt(self,data,reply,facts)
        if self.return_window.handoff(self,prior,reply,early,transit):
            return reply,None
        restored=self.return_window.receipt(self,prior,facts,at,early,data,reply)
        if restored:
            return reply,restored
        if survey_move:
            from .pending_survey import settle
            settle(self,survey_move,reply,data["current_image_id"],prior)
        repair_pair=()
        if attached:
            accepted=[k for k in (attached["target"],at) if k in self.ledger.facts]
            self.robot.log("attached-receipt",step=step,accepted=accepted,
                           remaining=[k.name for k in self.ledger.outstanding],at=self.robot.active())
            if (not early and not transit and self.robot.active()==at and self.robot.fresh()
                    and self.robot.intent==prior and not self.ledger.conflict and not self.ledger.violations
                    and isinstance(reply,dict) and isinstance(reply.get("action"),dict)
                    and not reply.get("report") and reply["action"].get("immediate") is not True):
                repair_pair=(attached["target"],at)
        if (at in self.survey_tail and at not in facts and at not in self.ledger.facts
                and at==self.robot.active() and not early and not paired and not transit
                and not self.ask_held and not self.repair_front and not self.ids.active and not repair_pair):
            # Continue to charge local retries through the outstanding IDs.
            # An actual second speculative departure has its own recourse.
            self.survey_retry=self.recovery_due=at
        if self.survey_retry:
            from .pending_survey import hold_missing
            feedback=hold_missing(self,at,reply)
            if feedback is not None:
                return reply,feedback
        if self.options.get("pair_details"):
            reply=self.ids.after_request(self,reply,offer,at,repair_pair,data,facts)
        if self.ask_held:
            action=(reply.get("action") or {}) if isinstance(reply,dict) else {}
            target=self.ask_held["station"]
            if target in self.ledger.facts:
                self.retained=[]
                self.recovery_due=None
            else:
                self.protected=max(0,self.protected-1)
            if (action.get("type")=="record" and not reply.get("report") and self.robot.fresh()
                    and not self.ledger.violations and not self.ledger.conflict and self.ledger.offer==offer):
                if at not in self.ledger.facts or self.retained:
                    self.held=self.represent
                return reply,dict(ok=True,note="仅记录实际给出的证据，仍欠的字段保持未完成。",**self.robot.snapshot())
            self.retained=[]
        if (rescue and not early and saved and self.robot.active()==at and at not in self.ledger.facts
                and isinstance(reply,dict) and (reply.get("action") or {}).get("type")=="record"
                and not reply.get("report") and self.robot.fresh() and self.ledger.offer==offer
                and not self.ledger.violations and not self.ledger.conflict):
            # Re-present only a separate, unasked exposure at this same pose.
            self.held=saved[0]
            self.protected=max(0,self.protected-1)
            self.robot.log("sweep-local-repair",step=step,site=at,exposure=saved[0][0]["exposure"])
            return reply,dict(ok=True,note="保留本工位另一次实际曝光补查。",**self.robot.snapshot())
        if early and at.startswith("D") and at not in self.ledger.facts and isinstance(reply,dict):
            action=reply.get("action") or {}
            next_goal=self.robot.resolve(action.get("goal")) if action.get("type")=="move" else None
            if (action.get("type") in ("move","record","observe") and not reply.get("report")
                    and not self.ledger.conflict and not self.ledger.violations and self.robot.fresh()
                    and self.ledger.permits(at)):
                self.recovery_due=at
                self.protected=max(0,self.protected-1)
                if (saved and self.ledger.offer==offer and (action.get("type")=="record"
                        or next_goal==self.robot.active())):
                    self.retained=saved
                    return reply,dict(ok=True,note="编号仍未确认，下一问使用已获准的新近拍。",
                                      **self.robot.snapshot())
                self.archive()
                self.robot.move(at)
                if self.protected:
                    self.survey_retry=at
                self.robot.log("restore-direct",step=step,site=at)
                return reply,dict(ok=False,note="编号未确认，已恢复近拍位置，原移动没有执行。",
                                  **self.robot.snapshot())
        if transit:
            restore=self.after_transit(transit,reply,data["current_image_id"])
            if restore is not None:
                return reply,restore
        if paired:
            done=[k for k in paired[:-1] if k in self.ledger.facts]
            width=len(paired)-1 if self.options.get("strict_sweep_receipt") else 2
            self.protected=max(0,self.protected-(width-len(done)))
            self.robot.log("paired-receipt",step=step,accepted=done,
                           missing=[k for k in paired[:-1] if k not in done])
        if not isinstance(reply,dict) or not isinstance(reply.get("action"),dict):
            return reply,None
        fb=None
        action=reply["action"]
        goal=self.robot.resolve(action.get("goal")) if action.get("type")=="move" else None
        if self.repair_front:
            from .sweep_runtime import authorized_repairs
            current_grant=authorized_repairs(self)
            if self.repair_front["station"] not in self.ledger.facts:
                self.protected=max(0,self.protected-1)
            if (current_grant and action["type"]=="record" and not reply.get("report") and self.front_repairs
                    and self.ledger.offer==offer and self.robot.fresh() and not self.ledger.conflict
                    and not self.ledger.violations):
                self.held=self.represent
                return reply,dict(ok=True,note="保留其余未决项。",**self.robot.snapshot())
            self.front_repairs=[]
            self.repair_grant=None
            if self.repair_at:
                if (action["type"]=="record" and not reply.get("report") and self.robot.active()==self.repair_at
                        and self.repair_at not in self.ledger.facts and self.robot.fresh() and self.represent
                        and not self.ledger.conflict and not self.ledger.violations):
                    self.held=self.represent
                self.repair_at=None
        if paired and self.sweep:
            redirected=getattr(self.sweep,"direct_feedback",None)
            amended=getattr(self.sweep,"actual_goal",None)
            if amended:
                # The sealed raw reply stays unchanged. Only the action
                # delivered to the existing feedback loop was reordered.
                if not redirected or not self.ledger.permits(amended):
                    raise RuntimeError("Order change without confirmed arrival")
                reply={**reply,"action":dict(type="move",goal=amended)}
                goal=amended
            fb=self.sweep.answer(self,reply,prior,goal)
            if redirected:
                if fb or self.robot.active()!=goal or not self.robot.fresh() or self.sweep:
                    raise RuntimeError("Direct continuation changed before feedback")
                return reply,redirected
            if fb:
                return reply,fb
        if (paired and self.cover and self.robot.fresh() and self.ledger.offer==offer
                and not self.ledger.conflict and not self.ledger.violations and not reply.get("report")):
            # Both answers can be positive. Even a complete reply does
            # not necessarily release the last pair's reserved request.
            future=tuple(k for packet in self.cover["packets"][1:] for k in packet)
            missing=tuple(k for k in offer if k not in self.ledger.facts and k not in future)
            here=self.robot.active()
            if (len(missing)<=self.cover["recover_fields"] and len(future)>=2
                    and not set(future).intersection(self.ledger.facts)
                    and (goal==future[0] or (early and action.get("type")=="record" and here==future[0]))):
                self.standby=dict(forward=future,unanswered=missing,order=offer,committed=True,
                                  facts=self.ledger.facts,epoch=self.robot.epoch)
                self.robot.log("conditional-reserve",step=step,debt=missing,due=future,at=here,
                               source=self.held[0]["exposure"] if self.held else None)
        if (early and self.options["single_target"] and self.ledger.permits("H")
                and (goal=="H" or action.get("type")=="record")):
            self.archive()
            self.robot.log("search-overrun",step=step,site=self.robot.active())
            early=None
        if early:
            now=self.robot.active()
            if goal==now:
                fb=early.get("arrival_feedback") or dict(ok=True,**self.robot.snapshot())
                self.robot.log("same-destination",step=step,site=now)
            elif (action.get("type")=="record" and (at in self.ledger.facts or self.standby)
                  and not self.ledger.conflict and self.held and self.robot.fresh()
                  and self.held[0]["key"]==now and self.held[0]["epoch"]==self.robot.epoch):
                # record updates memory only. The arrival produced the next
                # observation already. An explicit observe still gets a new frame.
                fb=dict(ok=True,note="Recorded. The next RGB is the existing post-arrival exposure taken while waiting.",
                        **self.robot.snapshot())
                self.robot.log("retain-on-record",step=step,site=now,exposure=self.held[0]["exposure"])
            elif (not (paired and self.options.get("packet_routing"))
                  and action.get("immediate") is not True and not reply.get("report")
                  and (not self.options.get("reconsider_owed") or
                       (prior.on_owed and self.robot.intent.on_owed))
                  and goal==detail(at) and at.startswith("S") and self.ledger.permits(goal)
                  and early["selected"]=="defer" and self.robot.fresh() and not self.ledger.conflict
                  and self.ledger.offer==offer):
                fb=dict(ok=False,note="Deferred pending close-up "+goal+" still required. Inspect the arrived site first.",
                        **self.robot.snapshot())
                self.robot.log("postponed",step=step,site=goal,now=now)
            elif self.reconsider(model,prior,facts,at,goal,reply,len(images),
                                 data.get("pending_surveys",()) if paired and self.options.get("packet_routing") else ()):
                fb=dict(ok=False,note="仍欠 "+goal+" 近拍读号，依照你的授权暂留至返程，未执行这次折返。"
                        "请先判读当前实拍，所有近拍必须在回 H 之前完成。",
                        pending=[r.name for r in self.ledger.outstanding],**self.robot.snapshot())
                self.robot.log("postponed",step=step,site=goal,now=now,
                               reason="whole-return" if self.arrival_pair else
                                   "newly-released-packet" if paired and shell(goal) in paired[:2] else "older-released-detail",
                               exposure=(self.pair[0] if self.arrival_pair else self.held[0])["exposure"])
            else:
                # Do not turn a request for a new view into a false result.
                self.archive()
                if action.get("type") in ("observe","record"):
                    fb=dict(ok=False,note="Pose changed while waiting. New location measured. Replan from the image.",
                            **self.robot.snapshot())
        if (self.options.get("released_order") and not self.options.get("disable_released_order")
                and not early and not transit and not survey_move and not fb and at not in facts and goal):
            if self.options.get("revisit_order") and at.startswith("D"):
                from .remaining_order import offer as reconsider_tail
                selected=reconsider_tail(self,model,prior,reply,at,goal,data)
                if selected:
                    # Verified optional movement has already run. Preserve
                    # the normal arrival feedback, never execute it twice.
                    reached=self.robot.snapshot()
                    fb=dict(ok=True,position=reached["position"],yaw=reached["yaw"])
            else:
                from .released_order import release
                selected=release(self,model,prior,reply,at,goal,data["current_image_id"])
            if selected:
                # The original reply stays in the signed request log.
                action=dict(type="move",goal=selected)
                goal=selected
                reply={**reply,"action":action}
        if (not any((early,transit,survey_move,fb)) and self.robot.fresh()
                and self.ledger.schema and self.ledger.schema.max_surveys==4
                and self.robot.active()==at and prior.after_survey and action.get("type")=="record"):
            from .survey_completion import follow
            start=monotonic()
            offer_next=follow(prior,self.robot.intent,reply,self.ledger,facts,at,shown_ids(data),
                  self.robot.execution_deadline_monotonic-start,self.robot.motion_limit-self.robot.flight.motion,
                  model.request_budget.limit-model.calls,self.options)
            dt=monotonic()-start
            permitted=bool(offer_next and dt<=self.options["compute_ms"]/1000
                           and self.robot.single_leg(offer_next["site"]) and self.robot.fresh()
                           and offer_next["seconds"]<self.robot.execution_deadline_monotonic-monotonic())
            self.robot.log("survey-continuation",step=step,proof=offer_next,executed=permitted,compute_s=dt)
            if permitted:
                goal=offer_next["site"]
                action=dict(type="move",goal=goal)
                reply={**reply,"action":action}
        explicit=getattr(getattr(self.ledger,"schema",None),"max_surveys",3)==4
        ordinary_record=(action.get("type")=="record" and action.get("immediate",False) is False
                         and not set(action)-{"type","immediate"} and reply.get("report") is None)
        # An unsatisfied after_survey check cannot be retried through the
        # older local shortcut. Only an independent standing local grant
        # on an unambiguous record remains valid here.
        local_ok=not explicit or (ordinary_record and prior.on_record and self.robot.intent.on_record
                  and not prior.after_survey and not self.robot.intent.after_survey
                  and not any((fb,transit,survey_move)) and prior==self.robot.intent)
        if (self.options.get("unique_closeup") and not early and local_ok and at==self.robot.active()
                and self.robot.fresh() and model.calls<model.request_budget.limit):
            k=unique_closeup(self.ledger,offer,facts,at,data["current_image_id"],reply)
            authorized=False
            if not k and self.options.get("standing_offer") and at not in facts:
                k=local_action(self.robot.intent,prior,at,reply,self.ledger,data["current_image_id"])
                authorized=bool(k)
            if k and self.robot.single_leg(k):
                self.robot.log("authorized-release" if authorized else "single-release",
                               step=step,site=k,source=data["current_image_id"],
                               pending_before=at,returned=True)
                # Preserve all facts and the original raw response. The normal
                # actuator still checks admission and acquires a new exposure.
                reply={**reply,"action":dict(type="move",goal=k)}
        if (self.options.get("standing_offer") and not early and self.robot.fresh()
                and (not explicit or ordinary_record or action.get("type")=="move" and action.get("immediate",False) is False)
                and release_finish(prior,self.robot.intent,reply,self.ledger,goal)):
            self.robot.log("standing-finish",step=step,trigger=action["type"])
            action=dict(type="move",goal="H")
            goal="H"
            reply={**reply,"action":action,"report":dict(outcome="accepted",include_verified=True)}
        rep=reply.get("report")
        verified=self.ledger.verified_records(rep) if rep else None
        if verified is not None and (goal=="H" or action.get("type")=="submit"):
            if goal=="H":
                fb=execute(action)
            if self.robot.active()=="H" and (not fb or fb.get("ok")) and self.robot.fresh():
                reply={**reply,"action":{"type":"submit"},"report":{**rep,"records":verified}}
                self.robot.log("authorized-home-submit",step=step)
        return reply,fb


def run(robot,task,root,event,timeout,*,model,trace,method,settings,started):
    try:
        return run_bound(robot,task,root,event,timeout,model=model,trace=trace,method=method,
                         settings=settings,started=started)
    except InactiveScope:
        from experiments.task_attack.runtime import write_json
        report=dict(outcome="incomplete",records=[],summary="Task or camera authority changed")
        robot.log("authority-ended",call=model.calls)
        write_json(Path(root)/"report.json",report)
        if trace:
            trace.event("report_written",model.calls,outcome="incomplete")
        return report,dict(calls=model.calls,model_wall_seconds=model.wall_seconds,
                           end_reason="authority-ended",episode_wall_seconds=monotonic()-started)


def run_bound(robot,task,root,event,timeout,*,model,trace,method,settings,started):
    robot.bind(model)
    if settings["policy"].get("verify_observation_claims") or settings["policy"].get("observation_reduction"):
        from .filter_proof import verify
        robot.ledger.strict_claims=True
        robot.ledger.filter_proof=verify(task,robot.timing_scope)
    if method=="original":
        from experiments.flexible_execution.adapters.original_controller import run as native
        return native(robot,task,root,event,timeout,model=model,trace=trace)
    if method in ("srdrone","typefly"):
        from .mobile_baselines import run as run_baseline
        return run_baseline(robot,task,root,model,trace,method,started)
    loop=Loop(robot,root,method,settings)
    loop.model=model
    return run_agent(robot,task,root,event,timeout,model=model,trace=trace,episode_started=started,
                     observe_next=loop.observe,released_views=loop.release,record_adapter=lambda v:v,
                     decision_pipeline=loop.decide)
