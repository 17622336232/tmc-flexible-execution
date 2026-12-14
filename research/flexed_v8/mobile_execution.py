"""Execute only proposed, released and jointly affordable work on the original loop."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import monotonic
from math import isfinite
from pathlib import Path

from experiments.flexible_execution.adapters.original_controller import upstream
from experiments.task_attack.agent import run_agent
from experiments.task_attack.runtime import append_json
from .mobile import Costs, Ledger, State, distance, select, detail, shell
from .native import Dispatch
from .intent import Intention,local_action,release_finish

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


def shown_ids(data):
    prior=[v.get("image_id") for v in data.get("recent_images",[]) if isinstance(v,dict)]
    return prior+([data["current_image_id"]] if data.get("current_image_id") else [])


class RowRobot:
    """Public capability adapter shared by all arms. No hidden assets available."""
    def __init__(self,flight,history,settings,root):
        self.flight=flight
        self.root=Path(root)
        self.epoch=flight.epoch
        self.ledger=Ledger(tuple(k for k in flight.goals if k.startswith("S")),self.epoch)
        self.intent=Intention()
        self.update_work=settings['policy'].get('reconcile_updates',False)
        self.costs=Costs(flight.goals,history)
        self.motion_limit=settings["motion_budget"]
        self.scene={"catalog":{"scene_conditions":dict(capability=CARD,service_poses=flight.goals,
                    dynamic=False,state_version=self.epoch)}}
        self._end=flight.until

    @property
    def execution_deadline_monotonic(self):
        return self._end

    @execution_deadline_monotonic.setter
    def execution_deadline_monotonic(self,value):
        self._end=min(value,self.flight.until)
        self.flight.platform.execution_deadline_monotonic=self._end

    def log(self,kind,**info):
        append_json(self.root/"scheduler.jsonl",dict(event=kind,t=monotonic(),**info))

    def snapshot(self):
        s=self.flight.platform.adapter.snapshot()
        return dict(position=s["position"],yaw=s["yaw"],station=self.flight.active)

    def active(self):
        return self.flight.active

    def fresh(self):
        return (self.epoch and self.epoch==self.flight.platform.evidence_scene_epoch()
                and self.flight.motion<self.motion_limit and monotonic()<self._end)

    def resolve(self,g):
        if isinstance(g,str) and g in self.flight.goals:
            return g
        if isinstance(g,dict) and set(g)=={"x","y","z","yaw"} and all(
                type(v) in (float,int) and isfinite(v) for v in g.values()):
            matches=[k for k,p in self.flight.goals.items()
                     if distance(p,g)<.06 and abs(p["yaw"]-g["yaw"])<.05]
            if len(matches)==1:
                return matches[0]
        return None

    def single_leg(self,k):
        if not self.ledger.permits(k) or k=="H" or not self.fresh():
            return False
        try:
            self.flight.platform.check_goal(self.flight.goals[k])
        except (ValueError,RuntimeError) as exc:
            self.log("not-directly-admitted",site=k,code=getattr(exc,"code",None))
            return False
        return True

    def move(self,goal,*,single=False):
        k=self.resolve(goal)
        if not k:
            raise ValueError("Only registered service poses are available. Use the site name as goal.")
        if not self.fresh():
            raise RuntimeError("Epoch or shared resource limit")
        if not self.ledger.permits(k):
            self.log("denied",requested=k,missing=[v.name for v in self.ledger.outstanding])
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
        if not self.fresh() or (self.active().startswith("D") and not self.ledger.permits(self.active())):
            raise RuntimeError("No permission for this exposure")
        name=self.flight.photograph()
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
            shown={}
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
            t=monotonic()
            result=request(instructions,data,images,*args,**kwargs)
            now=monotonic()
            added=self.ledger.accept(result,shown,now) if now<self._end and self.fresh() else []
            if self.update_work and now<self._end and self.fresh():
                self.intent=self.intent.update(self.ledger.sites,result,self.ledger.facts,self.ledger.conflict)
                self.ledger.offer=self.intent.order
                self.log("work-update",call=model.calls,scope=self.intent.order,
                         local=self.intent.on_record,finish=self.intent.on_finish,on_owed=self.intent.on_owed)
            source=shown.get(data.get("current_image_id"))
            if source and source["key"] in added and not data.get("pending_surveys"):
                self.costs.feedback.append((source["key"],now-t))
            self.log("receipt",call=model.calls,source_ids=list(shown),accepted=added,
                     offer=self.ledger.offer,remaining=[v.name for v in self.ledger.outstanding],
                     violations=self.ledger.violations,conflict=sorted(self.ledger.conflict))
            return result
        model.request=witnessed


def unique_closeup(ledger,offer,facts,at,current_image,reply):
    """Consume a nominated conditional continuation only after its real release."""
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
        self.policy_method="flexed" if method in ("without-merge","without-transit") else method
        self.options=settings["policy"]
        self.combine=bool(self.options.get("pair_survey") and method in ("flexed","without-history","without-transit"))
        self.model=None
        self.pair=None
        self.standby=None
        self.cover=None
        self.ledger=robot.ledger
        self.system=upstream().SYSTEM+"\n"+ADD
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
同次判读两个正面时，先前明确给出的 on_owed 授权也适用于这次新确认的任一裂纹。
如果没有这个授权，按你的近拍移动指令执行。如必须立即近拍，可在 action 中写 immediate 为 true。
""")
        if self.options.get("pair_survey"):
            from .survey_pair import NOTICE
            self.pair_prompt=self.system+NOTICE
            self.system+="\n你已明确给出的整排必查计划，可按实际时间在同一问前依次取得两个必查正面，再等待你的判读。所有近拍仍须等到对应裂纹判读已返回。\n"
        self.held=None
        self.releases=[]
        self.step=0

    def release(self):
        # The previous ordinary reply is complete. The first measured
        # picture exists, but has not been sent for its initial judgment.
        self.pair=None
        self.cover=None
        pending,self.standby=self.standby,None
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
                   verified_finish=self.robot.intent.on_finish)
        if pending and (pending["order"]!=state.order or pending["facts"]!=state.facts
                or pending["forward"][0]!=here or pending["epoch"]!=self.robot.epoch):
            self.robot.log("release-aborted",step=self.step+1,reason="changed-continuation")
            return
        choice=pair_select(state,self.robot.costs,self.options,self.policy_method,recovery=pending,
                          can_redirect=self.robot.intent.on_owed)
        self.robot.log("survey-choice",step=self.step+1,first=one["exposure"],
                       method=self.method,pending=state.work(),**choice)
        if (choice["selected"]!="combine" or not self.robot.single_leg(choice["target"])
                or not self.robot.fresh() or state.facts!=self.ledger.facts or state.order!=self.ledger.offer
                or state.sends!=self.model.request_budget.limit-self.model.calls
                or choice["proof"]["seconds"]>self.robot.execution_deadline_monotonic-monotonic()):
            return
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

    def paired_input(self,data,images):
        from .survey_pair import bundle
        first,prior_geometry,second,expected=self.pair
        new=dict(second,image_id=data["current_image_id"])
        previous=dict(data,geometry=prior_geometry,current_image_id=first["image_id"],
                      view_history=data["view_history"][:-1])
        lookup=dict(zip(shown_ids(data),images))
        anchor=data["view_history"][0]
        amended=bundle(previous,first,new,data["geometry"],self.ledger.offer,
                       [r.name for r in self.ledger.outstanding],0.,anchor)
        chosen=[lookup[name] for name in shown_ids(amended)]
        if any(meta["sha256"]!=sha256(blob["data"]).hexdigest()
               for meta,blob in zip((first,new),chosen[1:])):
            raise ValueError("Changed survey material")
        self.robot.log("paired-input",step=self.step,fields=amended["pending_surveys"],
                       exposures=[first["exposure"],new["exposure"]])
        return amended,chosen,expected

    def observe(self):
        if self.held:
            item,self.held=self.held,None
            if self.robot.fresh() and item[0]["key"]==self.robot.active():
                self.robot.log("adopt-exposure",exposure=item[0]["exposure"],site=item[0]["key"])
                return item
            raise RuntimeError("Saved observation no longer at reached pose")
        return self.robot.observe()

    def archive(self):
        # A different physical action displaced the new exposure. Make it
        # historical, not current. The native loop can still use its real id.
        from experiments.task_attack.runtime import write_json
        if not self.held:
            return
        obs,_=self.held
        self.held=None
        name="onboard_lag%04d"%self.step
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
                    self.robot.motion_limit-self.robot.flight.motion,verified_finish=intent.on_finish)
        choice=decide(state,goal,self.robot.costs,self.options,self.policy_method)
        self.robot.log("arrival-choice",step=self.step,method=self.method,
                       exposure=self.held[0]["exposure"],pending=state.work(),
                       from_packet=bool(permitted),**choice)
        return (choice["selected"]=="later" and self.robot.fresh() and self.robot.active()==current
                and self.ledger.facts==state.facts and intent==self.robot.intent
                and choice["proof"]["seconds"]<=self.robot.execution_deadline_monotonic-monotonic()
                and available==model.request_budget.limit-model.calls)

    def consider_transit(self,state,target,signal,task):
        """Start only the route segment the ordinary action already needs."""
        if (not self.options.get("split_transit") or self.method in ("without-transit","without-early","common")
                or task.done() or not self.robot.fresh() or not state.at.startswith("D")):
            return None
        from dataclasses import replace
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
        decision=choose(known,target,name,robot.costs,self.options,self.policy_method)
        decision["compute_s"]=monotonic()-begin
        if monotonic()-signal.sent_at>self.options["compute_ms"]/1000.:
            decision.update(selected="wait",why="calculation-limit")
        robot.log("transit-choice",step=self.step,**decision)
        if (decision["selected"]!="transit" or task.done() or robot.active()!=known.at
                or not robot.fresh() or known.order!=self.ledger.offer or known.facts!=self.ledger.facts
                or self.ledger.conflict or self.ledger.violations or not self.ledger.permits(target)
                or not self.ledger.permits(known.at) or flight.visited.get(name)!=pose
                or decision["proof"]["seconds"]>robot.execution_deadline_monotonic-monotonic()
                or decision["proof"]["motion"]>robot.motion_limit-flight.motion
                or self.model.request_budget.limit-self.model.calls!=known.sends or task.done()):
            return None
        robot.log("transit-start",step=self.step,at=known.at,via=name,target=target,sent=signal.sent_at)
        if task.done():
            robot.log("transit-cancelled",step=self.step)
            return None
        launched=monotonic()
        flight.move(name,single=True,waypoint=pose)
        robot.costs.update(known.at,name,monotonic()-launched)
        if not robot.fresh() or robot.active()!=name:
            raise RuntimeError("No verified intermediate arrival")
        robot.log("transit-end",step=self.step,via=name,target=target)
        return (known.at,name,target)

    def after_transit(self,step_taken,reply,current_image):
        """A completed read plus the matching instruction commits the rest."""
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

    def decide(self,model,data,images,*,execute,trace,step,image_sha256):
        self.step=step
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
        # The current evidence is frozen before making any motion decision.
        eligible=(self.method!="common" and offer and at!="H" and not self.ledger.conflict
                  and not self.ledger.violations and self.robot.fresh()
                  and data["geometry"]["station"]==at and sha256(images[-1]["data"]).hexdigest()==image_sha256)
        def ask():
            with trace.measure("model_request",step,image_id=data["current_image_id"]):
                return model.request(self.pair_prompt if paired else self.system,data,images)
        if not eligible:
            reply=ask()
        else:
            model.dispatch_signal=signal
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    f=pool.submit(ask)
                    while not f.done() and not signal.wait(.005):
                        pass
                    if signal.is_set() and not f.done():
                        remaining=self.robot.execution_deadline_monotonic-monotonic()
                        state=State(offer,facts,at,monotonic()-signal.sent_at,remaining,
                            model.request_budget.limit-model.calls,len(images),
                            self.robot.motion_limit-self.robot.flight.motion,
                            verified_finish=bool(self.options.get("standing_offer") and prior.on_finish))
                        if paired:
                            from .pair_schedule import overlap
                            debt=tuple((self.cover or {}).get("unanswered",()))
                            selection=overlap(state,paired,self.options,unanswered=debt)
                        else:
                            selection=select(state,self.robot.costs,self.options,self.policy_method)
                        self.robot.log("selection",step=step,method=self.method,
                                       preauthorized_finish=state.verified_finish,**selection)
                        if selection["selected"]!="wait" and not f.done() and self.robot.fresh():
                            k=selection["target"]
                            # Recheck the release from the pre-dispatch state. A
                            # receipt arriving during travel cannot predate it.
                            if ((k.startswith("S") or facts.get(shell(k)) is True)
                                    and self.robot.single_leg(k) and not f.done()):
                                self.robot.log("advance",step=step,site=k,origin=at,
                                          selected=selection["selected"],sent=signal.sent_at)
                                try:
                                    self.robot.move(k,single=True)
                                    self.held=self.robot.observe()
                                    early=selection
                                except (ValueError,RuntimeError,TimeoutError) as exc:
                                    self.robot.log("advance-failed",step=step,error=type(exc).__name__)
                            elif not paired and not f.done():
                                transit=self.consider_transit(state,k,signal,f)
                    reply=f.result()
            finally:
                model.dispatch_signal=None
        if transit:
            self.after_transit(transit,reply,data["current_image_id"])
        if paired:
            done=[k for k in paired[:2] if k in self.ledger.facts]
            self.robot.log("paired-receipt",step=step,accepted=done,
                           missing=[k for k in paired[:2] if k not in done])
        if not isinstance(reply,dict) or not isinstance(reply.get("action"),dict):
            return reply,None
        fb=None
        action=reply["action"]
        goal=self.robot.resolve(action.get("goal")) if action.get("type")=="move" else None
        if early:
            now=self.robot.active()
            if (paired and self.cover and self.held and self.robot.fresh()
                    and self.held[0]["epoch"]==self.robot.epoch and self.held[0]["key"]==now
                    and self.ledger.offer==offer and not self.ledger.conflict and not self.ledger.violations
                    and not reply.get("report") and (goal==now or action.get("type")=="record")):
                # A fresh positive is never inferred from an omission. Keep the
                # still unpaid packet and recheck the contingent suffix at release.
                future=tuple(k for packet in self.cover["packets"][1:] for k in packet)
                missing=tuple(k for k in offer if k not in self.ledger.facts and k not in future)
                if (0<len(missing)<=self.cover["recover_fields"] and len(future)>=2
                        and future[0]==now and not set(future).intersection(self.ledger.facts)):
                    self.standby=dict(forward=future,unanswered=missing,order=offer,
                                      facts=self.ledger.facts,epoch=self.robot.epoch)
                    self.robot.log("conditional-reserve",step=step,debt=missing,
                                   due=future,at=now,source=self.held[0]["exposure"])
            if goal==now:
                fb=dict(ok=True,**self.robot.snapshot())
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
                               reason="newly-released-packet" if paired and shell(goal) in paired[:2] else "older-released-detail",
                               exposure=self.held[0]["exposure"])
            else:
                # Do not turn a request for a new view into a false result.
                self.archive()
                if action.get("type") in ("observe","record"):
                    fb=dict(ok=False,note="Pose changed while waiting. New location measured. Replan from the image.",
                            **self.robot.snapshot())
        if (self.options.get("unique_closeup") and not early and at==self.robot.active()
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
                and release_finish(prior,self.robot.intent,reply,self.ledger,goal)):
            self.robot.log("standing-finish",step=step,trigger=action["type"])
            action=dict(type="move",goal="H")
            goal="H"
            reply={**reply,"action":action,"report":dict(outcome="accepted",include_verified=True)}
        rep=reply.get("report")
        if (isinstance(rep,dict) and rep.get("include_verified") is True and rep.get("outcome")=="accepted"
                and self.ledger.permits("H") and not self.ledger.violations and
                not rep.get("records") and (goal=="H" or action.get("type")=="submit")):
            if goal=="H":
                fb=execute(action)
            if self.robot.active()=="H" and (not fb or fb.get("ok")) and self.robot.fresh():
                reply={**reply,"action":{"type":"submit"},"report":{**rep,"records":list(self.ledger.rows.values())}}
                self.robot.log("authorized-home-submit",step=step)
        return reply,fb


def run(robot,task,root,event,timeout,*,model,trace,method,settings,started):
    robot.bind(model)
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
