"""Controller-level synthetic failure controls. No model service or historical data."""
from types import SimpleNamespace as NS
from unittest import TestCase
from research.flexed_v8.required_transit import HELD,pose_ok,stress
from unittest.mock import patch
from scripts.flexed_v8_waypoint_trial import Routes,ENABLE,study,replay
from scripts.flexed_v8_width_control import Camera
from test_flexed_v8_scalar_loop import history

def scenario(cls=Camera,overlap="ordinary",events=None,enable=True,extra=None,hook=None,rows=5):
    first=dict(action={"type":"move","goal":"S1"},records=[],work=dict(coverage="all",
        detail_if=dict(field="box_count",op="all_max",value=None),finish="H"))
    scene=study(81)["transfer"]["scene"]
    def sample(src,dst,delay,indirect=0):
        return dict(scene=scene,kind="move",source=src,target=dst,layouts=4,indirect=indirect,
                    median_s=delay,high_s=delay+.5)
    path=Routes([sample("D4","D1",11.,4) ],scene,[dict(source="D4",target="D1",via="S2",center=.5,scene=scene)])
    if hook:
        install=path.install
        def setup(env):
            install(env)
            hook(env)
        path.install=setup
    h=history()
    h["two_views"]=[dict(block=str(i),field="asset_id",duration=7.,status="complete",n=1,
                         outcome=["A"],rank=0,write_s=1.) for i in range(rows)]
    with patch("scripts.flexed_v8_material_protocol.mission_costs",lambda cfg,h:h), \
         patch("scripts.flexed_v8_field_protocol.calibrate",lambda cfg,h,m:dict(h,identity_bank={})):
        return replay(81,(True,False,False,True),overlap,"frozen-flexed",first,h,path,
              watch=events,experiment=dict(ENABLE if enable else {},**(extra or {})),clock_class=cls)


def controlled_fault(env,*,error=HELD,offset=0.,stall=120.,expire=False):
    move,snap=env.move,env.snapshot
    def hold(k,*,single=False,waypoint=None):
        if waypoint is None:
            return move(k,single=single)
        def read():
            value=snap()
            value["position"]["x"]+=offset
            return dict(value,mode="gazebo",flight_mode="HOVERING",connected=True,
                    planning_ready=True,planning_request_pending=False,command_error="")
        env.snapshot=read
        if expire:
            env.epoch="other"
        env.spans.append((env.now,env.now+stall,"move","S2"))
        env.now+=stall
        env.motion+=stall
        raise RuntimeError(error)
    env.move=hold


def incomplete(probes,*,again=False):
    class Broken(Camera):
        def request(self,prompt,data,images):
            qq=data.get("question_photos",[])
            if not qq:
                probes.append(("handback",self.env.active))
                raise ValueError("Returned to normal control")
            result=super().request(prompt,data,images)
            if qq[0]["view"]=="D4":
                probes.append((self.env.active,qq[0]["image_id"]))
                if len(probes)==1 or again:
                    self.accepted.pop("D4")
                    self.asked.pop()
                    return {"records":[]}
            return result
    return Broken


class Compulsory(TestCase):
    def test_same_work_same_time_debit_except_overlap(self):
        log=[]
        a=scenario(enable=False)
        b=scenario(events=lambda e,c:log.extend(e))
        self.assertAlmostEqual(b["travel"],a["travel"])
        self.assertEqual((b["shots"],b["calls"],b["G"]),(7,7,1))
        self.assertAlmostEqual(a["elapsed"]-b["elapsed"],3.3)
        move,=[e for e in log if e.get("intermediate_for") and e["event"]=="advance"]
        self.assertEqual((move["origin"],move["site"],move["intermediate_for"]),("D4","S2","D1"))
        self.assertFalse(any(e["event"]=="advance-photo" for e in log))
        self.assertEqual(scenario(overlap="no-window")["G"],0)

    def test_no_waypoint_when_unsupported_or_resources_do_not_cover_a_stall(self):
        for s in (None,120.,999.):
            self.assertFalse(scenario(extra=dict(stall_reserve_s=s))["G"])
        self.assertFalse(scenario(rows=3)["G"])
        self.assertFalse(scenario(extra=dict(disable_forward=True))["G"])

    def test_reliability_requires_observed_well_formed_inputs(self):
        p=dict(x=0.,y=0.,z=1.,yaw=0.)
        for subject in (None,{},dict(p,yaw=2.),dict(p,z=float("nan")),dict(p,x=.3)):
            self.assertFalse(pose_ok(subject,p))
        def point(kind="complete",dt=6.):
            return NS(duration=dt,weight=1.,status=kind,block="a")
        def test(*rows):
            return stress(dict(empirical=[point()],change=list(rows)),3.,4.,1.,.04,1)
        self.assertAlmostEqual(test(point())["gain_s"],1.46)
        self.assertLess(test(point("unresolved"))["gain_s"],-7.)
        self.assertIsNone(test(point(dt=1.)))
        self.assertIsNone(test(point(dt=float("nan"))))
        self.assertLess(test(point("timeout"))["gain_s"],0.)

    def test_held_origin_charged_without_early_photo_or_second_question(self):
        log=[]
        r=scenario(hook=controlled_fault,events=lambda e,c:log.extend(e))
        baseline=scenario(enable=False)
        self.assertEqual((r["calls"],r["shots"]),(baseline["calls"],baseline["shots"]))
        self.assertAlmostEqual(r["travel"]-baseline["travel"],120.)
        self.assertAlmostEqual(r["elapsed"]-baseline["elapsed"],116.7)
        self.assertEqual(sum(e["event"]=="intermediate-held" for e in log),1)
        self.assertFalse(any(e["event"]=="intermediate-arrival" for e in log))
        for change in (dict(offset=.3),dict(expire=True),dict(stall=122.),dict(error="timed out")):
            with self.assertRaises(RuntimeError):
                scenario(hook=lambda env:controlled_fault(env,**change))

    def test_missing_data_is_rechecked_once_at_the_actual_position(self):
        for hook,site in ((None,"S2"),(controlled_fault,"D4")):
            seen=[]
            r=scenario(incomplete(seen),hook=hook)
            self.assertEqual(r["calls"],8)
            self.assertEqual(len(seen),2)
            self.assertEqual(seen[0],seen[1])
            self.assertEqual(seen[0][0],site)

    def test_failed_clarification_restores_before_handback(self):
        probes=[]
        stopped=[]
        def permit_restore(env):
            # Independent reverse clock, not a productive next leg.
            move=env.move
            def monitored(k,**kw):
                if env.active=="S2" and k=="D4" and probes:
                    self.assertEqual(len(probes),2)
                    self.assertFalse(kw.get("single"))
                    env.spans.append((env.now,env.now+6.,"move",k))
                    env.motion+=6.
                    env.now+=6.
                    env.active=k
                    stopped.append(k)
                    return
                move(k,**kw)
            env.move=monitored
        with self.assertRaisesRegex(ValueError,"Returned to normal control"):
            scenario(incomplete(probes,again=True),hook=permit_restore)
        self.assertEqual(probes[-1],("handback","D4"))
        self.assertEqual(stopped,["D4"])
