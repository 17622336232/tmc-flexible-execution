"""No ROS commands, hardware, model calls or real-time sleeping."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import threading

from experiments.task_attack import runtime
from research.flexed_v8.motion_feedback import HoldReceiver,CLOSED

CONFIG=dict(arrival_tolerance_m=.25,arrival_speed_mps=.2,arrival_dwell_seconds=.5)
GOAL=dict(x=4.,y=0.,z=1.,yaw=0.)


def status(x=0.,**kwargs):
    result=dict(mode="gazebo",connected=True,planning_ready=True,flight_mode="HOVERING",yaw=0.,
                planning_request_pending=False,position=dict(x=x,y=0.,z=1.),velocity=dict(x=0.,y=0.,z=0.))
    result.update(kwargs)
    return result


def message(t,*,node="/vla_flight_controller",level=4,text=CLOSED):
    return NS(name=node,level=level,WARN=4,msg=text,header=NS(stamp=NS(to_sec=lambda:t)))


class Feedback(TestCase):
    def setUp(self):
        self.r=HoldReceiver()
        self.move=self.r.bind((0.,10.),status(),GOAL)

    def stopped(self,at,**kw):
        return self.move.stopped((at,10+at),GOAL,status(**kw),CONFIG)

    def test_specific_warning_and_dwell_required(self):
        self.r.receive(message(10.75),.8)
        self.assertFalse(self.stopped(.9,x=.0478))
        self.assertFalse(self.stopped(1.2,x=.0478))
        self.assertTrue(self.stopped(1.45,x=.0478))
        self.assertFalse(self.stopped(1.46,x=.0478,planning_request_pending=True))
        self.assertFalse(self.stopped(2,x=.0478))

    def test_unrelated_status_ignored(self):
        for options in (dict(node="/vla_planner"),dict(level=2),dict(text="LiDAR scan stale: planning disabled"),
                        dict(text="gap_too_wide"),dict(text="Flight: FLYING -> HOVERING")):
            self.r.receive(message(10.8,**options),.8)
        for stamp,clock in ((9.9,.9),(10.,.9),(10.8,-.1),(10.8,0.)):
            self.r.receive(message(stamp),clock)
        self.assertFalse(self.stopped(1))
        self.assertFalse(self.stopped(2))

    def test_arrival_pending_stale_and_displacement_do_not_claim_recovery(self):
        self.r.receive(message(10.75),.8)
        for options in (dict(x=3.996),dict(x=2.),dict(x=.3),dict(connected=False),dict(planning_ready=False),
                       dict(flight_mode="FLYING"),dict(command_error="error"),dict(mode="real"),
                       dict(planning_request_pending=True),dict(velocity=dict(x=.31,y=0.,z=0.))):
            self.assertFalse(self.stopped(1,**options))
            self.assertFalse(self.stopped(2,**options))
        next_move=self.r.bind((2.,12.),status(4),dict(GOAL,x=0.))
        self.assertFalse(next_move.stopped((3.,13.),dict(GOAL,x=0.),status(4),CONFIG))
        self.assertFalse(next_move.stopped((4.,14.),dict(GOAL,x=0.),status(4),CONFIG))

    def backend(self,arrive=False):
        b=object.__new__(runtime.GazeboBackend)
        clock=NS(t=0.)
        b.ros=NS(is_shutdown=lambda:False,Time=NS(now=lambda:NS(to_sec=lambda:clock.t+10)))
        b.execution_deadline_monotonic=500.
        b.motion_feedback=self.r
        b.config=dict(CONFIG)
        b.lock=threading.RLock()
        b.planner_failures=[]
        b.events=[]
        b.event=lambda name,**kw:b.events.append(name)
        b.adapter=NS(snapshot=lambda:status(x=4 if arrive and clock.t>.6 else .04),
                     goto=lambda **kw:None,hold=lambda:b.events.append("held"))
        b.check_goal=lambda *a:None
        def sleep(s):
            clock.t+=s
            if .75<clock.t<.85:
                b._planner_log(message(clock.t+10))
        fake=NS(monotonic=lambda:clock.t,sleep=sleep)
        return b,clock,patch.object(runtime,"time",fake)

    def test_controlled_stop_on_common_native_path(self):
        b,clock,timer=self.backend()
        with timer,self.assertRaisesRegex(RuntimeError,"closed the motion gate"):
            b.move(GOAL)
        self.assertTrue(1.29<=clock.t<=1.5)
        self.assertEqual(b.events,["native_motion_held_at_origin","held"])

    def test_normal_arrival_with_warning_remains_a_success(self):
        b,clock,timer=self.backend(arrive=True)
        with timer:
            self.assertEqual(b.move(GOAL)["position"]["x"],4)
        self.assertFalse(b.events)

    def test_normal_timeout_remains_available(self):
        b,clock,timer=self.backend()
        b.motion_feedback=None
        with timer,self.assertRaisesRegex(RuntimeError,"Original navigation timeout"):
            b.move(GOAL)
        self.assertGreaterEqual(clock.t,120.)
        self.assertEqual(b.events,["held"])
