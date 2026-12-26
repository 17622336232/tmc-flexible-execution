"""Recognise a *terminal* hold independently of the planner, simulation only.

A planning warning, a temporary hover and a late warning after arrival do
not end a move. Only correlate actual flight-controller feedback to the
currently issued request. No route, perception, evidence or timer changes.
"""
from collections import deque
from math import dist,isfinite
from threading import Lock
from .arrival import matches

CLOSED="LiDAR is stale; gate closed and holding"


class HoldReceiver:
    def __init__(self):
        self._events=deque(maxlen=32)
        self._lock=Lock()

    def receive(self,msg,clock):
        if (msg.name!="/vla_flight_controller" or msg.level<msg.WARN or msg.msg!=CLOSED):
            return
        stamp=msg.header.stamp.to_sec()
        if not (isfinite(stamp) and stamp>0 and isfinite(clock)):
            return
        with self._lock:
            self._events.append((clock,stamp))

    def since(self,sent,now):
        with self._lock:
            return next((pair for pair in reversed(self._events)
                         if all(a<b<=c for a,b,c in zip(sent,pair,now))),None)

    def bind(self,issued,origin,target):
        return HeldMove(self,issued,dict(origin["position"],yaw=origin["yaw"]),target)


class HeldMove:
    """A single service bound to clocks taken *after* successful publication."""
    def __init__(self,receiver,issued,origin,target):
        self.source=receiver
        self.issued=issued
        self.origin=dict(origin)
        self.target=dict(target)
        self.still=None

    def stopped(self,now,goal,state,config):
        # Only return to normal control at the *previously verified* pose.
        # Off-origin stops require the unmodified platform recovery path.
        receipt=self.source.since(self.issued,now)
        if (not receipt or goal!=self.target or state.get("mode")!="gazebo"
                or state.get("flight_mode")!="HOVERING" or not state.get("connected")
                or not state.get("planning_ready") or state.get("planning_request_pending") is not False
                or state.get("command_error") or not matches(state,self.origin)
                or not dist([goal[k] for k in "xyz"],[state["position"][k] for k in "xyz"])
                       >max(config["arrival_tolerance_m"],.10)
                or not sum(v*v for v in state["velocity"].values())<=config["arrival_speed_mps"]**2):
            self.still=None
            return False
        if self.still is None or self.still[1]!=receipt:
            self.still=(now[0],receipt)
        return now[0]-self.still[0]>=config["arrival_dwell_seconds"]
