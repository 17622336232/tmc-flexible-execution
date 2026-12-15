"""Controlled one-target event costs, separate from measured robot scores.

One high-level controller has already authorized a real ordering of otherwise
legal candidate sites. Only a synthetic, explicit delegation permits an
ID-only question to release the next site on a verified miss. Never grant
it to archived replies. A separate approval can omit the terminal request.
"""
from dataclasses import dataclass
from math import isfinite
from statistics import median

from .mobile import State,Costs,select


@dataclass(frozen=True)
class Permissions:
    move_while_pending: bool
    read_and_continue: bool
    finish_at_home: bool


@dataclass(frozen=True)
class EventClock:
    planning: float
    ordinary: tuple
    reading: tuple
    terminal: float
    per_request: float=45.

    def check(self,count):
        if (len(self.ordinary)!=count or len(self.reading)!=count or
            any(type(t) not in (int,float) or not isfinite(t) or t<=0
                for t in (self.planning,self.terminal,self.per_request,*self.ordinary,*self.reading))):
            raise ValueError("Incomplete or invalid event clocks")


def paths(order,goals,history,policy,clock,grant,*,mode,service,deadline=720.,limit=14,budget=240.):
    """Run a common prefix once, branching only at a delivered judgment.

    Each emitted row is one possible position of the target. Decide before
    revealing service, any stopping bit, or remaining labels. A single
    optional hop is protected with the full live resource check. Further
    travel is assessed as a synthetic event, not as route feasibility in ROS.
    """
    n=len(order)
    if (n!=4 or set(order)!={k for k in goals if k.startswith("S")}
            or mode not in ("off","registered","uncertain") or service not in ("control","read")
            or "H" not in goals or not isinstance(grant,Permissions)
            or any(type(v) is not bool for v in vars(grant).values())
            or not 0<deadline<=720 or not 0<budget<=240 or not 0<limit<=14):
        raise ValueError("Invalid controlled case")
    clock.check(n)
    pool=Costs(goals,dict(history,leg_span=policy["leg_span"]))
    photo=median(pool.shots)
    opt=dict(policy,single_pass_camera=True,single_target=True,unknown_position=mode=="uncertain")
    fee=policy["compute_ms"]/1000.
    # The same initial plan, image, approach and potential final call for
    # every mode. Explicit read permission never implies finish authority.
    delegated=service=="read" and grant.read_and_continue
    moving=mode!="off" and grant.move_while_pending
    motion=pool.travel("H",order[0])
    now=2*photo+clock.planning+motion
    chosen=[]
    results=[]
    overlap=0.
    def close(t,hops,ack,calls,*,lost=False,waste=0.):
        success=not lost and hops<=budget and t<=deadline and calls<=limit
        return dict(completed=success,restricted_s=t if success else deadline,calls=calls,
                    terminal=ack,committed=tuple(chosen),overlap_s=overlap,
                    unused_hop_s=waste,motion_s=hops,read_only=delegated)
    if clock.planning>=clock.per_request:
        return [close(clock.per_request,0.,False,1,lost=True) for _ in order]
    for i,k in enumerate(order):
        if now>=deadline or motion>=budget or i+2>limit:
            results.extend(close(deadline,motion,False,min(i+1,limit),lost=True) for _ in range(i,n))
            break
        advance=False
        target=order[i+1] if i+1<n else None
        check=fee if moving and target else 0.
        if moving and target:
            s=State(order,dict.fromkeys(order[:i],False),k,0.,deadline-now,limit-i-2,
                    2 if not i else 3,budget-motion,
                    verified_finish=grant.finish_at_home,collective_tails=((),))
            decision=select(s,pool,opt,can_defer=False)
            if decision["why"]=="calculation-limit":
                raise RuntimeError("Timing study cannot silently change an action on local CPU contention")
            advance=decision["selected"]=="advance-survey"
            if advance and (not decision["proof"]["ok"] or decision["target"]!=target):
                raise ValueError("Unexpected or unsupported motion")
        # Reveal the next service time only *after* selecting the command.
        t=(clock.reading if delegated else clock.ordinary)[i]
        hop=pool.front_duration(k,target,policy["min_rows"]) if target else 0.
        leg=hop+photo if target else 0.
        advance=bool(advance and check<t)
        if advance:
            chosen.append(i)
            overlap+=min(max(0.,min(t,clock.per_request)-check),leg)
        if t>=clock.per_request or now+t>=deadline:
            results.extend(close(deadline,motion+(hop if advance else 0.),False,i+2,lost=True)
                           for _ in range(i,n))
            break
        # If the target was here, pay for completing the movement already
        # started, including the extra photo. Return only after confirmation.
        h=pool.travel(target if advance else k,"H")
        completed=now+max(t,check+(leg if advance else 0.))+h
        ack=not grant.finish_at_home
        if ack:
            completed+=photo+clock.terminal
        results.append(close(completed,motion+h+(hop if advance else 0.),ack,i+2+int(ack),
                             lost=ack and clock.terminal>=clock.per_request,waste=leg if advance else 0.))
        # Only a real miss can activate this continuation, even if an
        # earlier movement reached the next site during the question.
        if target:
            now+=max(t,check+leg) if advance else max(t,check)+leg
            motion+=hop
            pool.feedback.append((k,t))
            pool.update(k,target,hop,photo)
    if len(results)!=n:
        raise AssertionError("A target placement was omitted")
    return results
