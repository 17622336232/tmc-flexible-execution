from dataclasses import replace
from unittest import TestCase
from research.flexed_v8 import pending_survey as pending
from research.flexed_v8.mobile import State,Costs
from scripts.flexed_v8_sweep_lab import trial,Row,SITES
from test_flexed_v8_sweep import OPT,history
from test_flexed_v8_survey_loop import POSES


S=State(SITES,dict(S1=True,S2=False,S3=True,S4=False,S5=False),"S6",.002,640.,7,3,202.)


class MapRow(Row):
    """A directed map admits S4 then D3. Every transition must be real."""
    def __init__(self,root):
        super().__init__(root)
        self.platform.check_goal=self.check

    def check(self,goal):
        if self.active=="S6" and goal["x"]<=self.goals["S3"]["x"]:
            error=ValueError("Previously visited intermediate pose required")
            error.code="goal_unobserved"
            error.evidence={"map_query_reason":"not_known_free"}
            raise error

    def move(self,k,*,single=False,waypoint=None):
        if waypoint is not None:
            if not single or self.visited.get(k)!=waypoint:
                raise ValueError("Unknown intermediate pose")
            self.route.append("via-"+k)
            self.active=k
            return
        if not single and self.active=="S6" and k=="D3":
            self.move("S4",single=True,waypoint=self.visited["S4"])
        super().move(k,single=single)
        if k.startswith("S"):
            self.visited[k]=self.goals[k]


def prior(status="use",groups=7):
    h=history()
    h["final_survey_returns"]=[dict(group=str(i),count=6,known_positive=2,outstanding=2,
                        n=3,response=status,duration=6.) for i in range(groups)]
    return h


class LastFront(TestCase):
    def test_unknown_never_authorizes_own_detail(self):
        for target,leg in (("D6","S4"),("D1","S4"),("D3","S1"),("D3","S6")):
            self.assertFalse(pending.capacity(S,target,leg,OPT)["ok"])
        b=pending.capacity(S,"D3","S4",OPT)
        self.assertTrue(b["ok"])
        self.assertEqual(b["sends"],7)
        self.assertGreater(b["branches"]["return-positive"]["seconds"],b["branches"]["continue"]["seconds"])
        for q in (replace(S,remaining=b["seconds"]),replace(S,sends=6),
                replace(S,motion_left=b["motion"]),replace(S,age=48.),replace(S,shutter=False),
                replace(S,facts=dict(S.facts,D3="done")),replace(S,facts=dict(S.facts,D6="wrong"))):
            self.assertFalse(pending.capacity(q,"D3","S4",OPT)["ok"])

    def test_age_and_layout_support(self):
        for q,h,action in ((S,prior(),"move"),(S,prior("restore"),"wait"),
                (replace(S,age=5.8),prior(),"wait"),(replace(S,age=6.),prior(),"wait")):
            r=pending.select(q,"D3","S4",Costs(POSES,h),OPT,"flexed")
            self.assertEqual(r["selected"],action)
        h=prior(groups=1)
        h["final_survey_returns"]*=50
        self.assertEqual(pending.select(S,"D3","S4",Costs(POSES,h),OPT,"flexed")["selected"],"wait")
        self.assertEqual(pending.select(S,"D3","S4",Costs(POSES,h),OPT,"prefetch")["selected"],"move")

    def test_unchanged_inputs_opposite_results(self):
        for last in (False,True):
            bits=(True,False,True,False,False,last)
            r=trial(prior(),bits,method="flexed",delay=.066,enabled=False,
                survey_transit=True,pair_survey=False,pair_details=False,compute_ms=125,flight_type=MapRow)
            self.assertTrue(r["complete"],r)
            moves=[v["event"] for v in r["transfers"]]
            self.assertEqual(moves[:3],["survey-transfer-choice","survey-transfer-start","survey-transfer-end"])
            self.assertEqual(moves[-1],"survey-transfer-restore" if last else "survey-transfer-continued")
            i=r["order"].index("via-S4")
            self.assertEqual(r["order"][i+1],"S6" if last else "D3")
            self.assertEqual(r["dispatches"],11 if last else 10)


class Reversal(TestCase):
    def test_missing_move_keeps_fresh_repair_local(self):
        from scripts.flexed_v8_return_adversary import exercise
        for x in (exercise(True,1,"D3"),exercise(False,3,"D1"),
                  exercise(True,0,"other-on-loss",missing=("D3","D3","D1"))):
            self.assertTrue(x["active"] and x["completed"])
            self.assertIn("survey-transfer-hold",x["controls"])
            self.assertTrue(x["local_repair"])
            self.assertFalse(x["over_budget"])
            self.assertLessEqual(x["calls"],14)
        self.assertEqual(x["questions"],["S6","D6","D3","D3","D3","D1","D1"])
        x=exercise(True,0,"D1")
        self.assertEqual(x["questions"][1],"D1")
        self.assertFalse(x["over_budget"])

    def test_changed_goal_charges_reverse_positions(self):
        p=pending.capacity(S,"D3","S4",OPT)
        self.assertEqual(p["motion"],193.)
        self.assertEqual(p["sends"],7)
        for cap in (122.,166.,193.):
            self.assertFalse(pending.capacity(replace(S,motion_left=cap),"D3","S4",OPT)["ok"])
        self.assertTrue(pending.capacity(replace(S,motion_left=193.1),"D3","S4",OPT)["ok"])
        self.assertFalse(pending.capacity(replace(S,order=("S1","S2","S3","S4","S5","S06")),
                                        "D3","S4",OPT)["ok"])

    def test_all_unpaid_orders_in_both_directions(self):
        from itertools import product,permutations
        for direction in (SITES,SITES[::-1]):
            origin=direction[-1]
            for prior in product((False,True),repeat=5):
                if not any(prior):
                    continue
                x=replace(S,order=direction,at=origin,facts=dict(zip(direction,prior)))
                old=x.work()[1:]
                via="S"+old[0][1:]
                proof=pending.capacity(x,old[0],via,OPT)
                for positive in (False,True):
                    fields=old+(["D"+origin[1:]] if positive else [])
                    for order in permutations(fields):
                        # Reach the interim front, restore with adjacent
                        # hops and visit every chosen ID through its front.
                        count=1+abs(int(via[1])-int(origin[1]))
                        loc=origin
                        for goal in order:
                            count+=1+abs(int(loc[1])-int(goal[1]))
                            loc=goal
                        self.assertLessEqual(count*9+22,proof["motion"])
                        self.assertLessEqual(len(fields)+3+1,proof["sends"])
