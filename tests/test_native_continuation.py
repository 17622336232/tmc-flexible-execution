import unittest

from research.flexible_scheduling.native_continuation import proposal_plan
from research.flexible_scheduling.natural_frontier import discover, released, source_map, viewpoint_goals


CLAUSES = [
    "正面是起始朝向",
    "原地向左转40度为侧面",
    "看看正面照片里有没有红色货箱",
    "也看看侧面照片里有没有蓝色货箱",
    "如果正面有红色货箱，再检查侧面照片里有没有白色货箱",
    "可以在等待时提前拍摄侧面照片",
    "最后停在侧面",
]


class NativeContinuationTest(unittest.TestCase):
    def test_unknown_result_does_not_open_the_confirmed_negative_branch(self):
        task = "。".join([*CLAUSES[:5], "如果正面没有红色货箱，再检查侧面照片里有没有绿色货箱", *CLAUSES[5:]])
        plan = discover(task)
        self.assertIsNotNone(plan)
        self.assertEqual(released(plan, {}), {0,1})
        self.assertEqual(released(plan, {0:False,1:True}), {3})
        self.assertEqual(released(plan, {0:True,1:True}), {2})
        ambiguous = task.replace("如果正面没有红色货箱", "如果正面有没有红色货箱")
        self.assertIsNone(discover(ambiguous))

    def test_selected_photo_is_a_leaf_with_explicit_alternatives(self):
        alternate = "如果侧面有蓝色货箱，再从正面或侧面任选一张照片，看看里面有没有白色货箱"
        parts = [*CLAUSES[:4], alternate, *CLAUSES[5:]]
        task = "。".join(parts)
        plan = discover(task)
        self.assertEqual(plan.fields[-1].views, ("front", "side"))
        self.assertEqual(released(plan, {}), {0, 1})
        self.assertEqual(released(plan, {0:True, 1:False}), set())
        self.assertEqual(released(plan, {0:True, 1:True}), {2})
        self.assertEqual(proposal_plan(task, {"continuation_work":{"clauses":parts}}), plan)
        self.assertIsNone(discover(task.replace("任选一张照片", "所有照片")))
        self.assertIsNone(discover(task.replace(alternate, alternate +
            "。如果正面有白色货箱，再看看侧面照片里有没有绿色货箱")))

    def test_model_can_decompose_continuous_prose_without_rewriting_gates(self):
        prose = "。".join([*CLAUSES[:2],"，".join(CLAUSES[2:4]),*CLAUSES[4:]]) + "。"
        self.assertIsNone(discover(prose))
        plan = proposal_plan(prose, {"continuation_work":{"clauses":CLAUSES}})
        self.assertIsNotNone(plan)
        self.assertEqual(released(plan, {}), {0, 1})
        self.assertEqual(released(plan, {0:False, 1:True}), set())
        self.assertEqual(released(plan, {0:True, 1:True}), {2})

    def test_omission_paraphrase_and_negation_fail_closed(self):
        normal = "，".join(CLAUSES)
        forbidden = normal.replace("可以在等待时", "不可以在等待时")
        rewritten = { "continuation_work":{"clauses":CLAUSES} }
        self.assertIsNone(proposal_plan(forbidden,rewritten))
        omitted = {"continuation_work":{"clauses":CLAUSES[:4]+CLAUSES[5:]}}
        self.assertIsNone(proposal_plan(normal,omitted))
        condition = {"continuation_work":{"clauses":[*CLAUSES[:4],
            "如果正面有红色货箱","再检查侧面照片里有没有白色货箱",*CLAUSES[5:]]}}
        self.assertIsNone(proposal_plan(normal,condition))

    def test_model_cannot_remove_conditional_scope_by_splitting_exact_quotes(self):
        original=[*CLAUSES[:3],
                  CLAUSES[4]+"，"+CLAUSES[3],*CLAUSES[5:]]
        text="。".join(original)+"。"
        quotes=[*CLAUSES[:3],CLAUSES[4],CLAUSES[3],*CLAUSES[5:]]
        annotation=dict(continuation_work=dict(clauses=quotes))
        self.assertIsNone(proposal_plan(text,annotation,{"front":"front"}))
        red=dict(object_id="红色货箱",facts=dict(visible=True),evidence_image_id="front")
        self.assertIsNone(proposal_plan(text,{**annotation,"records":[red]},{"wrong":"front"}))
        plan=proposal_plan(text,{**annotation,"records":[red]},{"front":"front"})
        self.assertIsNotNone(plan)
        self.assertEqual(released(plan,{}),{0})
        self.assertEqual(released(plan,{0:True}),{1,2})

    def test_three_named_views_have_separate_capture_and_reading_permissions(self):
        text=("正面是起始朝向。原地从起始朝向向左转90度为左侧。"
              "原地从起始朝向向右转90度为右侧。看看正面照片里有没有椅子。"
              "也看看左侧照片里有没有窗户。如果左侧有窗户，再检查右侧照片里有没有电视。"
              "可以在等待时提前拍摄右侧照片。最后停在右侧。")
        plan=discover(text)
        self.assertEqual(plan.views,("front","left","right"))
        self.assertFalse(plan.capture_granted("left"))
        self.assertTrue(plan.capture_granted("right"))
        self.assertEqual(released(plan,{}),{0,1})
        self.assertEqual(released(plan,{0:False,1:True}),{2})
        anchor=dict(position={"x":0,"y":0,"z":1},yaw=.7)
        goals=viewpoint_goals(plan,anchor)
        captures=[dict(image_id=name,position=anchor["position"],yaw=goal["yaw"]) for name,goal in goals.items()]
        self.assertEqual(source_map(plan,anchor,captures),{v:v for v in plan.views})
        self.assertIsNone(discover(text.replace("从起始朝向","",1)))


if __name__ == "__main__":
    unittest.main()
