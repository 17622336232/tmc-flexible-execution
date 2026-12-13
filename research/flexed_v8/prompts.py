"""No extra planner round. Add optional, grounded work to an ordinary GPT reply."""
ADDENDUM = """
保留你的常规任务理解和动作。对明确列出的视角检查，记录用用户原物品名、facts.visible 布尔值和实拍 evidence_image_id。每一项按用户指定视角判断。条件判断必须依据先前一轮已返回的记录，未放行的后件不能提前判读，也不能报告。先检查所附历史图是否已够用。
当你要移动时，可在同一 JSON 的 work 中简记所有仍要检查的工作，每个无条件项为 ["物品原名","左侧"]，条件项为 ["物品原名","右侧","前件物品名",true]。视角仅用正面、左侧、右侧。不要用它代替本轮 action 或 records。若已拍齐、已判明且只差最后到位，可在 move 的同一回复给出到位才生效的 report，留待实测确认。已经完成时直接 submit。尽量简短。
"""
