"""An explicit choice in the existing first controller turn, never a new call.

The original controller still chooses the action and every station. No
station ID, task name, image content or route occurs in this convention.
A work offer is not interchangeable with memory, rationale or a report.
"""
from .intent import Intention


FIRST="""本次首答同时决定是否委托后续工作。顶层 JSON 在原有 action 等字段之外须明确给出 work，这个字段属于本次决定。不要只在 reason 或 memory 叙述。
若不授权、用户禁止提前作业或范围不明，写 "work":null，正常选择动作。
若愿授权在等待中先做你安排的独立工作，work 对象正好包含下列五项，不预设路线。
sweep 是由你排列的全部检查工位名数组，不含 H，第一处须与普通 move 目标一致。
detail_if 为字符串 "none"，finish 为 "H"。
on_survey 由你选择 "group"（允许先拍齐再合问）或 "cancel"。
on_finish 由你独立选择 "return_verified"（证据齐全且选择回程或仅记录时可到位提交）或 "cancel"。
没有默认授权，用户指定的行动、先后和限制始终优先。后续普通答复可省略 work 沿用，明确 null 为撤销。"""


def offer_prompt(prompt,schema,*,first):
    if not first or not getattr(schema,"survey_only",False):
        return prompt
    # Replace only the optional wording of the experimental extension.
    # Keep the baseline system message byte-for-byte and all camera rules.
    head,sep,extra=prompt.partition(schema.offer())
    if not sep or extra:
        raise ValueError("Expected a first ordinary survey turn")
    if getattr(schema,"single_target",False):
        return head+FIRST.replace("全部检查工位名数组","候选搜索工位名数组（包含全部 Sn，仅表示没找到时的备选顺序）").replace(
            "允许先拍齐再合问","允许在未找到时先取多张再合问").replace(
            "证据齐全且","仅目标证据已齐且")
    return head+FIRST


def permission(reply,sites,goal,previous,known,conflict,*,first):
    """Malformed work invalidates delegation, not the normal GPT action."""
    none=Intention()
    if conflict or not isinstance(reply,dict):
        return none
    if "work" not in reply:
        return none if first else previous
    w=reply["work"]
    if (not isinstance(w,dict) or set(w)!={"sweep","finish","detail_if","on_survey","on_finish"}
            or w["on_survey"] not in ("group","cancel")
            or w["on_finish"] not in ("return_verified","cancel")):
        return none
    ans=previous.update(sites,reply,known,conflict,rule="none")
    if not ans.order or set(ans.order)!=set(sites):
        return none
    if first:
        act=reply.get("action")
        if (not isinstance(act,dict) or act.get("type")!="move" or goal!=ans.order[0]
                or act.get("immediate",False) is not False or reply.get("report") is not None
                or reply.get("records")):
            return none
    return ans


def one_pass_repair(schema,recheck,prompt,data):
    """Restore a missing item using only the original, still attached exposure."""
    if not getattr(schema,"survey_only",False) or not recheck:
        return prompt,data
    site=recheck["station"]
    image=recheck["image_id"]
    cap=data["scene_conditions"]["service_poses"]
    if (not isinstance(site,str) or site not in cap or not site.startswith("S")
            or not image or image==data.get("current_image_id")
            or [r.get("image_id") for r in data.get("recent_images",[])].count(image)!=1):
        raise ValueError("Unbound retry")
    fixed=dict(data,pending_recheck=dict(station=site,object_id=site,field=schema.name(site),image_id=image))
    return prompt+"\n"+schema.query()+" 只按 pending_recheck 指定的历史照片补答该处。末张是当前位置，不能替代指定照片。",fixed
