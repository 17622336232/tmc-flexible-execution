"""Real, still unjudged frontal images may share a normal controller turn."""
from math import isfinite
from .arrival import matches


NOTICE="""
若本次输入含 pending_surveys，那里列出了同一轮实际拍好的两个必查正面。按各自 image_id 分别判裂纹，
清楚的各写一条 records，缺少依据的保留未决。最末一幅是目前所在的位置。不要读取编号。
现在只提交这两张图的新判断及正常的下一步 action。其它未完成的工作仍然需要执行。
"""


def bundle(data,first,second,geometry,order,remaining,elapsed,anchor):
    """No earlier judgment of either field can enter the pair's request."""
    scene=data["scene_conditions"]
    goals=scene["service_poses"]
    a,b=(r["key"] for r in (first,second))
    scope={k for k in goals if k.startswith("S")}
    if (scene.get("dynamic") is not False or not scene.get("state_version")
            or not isfinite(elapsed) or elapsed<0 or set(order)!=scope or len(order)!=len(scope)
            or a not in scope or b not in scope or a==b or a not in remaining or b not in remaining
            or order.index(b)<=order.index(a)
            or any(v.get("object_id") in (a,b) for v in data["records"])
            or first["received"]>=second["camera_begin"] or second["camera_begin"]>second["received"]
            or first["ros_stamp"]>=second["ros_stamp"]
            or len({anchor["image_id"],first["image_id"],second["image_id"]})!=3
            or data["current_image_id"]!=first["image_id"]
            or data["geometry"]["station"]!=a or geometry["station"]!=b):
        raise ValueError("No simultaneous two-survey reading")
    if (not matches(geometry,goals[b]) or not matches(data["geometry"],goals[a])
            or not matches(anchor,goals["H"])):
        raise ValueError("Pose mismatch")
    for photo in (first,second):
        if (photo["epoch"]!=scene["state_version"] or not photo["sha256"]
                or photo["ros_stamp"]<=photo["after"] or not matches(photo,goals[photo["key"]])):
            raise ValueError("Stale or unbound exposure")
    def view(p):
        return dict(image_id=p["image_id"],position=p["position"],yaw=p["yaw"],capture_ros=p["ros_stamp"])
    clock=data["execution_clock"]
    if clock["remaining_seconds"]<=elapsed:
        raise ValueError("Overdue")
    checkpoint=dict(elapsed_seconds=clock["elapsed_seconds"]+elapsed,
                    remaining_seconds=clock["remaining_seconds"]-elapsed)
    ask=[dict(station=obj["key"],field="cracked",image_id=obj["image_id"]) for obj in (first,second)]
    status=dict(ok=True,note="两处必查正面均已取得实拍，尚未判读。",station=b,
                position=second["position"],yaw=second["yaw"])
    return dict(data,geometry=geometry,execution_clock=checkpoint,
                last_tool_feedback=status,current_image_id=second["image_id"],
                view_history=(data["view_history"]+[view(second)])[-80:],
                recent_images=[anchor,view(first)],pending_surveys=ask)
MANY_NOTICE="""
pending_surveys 中每个工位都有各自单独拍摄的必查正面。请对列出的每项只判断裂纹，按对应工位名和它自己的
image_id 各写一条 records，读不清的保留未决。不要读或写任何编号。末图是当前停留的位置。
请给出正常的下一步 action，不要省去此前已确认裂纹而仍欠的编号复查。
"""


def bundle_block(data,photos,geometry,order,remaining,elapsed,anchor,*,full_width=False):
    """Construct the newly authorized group without mixing another active turn.

    Input represents the first picture. Carry only the original departure,
    the unasked intermediate material and the new current picture. Every
    sensor read must be an independently acquired, correctly aligned front.
    """
    scene=data["scene_conditions"]
    goals=scene["service_poses"]
    scope={k for k in goals if k.startswith("S")}
    # An entire four-photo slot may replace the departure JPEG only
    # when every attachment is an unresolved survey. Keep the origin's
    # measured pose and its history entry for the return in either case.
    if (not 2<=len(photos)<=(4 if full_width else 3) or set(order)!=scope or len(order)!=len(scope)
        or scene.get("dynamic") is not False or not scene.get("state_version")
        or not isfinite(elapsed) or elapsed<0 or data.get("pending_surveys")
        or data.get("pending_details") or data.get("pending_recheck")
        or not matches(anchor,goals["H"]) or not data["view_history"]
        or data["view_history"][0]!=anchor):
        raise ValueError("Unsupported collection or scene")
    sites=[item["key"] for item in photos]
    ids=[p["image_id"] for p in photos]
    if (not set(sites)<=scope or not set(sites)<=set(remaining)
        or len(photos)==4 and (len(set(sites))!=4 or set(sites)!=set(remaining))
        or len({anchor["image_id"],*ids})!=len(photos)+1
        or list(order[order.index(sites[0]):order.index(sites[0])+len(sites)])!=sites
        or any(row.get("object_id") in sites for row in data["records"])
        or data["current_image_id"]!=ids[0] or data["geometry"]["station"]!=sites[0]
        or geometry["station"]!=sites[-1] or not matches(geometry,goals[sites[-1]])
        or not matches(data["geometry"],goals[sites[0]])):
        raise ValueError("Unknown, settled or misordered front")
    previous=None
    for shot in photos:
        if (not shot["sha256"] or shot["epoch"]!=scene["state_version"]
                or not matches(shot,goals[shot["key"]])
                or not all(isfinite(shot[k]) for k in ("camera_begin","received","ros_stamp","after"))
                or shot["ros_stamp"]<=shot["after"] or shot["camera_begin"]>shot["received"]
                or previous and (previous["received"]>=shot["camera_begin"] or
                                 previous["ros_stamp"]>=shot["ros_stamp"])):
            raise ValueError("Unusable survey evidence")
        previous=shot
    clock=data["execution_clock"]
    if not clock["remaining_seconds"]>elapsed:
        raise ValueError("No remaining service budget")
    views=[dict(image_id=v["image_id"],position=v["position"],yaw=v["yaw"],capture_ros=v["ros_stamp"])
           for v in photos]
    if not data["view_history"] or data["view_history"][-1]!=views[0]:
        raise ValueError("First image does not match the history boundary")
    fields=[dict(station=p["key"],field="cracked",image_id=p["image_id"]) for p in photos]
    return dict(data,current_image_id=ids[-1],geometry=geometry,pending_surveys=fields,
                execution_clock=dict(elapsed_seconds=clock["elapsed_seconds"]+elapsed,
                                     remaining_seconds=clock["remaining_seconds"]-elapsed),
                view_history=(data["view_history"]+views[1:])[-80:],
                recent_images=([] if len(photos)==4 else [anchor])+views[:-1],
                last_tool_feedback=dict(ok=True,station=sites[-1],position=photos[-1]["position"],
                        yaw=photos[-1]["yaw"],note="已按原计划取得所列正面，尚未判读。"))
