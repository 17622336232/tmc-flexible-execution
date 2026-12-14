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
