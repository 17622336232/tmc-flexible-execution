"""Two separately authorized close-up fields, each bound to its own exposure."""
from math import isfinite

from .arrival import matches
from .mobile import shell


NOTICE="""
pending_details 里有两个仍欠的设备编号，两台的正面均已返回裂纹肯定判断。两张近拍都在各自获准后取得。
请只读取这两个 ASSET ID。每项各写一条 records，object_id 是对应的 S 工位，facts 只含 asset_id，
evidence_image_id 必须分别对应自己的 D 近拍。读不清就保留未决，不猜编号。末张照片是当前位置。
按剩余任务给出正常 action，保留所有此前记录。若两项均完成且没有其他欠项，可直接决定返回 H。
"""


def bundle(data,first,second,geometry,order,remaining,released,elapsed,anchor):
    """Called before asking. No object labels, answer times or later history."""
    scene=data["scene_conditions"]
    goals=scene["service_poses"]
    scope={k for k in goals if k.startswith("S")}
    one,two=first["key"],second["key"]
    if (scene.get("dynamic") is not False or not scene.get("state_version")
            or not isfinite(elapsed) or elapsed<0 or set(order)!=scope or len(order)!=len(scope)
            or one==two or not all(k.startswith("D") and k in remaining for k in (one,two))
            or any(not k.startswith("D") for k in remaining)
            or first["received"]>=second["camera_begin"] or first["ros_stamp"]>=second["ros_stamp"]
            or len({anchor["image_id"],first["image_id"],second["image_id"]})!=3
            or data.get("pending_surveys") or data.get("pending_recheck")
            or data["current_image_id"]!=first["image_id"]
            or data["geometry"]["station"]!=one or geometry["station"]!=two
            or not matches(geometry,goals[two]) or not matches(data["geometry"],goals[one])
            or not matches(anchor,goals["H"])):
        raise ValueError("No released pair at the observed poses")
    entries=data["records"]
    for photo in (first,second):
        k=photo["key"]
        source=shell(k)
        rows=[r.get("facts",{}) for r in entries if r.get("object_id")==source]
        if (source not in scope or source not in released or not isfinite(released[source])
                or released[source]>photo["camera_begin"] or photo["received"]<photo["camera_begin"]
                or photo["epoch"]!=scene["state_version"] or not photo["sha256"]
                or photo["ros_stamp"]<=photo["after"] or not matches(photo,goals[k])
                or not any(row.get("cracked") is True for row in rows)
                or any("asset_id" in row or ("cracked" in row and row["cracked"] is not True) for row in rows)):
            raise ValueError("Unreleased, stale, conflicting or already judged detail")
    def view(p):
        return dict(image_id=p["image_id"],position=p["position"],yaw=p["yaw"],capture_ros=p["ros_stamp"])
    clock=data["execution_clock"]
    if clock["remaining_seconds"]<=elapsed:
        raise ValueError("Mission clock expired")
    update=dict(elapsed_seconds=clock["elapsed_seconds"]+elapsed,remaining_seconds=clock["remaining_seconds"]-elapsed)
    ask=[dict(station=p["key"],object_id=shell(p["key"]),field="asset_id",image_id=p["image_id"])
         for p in (first,second)]
    status=dict(ok=True,note="已获准的两台近拍均已完成，编号尚未判读。",
                station=two,position=second["position"],yaw=second["yaw"])
    return dict(data,geometry=geometry,execution_clock=update,last_tool_feedback=status,
                current_image_id=second["image_id"],view_history=(data["view_history"]+[view(second)])[-80:],
                recent_images=[anchor,view(first)],pending_details=ask)
