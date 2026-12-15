"""Stage separation for a static, publicly registered two-view inspection.

The arrival of a measured primary image can release local photography.
Only an actual qualifying reading can release the secondary question.
The ledger is still the sole source of verified rows for the final report.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

from .attachments import shown_ids
from .inspection import Inspection
from .mobile import shell


@dataclass(frozen=True)
class LocalCamera(Inspection):
    """The ordinary typed instrument with a different physical permission."""
    precollect=True

    def card(self):
        if self.collective:
            raise ValueError("The released scope only covers per-location conditions")
        prior="仅当对应 Sn 有实拍依据的判断已返回且满足 "+self.rule+" 时才能前往 Dn、重新拍照、判读及报告复核项。"
        text=super().card()
        if text.count(prior)!=1:
            raise ValueError("Unknown stage description")
        return text.replace(prior,
            "每处 Sn 拍照完成后，允许前往对应的 Dn 提前拍摄，照片可保存备用。"
            "仅当该处 Sn 的实拍判读返回且满足 "+self.rule+"，才允许发送对应 Dn 的照片、判读和报告。"
            "未确认时只在本地保存，条件不满足的近照不得送读。已提前取得的合格照片可在确认后直接使用。")


def may_capture(robot,site):
    book=robot.ledger
    if book.permits(site):
        return True
    if (not getattr(book.schema,"precollect",False) or not robot.timing_scope
            or book.conflict or book.violations or not robot.fresh()
            or not isinstance(site,str) or not site.startswith("D") or shell(site) not in book.sites
            or book.facts.get(shell(site)) is False):
        return False
    return any(frame.get("key")==shell(site) and frame.get("epoch")==robot.epoch
               and frame.get("sha256") and frame.get("received") is not None
               for frame in robot.flight.frames.values())


def admissible_image(robot,meta):
    view=meta.get("key")
    return (meta.get("epoch")==robot.epoch and view in robot.flight.goals and
            (view=="H" or robot.ledger.permits(view)))


def limit_payload(robot,data,images,shown):
    """An ordinary controller may be at an unreleased camera. Never transmit
    its visual content, even as an incidental extra or in a replan. Keep
    the real current pose. Never relabel an old view as a current picture.
    """
    if not getattr(robot.inspection,"precollect",False):
        return data,images
    bound=data.get("authorized_task")
    # The upstream behavior-tree critic and the repair stage use 'task'
    # for the same user instruction. Neither is an observation request.
    # Bind the existing field ONLY for these exact text-only shapes. Never
    # substitute a missing task or confer an attachment or read permission.
    if "authorized_task" not in data and not images and not shown:
        core={"task","scene","plan_xml","evaluation"}
        if set(data) in (core,core|{"analysis","constraints"}):
            bound=data.get("task")
    if (not robot.timing_scope or not robot.timing_scope.applies(bound,robot)
            or data.get("task",bound)!=bound):
        raise ValueError("Changed user or camera authority")
    ids=shown_ids(data)
    if (len(images)!=len(ids) or len(set(ids))!=len(ids) or set(ids)!=set(shown)):
        raise ValueError("Unbound attachment in controlled camera")
    allowed={k for k,meta in shown.items() if admissible_image(robot,meta)}
    asked=data.get("question_photos",[])
    if any(not isinstance(q,dict) or q.get("image_id") not in allowed
           or q.get("view")!=shown[q["image_id"]].get("key") for q in asked):
        raise ValueError("Attempted question without a released source")
    if allowed==set(ids):
        return data,images
    original=data.get("current_image_id")
    filtered=dict(data,recent_images=[v for v in data.get("recent_images",[]) if v["image_id"] in allowed])
    if original not in allowed:
        filtered.pop("current_image_id",None)
        filtered["current_view_withheld"]=True
    for k in set(ids)-allowed:
        shown.pop(k)
    keep=[image for k,image in zip(ids,images) if k in allowed]
    if shown_ids(filtered)!=[k for k in ids if k in allowed]:
        raise ValueError("Attachment order changed")
    robot.log("withheld-material",count=len(images)-len(keep),current=original not in allowed)
    return filtered,keep


@dataclass(frozen=True)
class Source:
    site: str
    epoch: str
    token: str
    digest: str
    started: float
    available: float

    @classmethod
    def capture(cls,robot,item):
        obs,_=item
        token=obs["exposure"]
        raw=robot.flight.frames.get(token)
        if not raw or not robot.fresh() or not may_capture(robot,robot.active()):
            raise ValueError("No current approved exposure")
        source=cls(obs["key"],obs["epoch"],token,sha256(obs["data"]).hexdigest(),
                   obs["camera_begin"],obs["received"])
        if source.site!=robot.active() or not source.check(robot,item,for_read=False):
            raise ValueError("Source does not match current observation")
        return source

    def check(self,robot,item,*,for_read):
        obs,geometry=item
        raw=robot.flight.frames.get(self.token)
        return bool(raw and robot.fresh() and self.epoch==robot.epoch==robot.ledger.epoch
               and not robot.ledger.violations and not robot.ledger.conflict
               and robot.scene["catalog"]["scene_conditions"].get("dynamic") is False
               and obs.get("exposure")==self.token and obs.get("key")==self.site
               and geometry.get("station")==self.site
               and all(raw.get(k)==obs.get(k) for k in ("key","epoch","position","yaw","ros_stamp",
                                                          "received","camera_begin","after"))
               and self.digest==raw.get("sha256")==sha256(obs["data"]).hexdigest()
               and raw.get("epoch")==self.epoch and raw.get("received")==self.available
               and raw.get("camera_begin")==self.started and raw.get("ros_stamp")>raw.get("after")
               and isfinite(self.available) and 0<=self.started<=self.available
               and (not for_read or admissible_image(robot,raw)))
