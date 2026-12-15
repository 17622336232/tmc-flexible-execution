"""An identity-keyed table from the public instruction, never the scene.

This is evidence validation only. Determining which objects should be
reported is left to GPT. Copy the same prompt and binding to all arms.
"""
from dataclasses import dataclass
from .requirements import Goal
from .survey import Survey


@dataclass(frozen=True)
class SuppliedSurvey(Survey):
    orders: tuple

    @classmethod
    def from_instruction(cls,base,rows,instruction):
        # Only validate the public source of the supplied value. Do not
        # encode an equality, inequality, target, order of work or a route.
        declaration=dict(target=None,fields=["box_count","order_count"],
                         tests=[],rank=None,orders=rows)
        terms=Goal.parse(declaration,instruction)
        if base.properties!=("box_count",) or not terms.orders:
            raise ValueError("Incompatible reference table")
        return cls(base.properties,base.color_when,base.subject,terms.orders)

    def query(self):
        return super().query()+"""
reading 内还要写 order_count（用户给该实际编号的订单箱数）。同一张照片必须读到实物编号和实物箱数。
按编号在用户指令里核对订单，不要把相机工位序号当作货位编号。是否入选依任务原话自行判断。"""

    def fields(self,row,sites):
        facts=row.get("facts") if isinstance(row,dict) else None
        if not isinstance(facts,dict) or set(facts)!={"reading"} or not isinstance(facts["reading"],dict):
            return []
        r=dict(facts["reading"])
        qty=r.pop("order_count",None)
        if (type(qty) is not int or qty<0 or not isinstance(r.get("asset_id"),str)
                or dict(self.orders).get(r["asset_id"])!=qty):
            return []
        checked=super().fields(dict(row,facts={"reading":r}),sites)
        return [(k,dict(v,order_count=qty)) for k,v in checked]
