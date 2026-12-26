"""A deliberately rejected change tested on all public stop-search positions.

With one labelled target remaining, add an exchangeable finite-population
stress to the existing empirical return law. Never identify any object from
this prior. It can only veto a speculative movement.
"""
from scripts.flexed_v8_stage_control import StageCamera,cell,masks,PHASES,prior,BANK,read
from research.flexed_v8 import conditional_choice as policy
from dataclasses import replace
from unittest.mock import patch
from argparse import ArgumentParser
from pathlib import Path
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_joint_control import NAMES
from scripts.flexed_v8_joint_protocol import GROUPS
original=policy.support
def robust(plan,facts,group,field,history,age,opt):
 groups,diag=original(plan,facts,group,field,history,age,opt)
 if not plan.named or field!="identity_match" or not groups:return groups,diag
 n=len(plan.order)+1-diag['rank']
 if not 1<n<=len(plan.order):return groups,diag
 zero,_=original(plan,facts,group,field,history,0.,opt)
 if not zero:return groups,diag
 def prob(samples):
  w=[0.,0.]
  for r in samples:
   if r.status=='complete' and len(r.outcome)==1:w[int(r.outcome[0])]+=r.weight
  if min(w)<=0:return None
  return w[1]/sum(w)
 past=prob(zero['empirical'])
 if past is None:return groups,diag
 q=1/n
 def adj(r):
  if r.status!='complete' or len(r.outcome)!=1:return r
  return replace(r,weight=r.weight*(q/past if r.outcome[0] else (1-q)/(1.-past)))
 return dict(groups,**{f'roster-{k}':[adj(r) for r in v] for k,v in groups.items()}),diag

def cases():
    q=StageCamera.request
    for n in GROUPS:
        if NAMES[n]!="named":
            continue
        h=prior(n,read(BANK))
        for start in range(1,5):
            def reply(self,*args):
                result=q(self,*args)
                if self.calls==1:
                    result["action"]["goal"]="S%d"%start
                return result
            with patch.object(StageCamera,"request",reply):
                for bits in masks(n):
                    for profile in PHASES:
                        pair=[]
                        for fn in (original,robust):
                            with patch.object(policy,"support",fn):
                                pair.append(cell(n,bits,profile,"outcome",h))
                        base,alt=pair
                        yield dict(start=start,position=bits.index(True)+1,profile=profile,
                                   base=base["elapsed"],stress=alt["elapsed"],gain_s=round(base["elapsed"]-alt["elapsed"],6),
                                   with_checks_s=round(base["measured_total_s"]-alt["measured_total_s"],6),
                                   before=base["G"],after=alt["G"],limits=base["expired"]+alt["expired"])


if __name__=="__main__":
    from statistics import mean
    arg=ArgumentParser()
    arg.add_argument("--table",type=Path)
    opt=arg.parse_args()
    rows=list(cases())
    for s in [1,2,3,4,None]:
        group=[r for r in rows if not s or r["start"]==s]
        print(s,len(group),mean(r["gain_s"] for r in group),sum(r["gain_s"]>0 for r in group),
              sum(r["gain_s"]<0 for r in group),sum(r["limits"] for r in group))
    if opt.table:
        save_table(opt.table,rows)
