"""Verified third-party entry points. Never import networking or drone drivers for execution."""
import hashlib
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys

SOURCES={
    "SRDrone":("91b1126c90ae532bc98f08fad1987f2a8989622f",
               "51df63882e3bf2105b4089d5f10661effca1f9739dede034cadc80ef0c974148"),
    "minispec":("9e2ccd052e63bd80322d4b4090eb173b8ddaea0c",
                "c8de51b03a82d29114bba452a073c502cf68e2c21db51ef4ab1e6604a8d4798e")}
TYPE_FILES=("controller/__init__.py","controller/abs/robot_wrapper.py","controller/abs/skill_item.py",
            "controller/assets/minispec_syntax.txt","controller/assets/tello/guides.txt",
            "controller/assets/tello/plan_examples.txt","controller/assets/tello/plan_examples_back_up.txt",
            "controller/assets/tello/prompt_plan.txt","controller/assets/tello/prompt_probe.txt",
            "controller/llm_controller.py","controller/llm_planner.py","controller/minispec_interpreter.py",
            "controller/skillset.py","controller/utils.py")


def verified(name):
    root=(Path(os.environ.get("FLEXED_SOURCES","outputs/flexed-v8/references"))/name).resolve()
    if name=="minispec":
        files=[root/v for v in TYPE_FILES]
    else:
        files=sorted([f for d in ("evaluator","reflector","srdrone","workflow") for f in (root/d).rglob("*")
                      if f.is_file() and f.suffix in (".py",".txt")])
    data="".join(str(f.relative_to(root))+":"+hashlib.sha256(f.read_bytes()).hexdigest()+"\n"
                 for f in sorted(files))
    if hashlib.sha256(data.encode()).hexdigest()!=SOURCES[name][1]:
        raise ValueError("Missing or changed reference code "+name)
    return root


def programs(assembled,final=False):
    """Decode only *complete* statements in the first JSON program field.

    Supports escapes and nested control. A malformed final envelope is a
    failed plan even if a valid prefix has caused a measured camera turn.
    """
    match=re.match(r'\s*\{\s*"program"\s*:\s*"',assembled)
    if not match:
        return []
    body=assembled[match.end():]
    escaped=False
    last=0
    for i,c in enumerate(body):
        if not escaped and c=='"':
            break
        if not escaped and c=='\\':
            escaped=True
        else:
            escaped=False
        last=i+1
    while last:
        try:
            code=json.loads('"'+body[:last]+'"')
            break
        except json.JSONDecodeError:
            last-=1
            if len(body)-last>12 and '"' not in body:
                return []
    else:
        return []
    return statements(code,final)


def statements(code,final=False):
    if not isinstance(code,str) or len(code)>5000:
        raise ValueError("Malformed plan")
    quote=""
    braces=paren=0
    items=[]
    part=""
    for c in code:
        if c in ('"',"'") and (not quote or c==quote):
            quote="" if quote else c
        if not quote and c.isspace():
            continue
        if not quote:
            braces+=int(c=="{")-int(c=="}")
            paren+=int(c=="(")-int(c==")")
            if min(braces,paren)<0:
                raise ValueError("Invalid block")
        part+=c
        if not quote and not (braces or paren) and c in ";}":
            if part!=";":
                items.append(part)
            part=""
    if final:
        if quote or paren or braces:
            raise ValueError("Incomplete MiniSpec")
        if part:
            items.append(part+";")
    return items


class MiniSpec:
    def __init__(self,skill,python):
        root=verified("minispec")
        if not Path(python).exists():
            raise RuntimeError("Set FLEXED_PYTHON310 to a Python 3.10+ interpreter")
        self.callback=skill
        self.proc=subprocess.Popen([str(python),"-I",str(Path(__file__).with_name("minispec_worker.py")),str(root)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf8",bufsize=1,
            env={"PATH":os.environ["PATH"],"LANG":"C.UTF-8"})
        if not self.receive().get("ready"):
            raise RuntimeError("MiniSpec worker did not initialize")

    def receive(self):
        if not select.select([self.proc.stdout],[],[],4)[0]:
            raise RuntimeError("MiniSpec parser timeout")
        line=self.proc.stdout.readline()
        if not line:
            raise RuntimeError("MiniSpec parser terminated")
        return json.loads(line)

    def send(self,packet):
        self.proc.stdin.write(json.dumps(packet,ensure_ascii=False)+"\n")
        self.proc.stdin.flush()

    def execute(self,source):
        self.send({"code":source} if source else {"reset":True})
        while True:
            packet=self.receive()
            if packet.get("done"):
                return packet
            try:
                value,replan=self.callback(packet["op"],packet["args"])
            except Exception:
                self.send(dict(value=False,replan=True))
                self.receive()
                raise
            self.send(dict(value=value,replan=replan))

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()
        self.proc.stdout.close()


def bt_modules():
    root=verified("SRDrone")
    if str(root) not in sys.path:
        sys.path.insert(0,str(root))
    from srdrone import bt
    if Path(bt.__file__).resolve().parent!=root/"srdrone":
        raise ImportError("Unexpected BT runtime")
    # Use the upstream XML verifier, node-count, depth, typed ports,
    # decorator arity and expansion bounds. name is the upstream text port.
    bt.ACTIONS.clear()
    bt.ACTIONS.update({"TurnLeft":{"turn_attitude":("positive","in")},
                       "TurnRight":{"turn_attitude":("positive","in")},
                       "SetYawAngle":{"yaw":("number","in")},
                       **{k:{} for k in ("Visit","Goto","Capture","Probe","Inspect","Visible","Submit")}})
    return bt
