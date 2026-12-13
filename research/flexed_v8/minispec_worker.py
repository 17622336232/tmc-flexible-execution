"""Python 3.10+ host of the pinned TypeFly MiniSpec interpreter for Python 3.8 Unity.

Communicates only through a typed skill pipe. No OpenAI SDK or hardware imports,
and no generated Python. MiniSpec is processed by the archived author's runtime.
"""
import json
from pathlib import Path
import sys
import types
from typing import List


def emit(**obj):
    print(json.dumps(obj,ensure_ascii=False),flush=True)


class RemoteSkill:
    def __init__(self,name):
        self.name=name

    def get_name(self):
        return self.name

    def execute(self,args):
        emit(op=self.name,args=args)
        response=json.loads(sys.stdin.readline())
        return response["value"],response["replan"]


class Registry:
    def get_skill(self,name):
        if name in ("g","v","c","p","i","iv","s","rp","replan","tl","tr","tc","tu"):
            return RemoteSkill(name)
        return None


def main():
    # Prevent the upstream package __init__ from loading device clients.
    package=types.ModuleType("controller")
    package.__path__=[str(Path(sys.argv[1]).resolve()/"controller")]
    sys.modules["controller"]=package
    # Type-only annotation dependencies. Chunks are strings from our plan transport.
    sdk=types.ModuleType("openai")
    sdk.ChatCompletion=types.SimpleNamespace(ChatCompletionChunk=str)
    sdk.Stream=List
    sys.modules["openai"]=sdk
    from controller import minispec_interpreter as ms
    ms.print_debug=ms.print_t=lambda *a,**kw:None
    ms.Statement.low_level_skillset=Registry()
    ms.Statement.high_level_skillset=ms.SkillSet("high")
    env={}
    emit(ready=True)
    for line in sys.stdin:
        try:
            packet=json.loads(line)
            if packet.get("reset"):
                env.clear()
                emit(done=True,reset=True)
                continue
            program=ms.MiniSpecProgram(env)
            program.parse([packet["code"]])
            program.finished=True
            def check(part,depth=0):
                if depth>8:
                    raise ValueError("Nesting limit")
                count=0
                for s in part.statements:
                    if s.action=="loop" and not 1<=s.loop_count<=8:
                        raise ValueError("Loop limit")
                    count+=1
                    if s.sub_statements is not None:
                        if not s.sub_statements.finished:
                            raise ValueError("Unclosed control block")
                        count+=max(1,s.loop_count or 1)*check(s.sub_statements,depth+1)
                if not 1<=count<=128:
                    raise ValueError("Statement count")
                return count
            check(program)
            result=program.eval()
            emit(done=True,replan=result.replan,value=result.value)
        except Exception as e:
            emit(done=True,error=type(e).__name__,replan=True)


if __name__=="__main__":
    main()
