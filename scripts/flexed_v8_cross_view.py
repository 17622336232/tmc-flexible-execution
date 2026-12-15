"""Offline comparison from signed cross-task trials. Keep generated HTML private."""
from argparse import ArgumentParser
from base64 import b64encode
from html import escape
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data

NAMES={"srdrone":"SRDrone","typefly":"TypeFly","original":"原版 GPT","flexed":"FlexED"}
TITLES={"row-cross01":"仓库盘点","row-cross02":"校园通道","row-cross03":"并列最少","row-cross04":"并列最多",
        "row-cross05":"校园禁停位","row-cross06":"按颜色找货",
        "row-cross07":"全仓盘点","row-cross08":"校园找车"}

STYLE="""
*{box-sizing:border-box}
body{background:#f4f6f5;color:#142e39;margin:0;font:15px/1.58 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:0 auto;padding:35px 24px 60px}
small,.hint{color:#486572;font-size:13px}
h1{font-size:clamp(26px,4vw,37px);line-height:1.3;letter-spacing:-.7px;margin:9px 0}
h2{margin:4px 0;font-size:23px}
h3{font-size:15px;margin:14px 0 6px}
p{margin:6px 0 14px}
.top{color:#007c72;font-weight:700;letter-spacing:1.8px}
nav{display:flex;gap:10px;flex-wrap:wrap;margin:20px 0 24px}
nav a{background:#183d51;color:#fff;text-decoration:none;padding:9px 16px;border-radius:24px}
section{border:1px solid #d6e1df;background:white;margin:20px 0;padding:24px;border-radius:14px;scroll-margin-top:12px}
.legend{display:flex;gap:22px;padding:8px 0 12px;flex-wrap:wrap;font-size:13px}
.legend b{font-weight:500;display:inline-flex;align-items:center;gap:5px}
.legend i{width:12px;height:12px;border-radius:3px}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;min-width:710px}
th,td{padding:10px 7px;text-align:right;border-bottom:1px solid #e1e9e7}
td:nth-child(1),th:nth-child(1){text-align:left;font-weight:600}
th{color:#506574;font-weight:500;font-size:13px}
tr.focus{background:#edf8f6;color:#034f49}
td:nth-child(2){width:36%}
td:nth-child(3){font-weight:700}
.bar{height:18px;display:flex;margin:0;background:#eef1f2;border-radius:3px;overflow:hidden}
.b0{background:#17877e}.b1{background:#315b87}.b2{background:#a09077}
details{border-top:1px solid #e1e9e7;margin-top:6px}
summary{padding:10px 0;font-weight:650;cursor:pointer;color:#255471}
summary:hover,nav a:hover{color:#008274}nav a:hover{background:#d5eeee}
.pics{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:12px}
figure{margin:0;background:#f1f5f6;border:1px solid #dae2e4;border-radius:10px;overflow:hidden}
img{width:100%;display:block;aspect-ratio:16/9;object-fit:contain;background:#e3ebee}
figcaption{padding:10px 12px}
.early{color:#00695d;background:#e1f4ef}
span.bad{color:#9a3626}
small{display:block}
.times{width:100%;background:#eff3f4;height:23px;position:relative;margin:2px 0}
.times span{position:absolute;height:100%;overflow:hidden;color:white;font-size:12px;text-align:center}
.badge{padding:4px 9px;border-radius:20px;background:#e4efee;font-size:12px;float:right;color:#255c57}
@media(max-width:680px){main{padding:20px 10px}section{padding:15px}.legend{gap:10px}}
"""


def title(row):
    f=row["facts"]
    if "reading" in f:
        r=f["reading"]
        parts=[r["asset_id"]]
        if "vehicle_present" in r:
            parts.extend(["黄线" if r["restricted"] else "白线","有车" if r["vehicle_present"] else "无车"])
        if "box_count" in r:
            parts.append(str(r["box_count"])+" 箱")
        if "color" in r:
            parts.append({"red":"红色","blue":"蓝色","white":"白色"}.get(r["color"],r["color"]))
        parts.append("入选" if r["selected"] else "未入选")
        return escape(" · ".join(parts),quote=True)
    if "box_count" in f:
        return str(f["box_count"])+" 箱"
    if "blocked" in f:
        return "受阻" if f["blocked"] else "畅通"
    if "extinguisher_present" in f:
        return "有灭火器" if f["extinguisher_present"] else "空挂架"
    return escape(str(f["asset_id"]))


def evidence(folder,meta,cap):
    g=read(folder/"grade.json")
    run=read(folder/"result.json")
    start=run["started"]
    offered={a["key"]:a for a in g["adopted"]}
    photos=[]
    for row in (run.get("report") or {}).get("records",[]) or []:
        if not isinstance(row,dict):
            continue
        site=row.get("object_id")
        proof=g["evidence"].get(site)
        if not proof or proof["source"]!=row["evidence_image_id"]:
            continue
        file=folder/"private/robot"/(proof["source"]+".jpg")
        if digest(file)!=read(folder/"masks.json")[proof["source"]]["sha256"]:
            raise ValueError("Source changed")
        jpg=b64encode(file.read_bytes()).decode("ascii")
        item=offered.get(site)
        earlier=item and item["exposure_before_return"]
        label=("等第 %d 问时拍摄"%item["step"] if earlier else "常规取证")
        text=f'{site} · {title(row)}'
        photos.append((proof["camera"],f"""<figure><img loading="lazy" alt="{text}" src="data:image/jpeg;base64,{jpg}">
<figcaption class="{'early' if earlier else ''}"><strong>{text}</strong>
<small>{proof["camera"]-start:.2f} 秒 · {label} · 第 {proof["call"]} 问确认</small></figcaption></figure>"""))
    def track(events,role):
        body=[]
        for a,b,k,v in events:
            tag=str(v) if role==1 or k=="move" else "拍"
            tag="返" if tag.startswith("home-leg") else escape(tag)
            text=f"{tag}　{a-start:.2f} 至 {b-start:.2f} 秒"
            color=0 if role==1 else 2 if k=="photo" else 1
            label=tag if (b-a)/cap>=.022 else ""
            body.append(f'<span title="{text}" class="b{color}" style="left:{(a-start)/cap*100:.4f}%;width:{(b-a)/cap*100:.4f}%">{label}</span>')
        return '<div class="times">'+"".join(body)+"</div>"
    jobs,moves,_=clock_data(folder)
    passed="通过" if g["strict"] else "未通过"
    reason={"failed-request":"模型请求曾失败。即使后来补齐结果，仍按原规则记为未通过。"}
    detail=" · ".join(escape(reason.get(v,v)) for v in g["failures"])
    t=NAMES[meta["method"]]
    extra=("" if t!="FlexED" else f'。调度器提前取得并采用 {meta["photographed_while_waiting"]} 张，主动推迟 {g["postponements"]} 次')
    return f"""<details{' open' if t=='FlexED' else ''}><summary>{t}　{passed} · {g["delivered"]}/{g["required"]} 项 · 查看时间线和照片</summary>
<p>{detail}</p><small>模型请求　数字代表第几问，包含与行动重叠的时间</small>{track(jobs,1)}
<small>移动和拍摄　S 为常规点，D 为近拍点，H 为起点，棕色短线表示拍摄</small>{track(moves,0)}
<p class="hint">实际行动与模型推理重叠 {g["overlap_s"]:.2f} 秒{extra}。时间线两行使用同一比例，悬停可查看起止时间。</p>
<div class="pics">{''.join(img for _,img in sorted(photos))}</div></details>"""


def section(key):
    root=BASE/key
    cfg=read(root/"registration.json")["config"]
    rows={m:audit(root/m,cfg) for m in NAMES}
    cap=max(r["elapsed_s"] for r in rows.values())
    contents=[]
    for m,r in rows.items():
        bars=''.join(f'<i class="b{i}" style="width:{100*r[k]/cap:.4f}%"></i>' for i,k in enumerate(("wait_s","body_s","other_s")))
        contents.append(f"""<tr class="{'focus' if m=='flexed' else ''}"><td>{NAMES[m]}</td>
<td><div class="bar">{bars}</div></td><td>{r["elapsed_s"]:.2f}</td><td>{r["wait_s"]:.2f}</td>
<td>{r["dispatched"]}</td><td>{r["restricted_s"]:.2f}</td><td>{'通过' if r["passed"] else '<span class="bad">未通过</span>'}</td></tr>""")
    details="".join(evidence(root/m,rows[m],cap) for m in ("flexed","typefly","srdrone","original"))
    count=sum(r["passed"] for r in rows.values())
    return f"""<section id="{key}"><span class="badge">{count} / 4 趟通过</span>
<h2>{escape(TITLES[key])}</h2><p>{escape(cfg["instruction"])}</p>
<div class="legend"><b><i class="b0"></i>净等待</b><b><i class="b1"></i>飞行与拍摄</b><b><i class="b2"></i>其他用时</b></div>
<div class="scroll"><table><tr><th>方法</th><th>本任务用时构成</th><th>实耗秒</th><th>等待秒</th><th>请求</th><th>受限秒</th><th>验收</th></tr>
{''.join(contents)}</table></div><p class="hint">按本组最长实际用时等比显示。所有方法各一趟。受限秒对未通过的任务计入规定上限 {cfg['deadline']} 秒。</p>
{details}</section>"""


def render(groups,out):
    if (out.suffix!=".html" or BASE.resolve() not in out.resolve().parents or not groups
            or len(set(groups))!=len(groups) or not set(groups)<=set(TITLES)):
        raise ValueError("Keep original photos in the private results area")
    nav="".join(f'<a href="#{k}">{v}</a>' for k,v in TITLES.items() if k in groups)
    parts="".join(section(k) for k in groups)
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>FlexED · 完整任务对照</title><style>{STYLE}</style><body><main>
<div class="top">FLEXED　/　跨任务开发验证</div>
<h1>等待判断时，机器人做了哪些有用的事？</h1>
<p>同一任务四种做法，从接令计时到返航交付。展开各方法，核对实际采用的照片和它对应的那一次判断。</p>
<small>GPT-6.1 Terra medium　·　CPU 仿真飞行　·　SRDrone 与 TypeFly 为平台适配　·　仅本地查看</small>
<nav>{nav}</nav>{parts}<p class="hint">只列已核验的交付证据。净等待扣除了与物理动作重叠的部分。仅用开发数据检验执行能力，各组可能有接口版本差异，不能据此推断总体胜率。</p>
</main></body></html>"""
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open("x") as f:
        f.write(page)
    print(out,len(groups),page.count("<figure>"))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("groups",nargs="+")
    args=ap.parse_args()
    render(args.groups,args.out)
