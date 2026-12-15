"""Build a self-contained, no-network timeline from the sanitized public tables."""
from argparse import ArgumentParser
from csv import DictReader
from html import escape
from math import ceil
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_flight_clocks import load,ARM,FORECAST_GROUPS,RELEASE_GROUPS
from scripts.flexed_v8_material_protocol import RELEASE_SOURCES

NAMES=dict(original="原版 GPT",srdrone="SRDrone",typefly="TypeFly",flexed="FlexED")
SITES={62:("仓库盘点","查齐四个货位，不足三箱的才读铭牌。"),
       63:("机柜巡检","检查四台机柜，只给有裂纹的读编号。"),
       64:("校园入口","检查四条通道，只给畅通的入口核实灭火器。"),
       65:("整排最少","必须等全排数量齐全，再复查所有并列最少的货位。")}
SITES.update({n:SITES[src] for n,src in zip(RELEASE_GROUPS,RELEASE_SOURCES)})
HEAD="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>FlexED V8 · 四方实验记录</title>
<style>
*{box-sizing:border-box}body{background:#eff3f5;color:#122b37;font:16px/1.65 system-ui,"Noto Sans CJK SC",sans-serif;margin:0}
main{max-width:1110px;margin:24px auto;padding:12px}header,article,details{background:white;border-radius:15px;
border:1px solid #d6e3e7;margin:0 0 18px;padding:1.6rem}
header{background:#103341;color:#f6fdfd;padding:2.2rem}h1{font-size:clamp(23px,3vw,35px);margin:8px 0 14px}
header p{color:#d5e5eb;max-width:60em}h2{margin:0 0 .65rem;font-size:1.18rem}p{margin:.55rem 0}
a{display:inline-block;margin:5px 8px 0 0;border-radius:7px;background:#e5f8f4;color:#073e41;
padding:.32em .8em;font-size:.88rem;text-decoration:none}a:hover,a:focus{background:#ffdb94}
small,.sub{color:#4e6570;font-size:.87rem}.tag{letter-spacing:.1em;font-size:.83rem;color:#8febd3}
table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:.95rem}
td,th{padding:.66rem .75rem;border-bottom:1px solid #e4ebee;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left}th{font-weight:600;color:#405862;background:#f3f7f8}
tr.our{background:#e4f6f0}tr.our td:first-child{font-weight:bold;color:#006855}
.no{color:#a6331a;font-weight:700}.ok{color:#03624f}.index{margin:0 .7em 0 0;font-size:.97em;color:#147562}
.chart{min-width:810px}.scroll{overflow-x:auto}summary{cursor:pointer;font-size:1.2rem;font-weight:650}
.legend{display:flex;gap:16px;flex-wrap:wrap;align-items:center;margin:14px 0;font-size:.87rem}
i{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:middle;margin-right:5px}
.move{background:#157663}.photo{background:#db9219}.model{background:#416a9d}.failed{background:#af4832}
.track,.head{display:grid;grid-template-columns:155px 1fr;align-items:center;border-bottom:1px solid #ecf0f1}
.track{padding:10px 0}.head{height:28px}.bar{position:relative;height:46px;background:#eff4f6;border-radius:4px}
.time{position:relative;font-variant-numeric:tabular-nums;font-size:.78rem;color:#466270}
.time span,.grid{position:absolute}.time span{transform:translate(-50%,-50%)}
.grid{height:100%;border-left:1px solid #d6e2e7}
.segment{position:absolute;overflow:hidden;white-space:nowrap;top:3px;height:19px;border-radius:2px;
color:white;font:11px/19px system-ui;text-align:center;min-width:1px}
.segment:hover,.segment:focus{outline:2px solid #122b37;z-index:2}.lower{top:24px}
.explain{background:#f4f7f9;font-size:.92rem;margin-top:14px;border-radius:7px;padding:.8rem 1rem}
.steps{border-top:1px solid #e4e9ea;padding-top:.85rem;font-size:.94rem}.key{padding:2px 5px;border-radius:3px;
background:#e4f6f0;color:#085b4e}.unit{font-size:.8em;color:#4e6570}.route{font-variant-numeric:tabular-nums}
.fade{color:#506873}.record{color:#406773;font-size:.8em}
@media(max-width:640px){header,article,details{padding:1rem}main{margin:0}.legend{gap:6px}td,th{padding:.5rem}}
@media print{body{background:#fff}header,article,details{break-inside:avoid}main{margin:0}*{print-color-adjust:exact}}
</style><main>"""


def times(row,*fields):
    return "".join("<td>%.2f</td>"%float(row[f]) for f in fields)


def summary(flights):
    def values(name):
        return [r for r in flights if r["method"]==name]
    out=["<article><h2>四种方法各跑了四趟</h2>",
         '<div class="scroll"><table><thead><tr><th>方法</th><th>严格通过</th><th>受限均时 / 秒</th>',
         "<th>实际阻塞 / 秒</th><th>平均尝试次数</th></tr></thead><tbody>"]
    for m in ARM:
        series=values(m)
        ok=sum(v["passed"]=="True" for v in series)
        out.append('<tr class="%s"><td>%s</td><td>%d / %d</td>'%(
                   "our" if m=="flexed" else "",NAMES[m],ok,len(series)))
        out.append("".join("<td>%.2f</td>"%mean(float(x[k]) for x in series) for k in
                           ("restricted_s","wait_s","dispatched"))+"</tr>")
    out.append('</tbody></table></div><p class="sub">失败占满 720 秒。实际阻塞和尝试次数保留全部回合。'
               '下图显示实际经历的时间，失败没有算成快速完成。</p>')
    for m in ARM[:-1]:
        a,b=[{r["group"]:float(r["elapsed_s"]) for r in values(k) if r["passed"]=="True"}
             for k in (m,"flexed")]
        keys=sorted(a.keys()&b.keys())
        if keys:
            x,y=[mean(s[k] for k in keys) for s in (a,b)]
            out.append('<p>与 <strong>%s</strong> 共同通过的 %d 项中，FlexED 平均 %.2f 秒，对照 %.2f 秒，%s %.1f%%。</p>'%
                       (NAMES[m],len(keys),y,x,"少用" if x>y else "多用",abs(100*(1-y/x))))
    out.append('<p class="sub">共同通过的任务因对照而异。这些小样本只描述开发记录，服务时长和任务内容也会影响差距。</p></article>')
    return "".join(out)


def segment(row,limit):
    first,last=float(row["start"]),float(row["end"])
    width=last-first
    action=row["kind"]
    if action=="model":
        label="请求 "+row["call"]
        what={"start":"首问","controller":"控制","read":"判读","failed":"失败"}[row["role"]]
        if row["role"]=="read":
            what+=" · "+row["camera_count"]+" 张"
        label+=" · "+what
        style="lower "+("failed" if row["role"]=="failed" else "model")
        mark=row["call"] if row["role"]!="failed" else "失败"
    else:
        mark=row["station"] if action=="move" else ""
        label=("飞向 " if action=="move" else "拍摄 ")+row["station"]
        style=action
    note=escape("%s　%.3f–%.3f 秒，耗时 %.3f 秒"%(label,first,last,width))
    return ('<span class="segment %s" style="left:%.5f%%;width:%.5f%%" tabindex="0" '
            'title="%s" aria-label="%s">%s</span>')%(style,100*first/limit,100*width/limit,
                                                     note,note,escape(mark) if width>limit*.029 else "")


def offers(rows):
    """Make all three choices visible, including a legal but losing alternative."""
    if not rows or not all("G_status" in x for x in rows):
        return ""
    fallback={"no-candidate":"无候选","no-proof":"余量未证实","no-price":"缺估价","risk":"风险超限"}
    def price(item,k):
        status=item[k+"_status"]
        if status in fallback:
            return fallback[status]
        return "%+.2f"%float(item[k+"_gain_s"])
    out=['<h3>每次收到答复前，机器人是怎么算的？</h3>',
         '<p class="sub">把按现有安排等待当作 0。正数是当时预计整项能少用的秒数，负数表示更慢。'
         '每列取风险和共同预算都合格的最高值，须超过 0.25 秒才值得改。预测值不能相加，也不能当成实测节约。</p>',
         '<div class="scroll"><table><thead><tr><th>当时位置</th><th>等答复</th><th>先拍本处</th>'
         '<th>先去别处</th><th>历史布局数</th><th>实际动作</th></tr></thead><tbody>']
    for r in rows:
        stage=" · 已拍" if r["when"]=="after-shutter" else ""
        result=("等答复" if r["decision"]=="W" else "本次未出发" if r["dispatched"]!="True"
                else ("先备拍 " if r["decision"][0]=="P" else "先去 ")+escape(r["destination"]))
        out.append('<tr><td>%s %s%s</td><td>0</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>'%(
             escape(r["step"]),escape(r["from_site"]),stage,price(r,"P"),price(r,"G"),
             escape(r["history_layouts"]) if int(r["history_layouts"]) else "—",result))
    out.append('</tbody></table></div>')
    return "".join(out)


def scene(n,allrows,flights,decisions,photos):
    title,description=SITES[n]
    ratings={r["method"]:r for r in flights if r["group"].endswith(str(n))}
    spans=[r for r in allrows if int(r["group"])==n]
    scale=ceil(max(float(v["elapsed_s"]) for v in ratings.values())/20)*20
    out=[f'<details open id="g{n}"><summary><span class="index">{n}</span>{title}</summary>',
         f'<p>{description}</p>',
         '<div class="legend"><span><i class="move"></i>飞行</span><span><i class="photo"></i>拍照</span>',
         '<span><i class="model"></i>服务调用</span><span><i class="failed"></i>请求失败</span>',
         '<span class="sub">横轴为秒，同一行上下重叠表示同时进行</span></div>',
         '<div class="scroll"><div class="chart"><div class="head"><div>整趟实际用时</div><div class="time">']
    out.extend('<span style="left:%.4f%%">%d</span>'%(100*t/scale,t) for t in range(0,scale,20))
    out.append("</div></div>")
    for m in ARM:
        r=ratings[m]
        passed=r["passed"]=="True"
        flag='<span class="ok">通过</span>' if passed else '<span class="no">失败</span>'
        out.append('<div class="track"><div><b>%s</b><br>%s 秒 · %s</div><div class="bar">'%
                   (NAMES[m],format(float(r["elapsed_s"]),".2f"),flag))
        out.extend('<div class="grid" style="left:%.4f%%"></div>'%(100*t/scale) for t in range(0,scale,20))
        out.extend(segment(e,scale) for e in spans if e["method"]==m)
        out.append("</div></div>")
    out.append('</div><table><thead><tr><th>方法</th><th>飞行和拍照 / 秒</th><th>阻塞 / 秒</th>'
               '<th>重叠 / 秒</th><th>尝试</th><th>到达顺序</th></tr></thead><tbody>')
    for m in ARM:
        r=ratings[m]
        route=" → ".join(r["route"].split())
        out.append('<tr class="%s"><td>%s</td>%s<td>%s</td><td class="route">%s</td></tr>'%
                   ("our" if m=="flexed" else "",NAMES[m],times(r,"body_s","wait_s","overlap_s"),
                    escape(r["dispatched"]),escape(route) or "未出发"))
    out.append('</tbody></table></div><p class="sub">S 是全景，D 是对应近照，H 是起点，R 是中间航段。'
               '尝试含初始规划、读图和后续控制。重叠已从阻塞里扣除。</p>')
    moves=[r for r in decisions if r["group"].endswith(str(n)) and r["dispatched"]=="True"]
    intro=ratings["flexed"]
    out.append('<p class="steps"><strong>FlexED 实际做了什么</strong>　'
               f'提前出发 {len(moves)} 次，严格交付用上 {sum(r["strict_use"]=="True" for r in moves)} 次。'
               '计算共 %.1f 毫秒。</p>'%float(intro["decision_ms"]))
    for r in moves:
        a,b=r["from_site"],r["destination"]
        name="先去本处取材" if r["decision"][0]=="P" else "先做另一项"
        what="最终采用" if r["strict_use"]=="True" else "没有计入严格采用"
        out.append('<span class="key">%s → %s</span> %s，比回复早 %.2f 秒动身，%s。<br>'%
                   (escape(a),escape(b),name,float(r["lead_at_departure_s"]),what))
    waits=[r for r in decisions if r["group"].endswith(str(n)) and r["decision"]=="W"]
    if waits:
        why=[]
        for r in waits:
            cause=("预计收益不够，保持原位" if r["cause"]=="preserve" and r["priced"] else
                   "当前没有获准的提前行动" if not r["legal_instrument"] else
                   "没有通过全部检查的提前方案")
            why.append(escape(r["from_site"])+" "+cause)
        out.append('<p class="sub">等回复的决定　'+" · ".join(why)+"</p>")
    if int(intro.get("release_reviews",0)):
        out.append('<p class="explain">查齐之后重新比较 %d 次，实际换序 %d 次。</p>'%(
                   int(intro["release_reviews"]),int(intro["release_swaps"])))
    for r in photos:
        if int(r["group"])!=n:
            continue
        t=r["photo_minus_verdict_s"]
        phrase=("判读结果回来前 %.2f 秒拍完"%-float(t) if float(t)<0 else
                "判读结果回来后 %.2f 秒拍完"%float(t)) if t else "到达时已无需拍照"
        out.append('<p class="explain">本地备拍 %s　%s。这份照片发送 %d 次。</p>'%(
                     escape(r["towards"]),phrase,int(r["attachments"])))
    for m in ARM:
        r=ratings[m]
        if r["passed"]=="True":
            continue
        reason=("四个读数附带返航提醒，公共接收器拒收，文字复盘又被任务字段检查拦住。保留失败，后续只用旧回复复核。"
                if n==64 and m=="srdrone" else
                "请求未能完成。即便后来取得报告，这次服务失败也保留在成绩中。"
                if int(r["failed_calls"]) else "未满足全部任务、证据或返航要求。")
        out.append('<p class="no">%s　%s</p>'%(NAMES[m],reason))
    out.append(offers([r for r in decisions if r["group"].endswith(str(n))]))
    out.append("</details>")
    return "".join(out)


def build(rows,flights,decisions,photos):
    groups=tuple(sorted({int(r["group"][-2:]) for r in flights}))
    if groups not in (FORECAST_GROUPS,RELEASE_GROUPS):
        raise ValueError("Use one matched development version at a time")
    html=[HEAD,f'<header><div class="tag">FlexED　/　V8　·　连续开发组 {groups[0]}–{groups[-1]}</div>',
          '<h1>等模型答复时，机器人去了哪里？</h1>',
          '<p>四种方法在相同任务和模拟环境里运行。机器人可以先等，先到本处拍备用照片，'
          '也可以先去下一处，再按实际结果回访。真正完成要交齐证据、返回起点并通过独立验收。</p>',
          '<p>GPT-6.1 Terra medium　·　真实模型调用　·　CPU 仿真　·　非正式盲测</p>']
    html.extend(f'<a href="#g{n}">{n}　{SITES[n][0]}</a>' for n in groups)
    html.append("</header>")
    html.append(summary(flights))
    for n in groups:
        html.append(scene(n,rows,flights,decisions,photos))
    note=("组 64 暴露了公共接收接口错误，不能用于主张胜过 SRDrone。" if groups==FORECAST_GROUPS
          else "这一版允许整排结果都回来后调整无指定顺序的复查。没有足够的复查项时就不调换。")
    html.append('<article class="fade"><strong>怎么读这四次比较</strong>'
                '<p>每个任务只试一次。SRDrone 和 TypeFly 使用原项目组件与本平台适配。时间从接受任务算至结束，'
                '包括非飞行的准备和交付。移动重叠不等于节省了同样多的时间。'
                f'{note}</p>'
                '<p>仅含相对时钟与动作摘要。点击任务标题可展开或折叠，指向色块可查看时间。</p></article></main></html>')
    return "".join(html)


def main():
    parser=ArgumentParser()
    parser.add_argument("destination",type=Path)
    parser.add_argument("--release",action="store_true")
    args=parser.parse_args()
    def records(name):
        with Path("docs/FLEXED_V8_"+name+".csv").open(newline="") as f:
            return list(DictReader(f))
    rows,flights=load(release=args.release)
    page=build(rows,flights,records("RELEASE_MOVES" if args.release else "FORECAST_MOVES"),
               records("RELEASE_LOCAL_MATERIAL" if args.release else "LOCAL_MATERIAL"))
    with args.destination.open("x",encoding="utf-8") as f:
        f.write(page)


if __name__=="__main__":
    main()
