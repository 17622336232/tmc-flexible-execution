"""Build a self-contained, no-network timeline from the sanitized public tables."""
from argparse import ArgumentParser
from csv import DictReader
from html import escape
from math import ceil
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_flight_clocks import load,ARM,FORECAST_GROUPS,RELEASE_GROUPS,TRANSFER_GROUPS
from scripts.flexed_v8_material_protocol import RELEASE_SOURCES

NAMES=dict(original="原版 GPT",srdrone="SRDrone",typefly="TypeFly",flexed="FlexED")
SITES={62:("仓库盘点","查齐四个货位，不足三箱的才读铭牌。"),
       63:("机柜巡检","检查四台机柜，只给有裂纹的读编号。"),
       64:("校园入口","检查四条通道，只给畅通的入口核实灭火器。"),
       65:("整排最少","必须等全排数量齐全，再复查所有并列最少的货位。")}
SITES.update({n:SITES[src] for n,src in zip(RELEASE_GROUPS,RELEASE_SOURCES)})
SITES.update({70:("库存最多","先盘点，再核对库存最高的货位，包括所有并列项。"),
              71:("双条件筛选","在校园找出通道畅通且配有灭火器的点位，报告编号。"),
              72:SITES[65],73:("按编号查找","找到用户指定的点位并核实灭火器，无须查完其他点。")})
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
        route=" → ".join("中途经 "+k[4:] if k.startswith("via-") else k for k in r["route"].split())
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
            why.append("第 "+escape(r["step"])+" 问 · "+escape(r["from_site"])+" "+cause)
        out.append('<p class="sub">等回复的决定　'+" · ".join(why)+"</p>")
    if int(intro.get("release_reviews",0)):
        out.append('<p class="explain">查齐之后重新比较 %d 次，实际换序 %d 次。</p>'%(
                   int(intro["release_reviews"]),int(intro["release_swaps"])))
    if int(intro.get("release_swaps",0)):
        out.append('<p>所有必须检查的点位都保留了。可在到达顺序列查看各方法先复查哪一处。</p>')
    for r in photos:
        if int(r["group"])!=n:
            continue
        t=r["photo_minus_verdict_s"]
        phrase=("判读结果回来前 %.2f 秒拍完"%-float(t) if float(t)<0 else
                "判读结果回来后 %.2f 秒拍完"%float(t)) if t else "到达时已无需拍照"
        if t:
            out.append('<p class="explain">本地备拍 %s　%s。这份照片发送 %d 次。</p>'%(
                         escape(r["towards"]),phrase,int(r["attachments"])))
        else:
            out.append('<p class="explain">前往 %s 时回复已到。没有拍照，没有发图，移动时间照计。</p>'%
                       escape(r["towards"]))
    for m in ARM:
        r=ratings[m]
        if r["passed"]=="True":
            continue
        reason=("四个读数附带返航提醒，公共接收器拒收，文字复盘又被任务字段检查拦住。保留失败，后续只用旧回复复核。"
                if n==64 and m=="srdrone" else
                "其中一次连接超时。后续重新规划、交齐证据并返航，按预先规定仍计严格失败。"
                if r.get("complete_except_transport")=="True" and int(r["timeout_count"]) else
                "首问即超时，未取得任务安排，不能用这趟判断调度会如何选择。"
                if int(r["dispatched"])==1 and int(r["timeout_count"]) and not r["route"] else
                "请求未能完成。即便后来取得报告，这次服务失败也保留在成绩中。"
                if int(r["failed_calls"]) else "未满足全部任务、证据或返航要求。")
        out.append('<p class="no">%s　%s</p>'%(NAMES[m],reason))
    out.append(offers([r for r in decisions if r["group"].endswith(str(n))]))
    out.append("</details>")
    return "".join(out)


def build(rows,flights,decisions,photos):
    groups=tuple(sorted({int(r["group"][-2:]) for r in flights}))
    if groups not in (FORECAST_GROUPS,RELEASE_GROUPS,TRANSFER_GROUPS):
        raise ValueError("Use one matched development version at a time")
    html=[HEAD,f'<header><div class="tag">FlexED　/　V8　·　连续开发组 {groups[0]}–{groups[-1]}</div>',
          '<h1>等模型答复时，机器人去了哪里？</h1>',
          '<p>四种方法在相同任务和模拟环境里运行。机器人可以先等，先到本处拍备用照片，'
          '也可以先去下一处，再按实际结果回访。真正完成要交齐证据、返回起点并通过独立验收。</p>',
          '<p>GPT-6.1 Terra medium　·　真实模型调用　·　CPU 仿真　·　开发验证，尚未独立盲测</p>']
    html.extend(f'<a href="#g{n}">{n}　{SITES[n][0]}</a>' for n in groups)
    html.append("</header>")
    html.append(summary(flights))
    for n in groups:
        html.append(scene(n,rows,flights,decisions,photos))
    note=("组 64 暴露了公共接收接口错误，不能用于主张胜过 SRDrone。" if groups==FORECAST_GROUPS
          else "这一版允许整排结果都回来后调整无指定顺序的复查。没有足够的复查项时就不调换。")
    if groups==TRANSFER_GROUPS:
        note="此批已明确说明 TypeFly 如何查询现有读数，仍保留它主动重新读图的能力。"
    html.append('<article class="fade"><strong>怎么读这四次比较</strong>'
                '<p>每个任务只试一次。SRDrone 和 TypeFly 使用原项目组件与本平台适配。时间从接受任务算至结束，'
                '包括非飞行的准备和交付。移动重叠不等于节省了同样多的时间。'
                f'{note}</p>'
                '<p>仅含相对时钟与动作摘要。点击任务标题可展开或折叠，指向色块可查看时间。</p></article></main></html>')
    return "".join(html)


def families():
    """Group by the public check to perform, never by a return or pass."""
    from scripts.flexed_v8_completion_delta import COHORTS,public
    from scripts.flexed_v8_generalization import path
    from research.flexed_v8.referee import read
    groups={}
    for file,ids,version in COHORTS:
        bank=public(file,ids,version)
        for n in ids:
            contract=read(path(n))["transfer"]
            if contract.get("mode")=="paired":
                task={"one":"指定点位找灭火器","all":"通道与灭火器双条件"}[contract["scope"]]
            elif contract["first"]=="box_count":
                task={"lt":"库存不足再查编号","all_min":"复查并列最少","all_max":"复查并列最多"}[
                    contract["condition"]["op"]]
            else:
                task={"cracked":"裂纹设备查编号","blocked":"通道畅通再查挂架"}[contract["first"]]
            block={v["method"]:v for v in bank if v["group"].endswith(str(n))}
            if (n in groups or set(block)!=set(ARM) or any(
                    v["scene"]!=contract["scene"] or v["family"]!=contract["family"] for v in block.values())):
                raise ValueError("Inconsistent task identity")
            groups[n]=(task,block)
    return groups


def family_checks(groups):
    """Omit each public family in turn, without ever changing the stored rows.

    Both the restricted analysis and the descriptive common-success analysis
    retain whole matched layouts. Do not average percentages across layouts.
    """
    for omitted in [None, *sorted({task for task,_ in groups.values()})]:
        retained={n:b for n,(task,b) in groups.items() if task!=omitted}
        if not retained:
            continue
        common={n:b for n,b in retained.items() if all(b[m]["passed"]=="True" for m in ARM)}
        yield dict(omitted=omitted,ids=tuple(retained),common_ids=tuple(common),
                   passed={m:sum(b[m]["passed"]=="True" for b in retained.values()) for m in ARM},
                   restricted={m:mean(float(b[m]["restricted_s"]) for b in retained.values()) for m in ARM},
                   elapsed={m:mean(float(b[m]["elapsed_s"]) for b in common.values())
                            for m in ARM} if common else {})


def family_panel(groups):
    checks=list(family_checks(groups))
    html=['<article id="families"><h2>分别去掉一类任务后，谁更快？</h2>',
          '<p>第一行保留全部布局。以后每行暂时去掉一整类任务，四种方法始终比较相同的布局。'
          '每行都是对同一份开发记录的重新计算，不能当作新试验。</p>']
    for key,caption in (("restricted","① 计入全部失败，每格为严格通过数和受限均时（秒）"),
                        ("elapsed","② 只看四方都严格通过的布局，每格为平均完成时间（秒）")):
        html.append('<h3>'+caption+'</h3><div class="scroll"><table><thead><tr><th>暂时去掉的任务</th>'
                    '<th>比较布局数</th>'+''.join('<th>'+NAMES[m]+'</th>' for m in ARM)+'</tr></thead><tbody>')
        for row in checks:
            ids=row["ids" if key=="restricted" else "common_ids"]
            name=escape(row["omitted"] or "全部保留")
            html.append(('<tr>' if row["omitted"] else '<tr class="our">')+
                        '<td>'+name+'</td><td>'+str(len(ids))+'</td>')
            for m in ARM:
                prefix=('%d/%d · '%(row["passed"][m],len(ids))) if key=="restricted" else ''
                html.append('<td>'+prefix+('%.2f'%row[key][m] if ids else '—')+'</td>')
            html.append('</tr>')
        html.append('</tbody></table></div>')
    target=next((r for r in checks if r["omitted"]=="指定点位找灭火器"),None)
    if target and target["elapsed"]:
        times=target["elapsed"]
        html.append('<p>去掉指定编号找灭火器的全部 %d 个布局，仍有 %d 个布局四方都成功。'
                    '在这些布局中，FlexED 平均 %.2f 秒，原版 GPT %.2f 秒，SRDrone %.2f 秒，TypeFly %.2f 秒。</p>'%(
                        len(groups)-len(target["ids"]),len(target["common_ids"]),times["flexed"],
                        times["original"],times["srdrone"],times["typefly"]))
    html.append('<p class="sub">第一张表保留了各组的失败代价。四方共同通过的均时不能代表所有任务的表现。</p></article>')
    return ''.join(html)


def overview(groups):
    """Plain HTML, all revisions retained. No external resources or live service."""
    def cells(name):
        return [g[name] for _,g in groups.values()]
    def status(r):
        if r["passed"]=="True":
            return "%.2f"%float(r["elapsed_s"])
        label=("超时后交齐" if r["complete_except_transport"]=="True" else
               "超时未交齐" if int(r["timeout_count"]) else "未交付")
        return '<span class="no">%s</span>'%label
    def header(first):
        return ('<div class="scroll"><table><thead><tr><th>'+first+'</th>'+
                "".join("<th>"+NAMES[m]+"</th>" for m in ARM)+"</tr></thead><tbody>")
    tasks=sorted({t for t,_ in groups.values()})
    total=sum(int(v["dispatched"]) for _,g in groups.values() for v in g.values())
    out=[HEAD,'<header><div class="tag">FlexED　/　V8　·　单机仿真与真实模型</div>',
         '<h1>什么时候该等，什么时候可以先动？</h1>',
         f'<p>{len(tasks)} 类任务，{len(groups)} 个布局，{len(groups)*len(ARM)} 趟飞行，{total} 次模型尝试。'
         '每个布局四种方法各做一趟，同一架仿真无人机、同一场景、同一基础模型 GPT-6.1 Terra medium。</p>',
         '<p>先看最近两批。每批单独计分。八批之间程序有修订，累计结果只用来追踪开发。</p>',
         '<a href="#recent">最近两批</a><a href="#all">按任务看全部记录</a>'
         '<a href="#families">去掉一类任务再比较</a><a href="#orders">看逐次决策和时间线</a></header>',
         '<article><h2>三次不同的决定</h2>',
         '<p><strong>等答复</strong>　61 组要找指定编号。先飞和先拍都能做，但事前估计代价偏高，'
         '机器人选择等。第一个点恰好就是目标。事后看，先去拍的选择反而有节省空间。</p>',
         '<p><strong>先取本处材料</strong>　66 组最后一处，先拍了挂架。等通道畅通的答复回来才把照片送读，'
         '这张照片最终进入了交付。69 组提前拍下的铭牌则没有用上。</p>',
         '<p><strong>先做别处的工作</strong>　68 组先继续盘点，把已经确认要查的两块铭牌留到返程，'
         '最后两块都交齐。72 组必须等全排结论齐全后才可以接近铭牌，机器人在获准后改变了复查顺序。</p>',
         '<a href="#g66">66 组</a><a href="#g68">68 组</a><a href="#g69">69 组</a>'
         '<a href="#g72">72 组</a><a href="#g73">73 组失败</a></article>',
         '<h2 id="recent">先看整批结果，失败一并计入</h2>']
    for batch in (TRANSFER_GROUPS,RELEASE_GROUPS):
        out.append(f'<h3>{batch[0]}–{batch[-1]} 组</h3>')
        out.append(summary([groups[n][1][m] for n in batch for m in ARM]))
        if batch==TRANSFER_GROUPS:
            out.append('<article><b>73 组的两次失败有何区别？</b>'
                       '<p>TypeFly 连接超时后重新规划，交齐证据并返航。FlexED 在拿到第一个动作之前连接超时，未出发。'
                       '两次均按原规则计严格失败。本批没有证明既能保证成功率、又能稳定节约 20% 的整项时间。</p></article>')
        else:
            out.append('<article>这一批 TypeFly 在整排任务中重复送出了已有读数的四张图。'
                       '70–73 组已经澄清本地查询和重新判读的差别，不能将早期重复的时间算作方法独有收益。</article>')
    out.extend(['<article id="all"><h2>全部记录按任务查看</h2><p class="sub">八批累计，含早期实现和失败。'
                '严格通过要求没有模型请求失败。“交齐并返航”还包括请求失败后靠重规划交付的回合。'
                '受限用时将失败按 720 秒计。阻塞、实际动作和尝试次数沿用每趟真实记录。</p>',
                header("累计开发账")])
    for label,fn in (("严格通过",lambda r:r["passed"]=="True"),
                     ("交齐并返航",lambda r:r["complete_except_transport"]=="True")):
        out.append("<tr><td>"+label+"</td>"+"".join(
                   f"<td>{sum(fn(v) for v in cells(m))}/{len(groups)}</td>" for m in ARM)+"</tr>")
    for label,key in (("受限均时 / 秒","restricted_s"),("实际阻塞均时 / 秒","wait_s"),("平均尝试次数","dispatched")):
        out.append("<tr><td>"+label+"</td>"+"".join(
                   "<td>%.2f</td>"%mean(float(v[key]) for v in cells(m)) for m in ARM)+"</tr>")
    out.append('</tbody></table></div><p class="sub">下方按任务展开。数字是完整交付秒数。'
               '每一行表示一组新布局。52–54 没有派发，由 55–57 接续，未重复计数。</p></article>')
    for task in tasks:
        ids=[n for n in groups if groups[n][0]==task]
        out.append(f"<details><summary>{task}　·　{len(ids)} 个布局</summary>")
        out.append(header("组别"))
        for n in ids:
            tag=f'<a href="#g{n}">{n}</a>' if n in SITES else str(n)
            out.append("<tr><td>"+tag+"</td>"+"".join(
                       "<td>"+status(groups[n][1][m])+"</td>" for m in ARM)+"</tr>")
        out.append("</tbody></table></div></details>")
    out.append(family_panel(groups))
    out.append('<article id="orders"><h2>最近十二组的每次飞行和选择</h2>'
               '<p>上行是飞行和拍照，下行是实际模型调用。两行同时有色块意味着它们同时进行。'
               '每组下方列出等待、先拍和先走的估计。早出发、拍到、允许送读、提交证据分别核对。</p>'
               '<p>SRDrone 和 TypeFly 为原项目行为树和 MiniSpec 解释器的平台适配。'
               '一次任务时间短还可能来自模型回得快、输入较短或走的路更短。</p>')
    out.extend(f'<a href="#g{n}">{n}　{SITES[n][0]}</a>' for n in sorted(SITES,reverse=True))
    out.append("</article>")
    for latest,previous,prefix,ids in ((True,False,"MIXED_",TRANSFER_GROUPS),
                                      (False,True,"RELEASE_",RELEASE_GROUPS),
                                      (False,False,"",FORECAST_GROUPS)):
        stamps,flights=load(release=previous,transfer=latest)
        menu=records((prefix or "FORECAST_")+"MOVES")
        photos=records(prefix+"LOCAL_MATERIAL")
        for n in ids:
            out.append(scene(n,stamps,flights,menu,photos))
    out.append('<article><a href="#all">返回全部任务</a><a href="#recent">返回最近两批</a></article></main></html>')
    return "".join(out)


def records(name):
    with Path("docs/FLEXED_V8_"+name+".csv").open(newline="") as f:
        return list(DictReader(f))


def main():
    parser=ArgumentParser()
    parser.add_argument("destination",type=Path)
    scope=parser.add_mutually_exclusive_group()
    scope.add_argument("--release",action="store_true")
    scope.add_argument("--transfer",action="store_true")
    scope.add_argument("--overview",action="store_true")
    args=parser.parse_args()
    if args.overview:
        page=overview(families())
    else:
        rows,flights=load(release=args.release,transfer=args.transfer)
        prefix="MIXED_" if args.transfer else "RELEASE_" if args.release else ""
        page=build(rows,flights,records((prefix or "FORECAST_")+"MOVES"),records(prefix+"LOCAL_MATERIAL"))
    with args.destination.open("x",encoding="utf-8") as f:
        f.write(page)


if __name__=="__main__":
    main()
