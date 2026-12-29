"""Regenerate the local, offline V7 audit, with links into original clips."""
import sqlite3
from pc.v7_audit import audit, DEST
from pc.v6_reference import DB

NAMES = dict(open='摊掌',closed='握拳',raised='上',lowered='下',left='左',right='右',
             back='正反翻掌',tilt='整掌摆动',thumb='点赞',middle='中指',transition='过渡')


def main():
    totals,times,windows,actions,fists = audit()
    db = sqlite3.connect((DB/'recordings/gestures.sqlite').as_uri()+'?mode=ro',uri=True)
    video = {}
    for k in range(18,22):
        name = f'P01_S04_L_stream_{k:04d}.mp4'
        assert (DB/'recordings/raw'/name).exists()
        values = db.execute('select idx,video_ms from frames join clips on clips.id=frames.clip where filename=?',(name,))
        for i,ms in values:
            video[k,i] = (name,ms/1000)
    db.close()

    def link(k,i):
        if i is None:
            return '—'
        name,pos = video[k,i]
        return f'<a href="../recordings/raw/{name}#t={max(pos-.35,0):.3f}" target="_blank">D{k} · {i}</a>'

    def table(head,rows):
        return ('<div><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in head.split())+
                '</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{cell}</td>' for cell in row)+'</tr>'
                for row in rows)+'</tbody></table></div>')

    def label(l):
        return NAMES.get(l,'—')

    r = totals['V7']
    count = r['hits']+r['other']
    html = [f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V7 摊掌与动作复核</title>
<style>body{{max-width:1010px;margin:auto;padding:3vw;background:#eef4f4;color:#19374a;font:16px/1.7 "Microsoft YaHei",sans-serif}}
header,section{{margin-bottom:18px;padding:24px;background:white;border-radius:14px}}
header{{background:#153a47;color:#fff}}h1,h2,p{{margin:0 0 12px}}h2{{font-size:21px}}h1{{font-size:28px}}
strong,a{{color:#007768}}header strong{{color:#9ee2ce}}div{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{padding:8px;text-align:left;border-bottom:1px solid #dde7ed}}th{{background:#e5f4f2}}
em{{color:#b14b15;font-style:normal;font-weight:bold}}summary{{cursor:pointer}}small{{color:#425967}}</style>
<header>GESTURES　/　V7　/　D18–D21　/　2,400 帧
<h1>摊掌后只放行一个新动作</h1>
<p>摊掌 <strong>{r['palms']}/39</strong>　动作 <strong>{r['hits']}/24</strong>　握拳 <strong>{r['cancel']}/6</strong>　额外候选 <strong>{r['other']}</strong></p>
同一使用者，四段录像轮流留出。阈值经过这批录像调试，结果用于开发对比。系统未执行任何操作。</header>
<section><h2>采集与核实</h2>
<p>缓存最早的三帧摊掌，连续三帧达到阈值后，只对确认帧做精细标点。暂停期间逐帧检查掌形、握拳和画面变化。摊掌分数跌落后通常隔 9 个预览帧再标点一次。前六帧变化较小则延后，达到 380 ms 后取首个可用帧。没有明显运动或已恢复摊掌时放弃本次复采。</p>
<p>接收端将复采与起始手形、白名单原型比对。每次确认摊掌只消耗一次复采机会。握拳、信号中断或上游报告离场时清除权限。点赞、中指只作手形记录。当前只统计新候选，不测试维持输出、离场识别或红外。</p>
<p>{len(windows)} 次启动和 {r['second']} 次复采共选中 {r['keys']} 个精细标点帧。两套小型预览模型逐帧工作，动作头在向右和翻掌难分时增加一次辅助比对。精细标点帧数减少不能直接换算成板端算力节省。</p></section>
<section><h2>同一口径对照</h2>''']
    metrics = ['palms','extra','hits','other','cancel','outside','keys']
    names = {'V6':'V6 原版','V7':'V7 自适应','V7-base':'自适应，关闭辅助动作头'}
    html.append(table('方法 摊掌 额外启动 动作 额外候选 握拳 区间外取消 标点帧',
        [[names.get(m,'间隔 '+m.split('+')[-1]+' 帧')]+[v[j] for j in metrics] for m,v in totals.items()]))
    html.append(f'''<p>V7 共放行 {count} 个候选，其中 {r['hits']} 个匹配可见动作，候选精确率 {r['hits']/max(count,1):.1%}，覆盖率 {r['hits']/len(actions):.1%}。无人工逐条操作意图真值。额外候选含类别错误，错类也计一次对应类别漏判。</p>
<small>沿用 V6 参考边界，摊掌从估计起点前 6 帧到该段末帧匹配。可见动作允许提前 4 帧或延后 2 帧，握拳允许提前 2 帧。D18 短促屈伸合并，D21 握拳后未经摊掌的翻掌不列目标。帧号从零开始。</small></section>
<section><h2>采集时间与 40 ms 要求</h2>''')
    html.append(table('计时区间 最短 中位数 P95 最长',[[title]+[f'{v:.1f} ms' for v in times[key]]
         for title,key in [('首帧到摊掌确认','confirmation'),('确认到复采','pause'),('退出摊掌阈值到复采','wait'),('首帧到复采','total')]]))
    html.append('''<p>暂停时间包含主动摊掌等待。第二组只取一帧，从这帧开始到输入确认最多 40 ms，且不得晚于动作完成后 40 ms。回放使用预计算结果，没有实测传输、推理和输入确认时间，无法认定达标。</p></section>
<section><h2>握拳与取消</h2><p>点击帧号在本机打开原片，提前约 0.35 秒播放。延迟从估计握拳起始计算，片头已经握拳的样本无法测反应时间。</p>''')
    html.append(table('起始帧 末帧 检出帧 检出延迟',[[link(w['clip'],w['start']),w['end'],link(w['clip'],w['frame']),
        '<em>漏检</em>' if w['delay'] is None else '片头' if w['start']==0 else str(w['delay'])+' ms'] for w in fists]))
    html.append('''</section><section><h2>24 个动作逐条复核</h2><p>优先显示不匹配的动作。向左只在 D20、有明确标记的中指只在 D19，留出相应录像后训练集缺少同类正例。单帧最高分只作诊断。</p>''')
    html.append(table('起始帧 末帧 参考 复采帧 最高分 放行 结果',[
        [link(w['clip'],w['start']),w['end'],label(w['label']),link(w['clip'],w['frame']),label(w['top']),label(w['emitted']),
        '<strong>匹配</strong>' if w['hit'] else '<em>错类</em>' if w['emitted'] else '<em>未放行</em>']
        for w in sorted(actions,key=lambda w:w['hit'])]))
    html.append('</section><section><details><summary>展开全部 40 次启动记录</summary>')
    status = dict(end='片尾',reopen='重新摊掌',cancel='握拳',stop='中止',sample='未放行')
    html.append(table('首帧 确认 变化起点 复采 变化至复采/ms 首帧至复采/ms 结果',[
        [link(w['clip'],w['first']),w['confirm'],w['depart'] or '—',link(w['clip'],w['second']),
         w['wait'] or '—',w['total'] or '—',NAMES.get(w['answer'],status[w['status']])] for w in windows]))
    html.append('</details></section></html>')
    (DEST/'V7复采复核.html').write_text(''.join(html),encoding='utf8')


if __name__=='__main__':
    main()
