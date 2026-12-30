"""Render the palm trigger audit, emit metadata and separate board-side weights."""
import csv,sqlite3,json,zipfile
import numpy as np
from pc.palm_replay import replay,grade
from pc.v6_reference import DB,OUT,CLIPS,SPANS,POSES

def run():
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>摊掌启动与复采复核</title><style>body{font:16px/1.7 "Microsoft YaHei",sans-serif;background:#eff3f6;color:#153546;max-width:1080px;margin:auto;padding:3vw}
section,header{padding:24px;border-radius:14px;background:white;margin-bottom:18px;overflow:auto}
header{background:#133b4a;color:white}h1,h2,p{margin:0 0 12px}h2{font-size:20px}
b,a{color:#00786f}header b{color:#83ebd1}span{color:#a64916}small{color:#436173}
table{width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}
td,th{text-align:left;border-bottom:1px solid #dfe7ea;padding:8px}th{background:#e9f4f4}
summary{cursor:pointer}details{margin:15px 0}</style><header>GESTURES　/　V6　/　D18–D21
<h1>摊掌完成即开始采集</h1>
<p>第一组保留最先检测到摊掌的连续三帧。期间暂停精细标点，保留轻量预览。摊掌分数降至 0.35 以下后，隔两帧复采。每次摊掌只允许一个新动作。</p>
<b>离线开发结果 · 未连接系统输入 · 未进行板端计时</b></header>
<section><h2>01　先看启动信号</h2>
<table><tr><th>确认方式</th><th>参考摊掌覆盖</th><th>额外启动</th><th>确认耗时中位数</th></tr>
<tr><td>两帧</td><td>39 / 39</td><td>3</td><td>31.9 ms</td></tr>
<tr><td>三帧</td><td>38 / 39</td><td>1</td><td>63.6 ms</td></tr></table>
<p>三帧方案漏掉 D18 第 564–579 帧。额外一次为 D19 第 595 帧起，片尾又摊掌，尚无完整后续动作。确认耗时从第一帧开始计算，前两帧通过缓存保留。</p>
<small>2,400 帧，按录像轮流留出一段。边界由原片抽查估计。起始允许提前 6 帧，至该摊掌片段末帧一对一匹配。只有 25 次首帧在估计起点前后 3 帧内。早期录像仅辅助训练。同一使用者、相近环境，阈值仍是开发值。</small></section>
<section><h2>02　暂停多久再复采</h2>
<p>摊掌持续约 0.37–2.24 秒。固定从首帧算起 100 ms 后再拍，三帧档的 38 次匹配都还在摊掌区间。根据变化复采时，31 次落在估计离开摊掌后的 6 帧内，3 次过早、3 次较晚，另 1 次到片尾没有复采。这里评估的是采样位置。</p>
<p>第一组结束到复采的间隔中位数约 853 ms。轻量检测仍使用逐帧画面。三帧加一次复采共选中 154 帧供精细标点，实际开发回放预先算了全部点位。没有实测功耗或板端推理时间。</p></section>
<section><h2>03　动作与取消仍需复核</h2>
<table><tr><th>方案</th><th>可见动作命中</th><th>额外候选</th><th>握拳检出</th></tr>
<tr><td>持续比对</td><td>14 / 24</td><td>23</td><td>4 / 6</td></tr>
<tr><td>摊掌放行后持续比对</td><td>8 / 24</td><td>15</td><td>4 / 6</td></tr>
<tr><td>三帧启动＋变化后两帧处单次复采</td><td>2 / 24</td><td>4</td><td>2 / 6</td></tr></table>
<p>单次复采容易拍到过渡手形，暂不可直接触发操作。整掌上下摆动记作干扰，正反翻掌与双指左右分开。一个摊掌后的屈伸合并为一个样本，握拳后未重新摊掌的动作不放行。点赞与中指仅为可见手形。并非逐条用户意图真值。</p>
<small>左向手形和中指仅在单段有清晰参考，留出该段时库内缺少同类。额外候选为参考区间外、重复或异类候选。可见形态开始前 4 帧至最后帧后 2 帧为匹配窗。6 段握拳包括片头、动作后和单独取消。</small></section>
<section><h2>04　逐段复核</h2><p>帧号从零起算。点击时间可打开原片。视频位置和实际采集时钟分开记录。</p>''']
    timeline=[];summary=[]
    db=sqlite3.connect((DB/'recordings/gestures.sqlite').as_uri()+'?mode=ro',uri=True)
    labels={'departure':'离开摊掌后 1–6 帧','early':'偏早','open':'仍是摊掌','late':'超过 6 帧','miss':'未启动','no_second':'片尾无复采'}
    for k in CLIPS:
        raw=f'P01_S04_L_stream_{k:04d}.mp4'
        video=[v[0]/1000 for v in db.execute('select video_ms from frames join clips on clips.id=frames.clip where filename=? order by idx',(raw,))]
        starts,events,cancels,keys,t=replay(k,'enhanced3','single2')
        stats,windows,_=grade(k,'enhanced3','single2')
        assert len(video)==len(t)
        html.append(f"""<details open><summary><b>D{k}　{stats['matched']} / {stats['palms']} 段</b>　额外 {stats['extra']} 次</summary><table>
        <tr><th>参考帧</th><th>第一组</th><th>第二组</th><th>暂停时间</th><th>复采位置</th><th>原片</th></tr>""")
        for r in windows:
            first=r['first'];second=r['second']
            gap=round(float(t[second]-t[first+2])) if second is not None else None
            a,b=r['a'],r['b']
            s=video[a]
            title=labels[r['status']]
            if r['status']!='departure':title='<span>'+title+'</span>'
            html.append(f"""<tr><td>{a}–{b}</td><td>{str(first)+'–'+str(first+2) if first is not None else '—'}</td>
            <td>{second if second is not None else '—'}</td><td>{str(gap)+' ms' if gap else '—'}</td><td>{title}</td>
            <td><a target="_blank" href="../recordings/raw/{raw}#t={max(0,s-.25):.3f},{video[b]+.8:.3f}">{s:.2f} 秒 ↗</a></td></tr>""")
        html.append('</table></details>')
        with np.load(OUT/f'enhanced_{k}.npz') as m:probs=m['scores'][m['clip']==k]
        for i,(now,pr) in enumerate(zip(t,probs)):
            timeline.append((k,i,round(float(now),3),round(video[i]*1000,2),float(pr[1]),float(pr[2]),int(i in keys)))
        for w in starts:
            a,c,b=w['first'],w['confirm'],w['second']
            summary.append((k,a,c,b,float(t[a]),float(t[c]),float(t[b]) if b is not None else None,None,None))
    db.close()
    html.append('''</section><section><h2>05　两块板分工和 40 ms</h2>
<p>XIAO 负责摊掌信号、缓存、14＋1 点位和手形分数。精细标点信息以 98 字节消息传给 StackChan。后者按本地模板复核，握拳优先，一次启动最多放行一次。原图与关键帧留在本地，现阶段未验证图像传输。</p>
<p>输入端成功确认必须同时满足从第二组首次采集起不超过 40 ms，且不晚于动作完成后 40 ms。前面的暂停不计入第二组处理时间。数据库保留两个时钟位置，动作完成与输入回执缺失时不判通过。</p></section></html>''')
    (OUT/'摊掌启动复核.html').write_text(''.join(html),encoding='utf8')
    dst=sqlite3.connect(':memory:')
    dst.execute('create table marker_frames(clip integer,frame integer,captured_ms real,video_ms real,p_open real,p_closed real,keyframe integer,primary key(clip,frame))')
    dst.executemany('insert into marker_frames values(?,?,?,?,?,?,?)',timeline)
    dst.execute('create table acquisitions(clip integer,first integer,confirmed integer,second integer,first_ms real,confirmed_ms real,second_ms real,action_complete_ms real,host_ack_ms real)')
    dst.executemany('insert into acquisitions values(?,?,?,?,?,?,?,?,?)',summary)
    dst.execute('create view timing as select *,host_ack_ms-second_ms as verify_ms,host_ack_ms-action_complete_ms as late_ms,case when host_ack_ms is null or second_ms is null or action_complete_ms is null then null else host_ack_ms between second_ms and min(second_ms+40,action_complete_ms+40) end as passed from acquisitions')
    dst.commit()
    disk=sqlite3.connect(OUT/'palm.sqlite');dst.backup(disk);disk.close();dst.close()
    root=DB.parent
    with zipfile.ZipFile(OUT/'Palm_V6.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['esp32/frame.hpp','esp32/xiao/landmarks.hpp','esp32/xiao/palm_capture.hpp','esp32/stackchan/palm_permission.hpp',
                'pc/v6_prepare.py','pc/v6_reference.py','pc/v6_marker.py','pc/v6_train.py','pc/teacher.py',
                'pc/palm_trigger.py','pc/palm_replay.py','pc/palm_report.py','tests/palm_pair.cpp','tests/test_palm.py']:
            z.write(root/name,name)
        for name in ['enhanced_0.pt','vision_0.pt']:z.write(OUT/name,'esp32/xiao/'+name)
        z.write(OUT/'stack_bank.json','esp32/stackchan/stack_bank.json')
        z.writestr('README.txt','''V6 离线开发包，不是可刷写固件。不含录像。
两个视觉检查点是 PyTorch CPU 权重。enhanced_0.pt 对应 pc.v6_marker.model，vision_0.pt 对应 pc.v6_train.model。训练输入与坐标换算见 pc.v6_prepare、pc.v6_marker、pc.v6_train。0 表示全部样本训练版，复核使用逐录像留出版。
StackChan 的模板在 esp32/stackchan/stack_bank.json，参考比对代码在 pc/palm_trigger.py。两个头文件只处理采样时序、消息和一次放行，不包含相机驱动、神经网络执行、物理通信或主机按键。按每个可信连接实例化，断开或失去在场信号时主动清空状态。
本地完整工程可按 prepare、marker、marker --extended、train、palm_replay、palm_report 顺序运行对应 pc 模块。需历史 Database 与原始视频。单独验证 C++ 可编译 tests/palm_pair.cpp。
''')
if __name__=='__main__':run()
