"""Generate the local review and package the development candidate without recordings."""
import csv,json,sqlite3,zipfile
from pc.v5_filter import DB,OUT
from pc.edge_pack import emit
import numpy as np

def run():
    con=sqlite3.connect((OUT/'filter.sqlite').as_uri()+'?mode=ro',uri=True)
    con.row_factory=sqlite3.Row
    def read(file):return json.loads((OUT/file).read_text(encoding='utf8'))
    stats,prune,stream=map(read,['vision.json','slim.json','continuous.json'])
    top=stream['s10_0_2']
    with open(OUT/'continuous.csv',encoding='utf-8-sig') as f:
        events=[r for r in csv.DictReader(f) if r['run']=='s10_0_2']
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V5 上下手势复核</title>
<style>body{background:#eaf0f2;color:#173342;font:16px/1.7 "Microsoft YaHei",sans-serif;margin:auto;padding:3vw;max-width:1030px}
header,section{border-radius:16px;background:white;padding:24px;margin-bottom:18px;overflow:auto}
header{background:#143948;color:white}header b{color:#7dedd3}h1,h2,p{margin:0 0 12px}h2{font-size:21px}
table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:9px;text-align:left;border-bottom:1px solid #e0e8eb}th{background:#eff6f7}
a,b{color:#007565}small{color:#57717a}span{color:#b34617}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.grid div{padding:12px;background:#245060;border-radius:12px}
strong{display:block;color:#8af1d7;font-size:26px}summary{cursor:pointer}details{margin:10px 0}
</style><header>GESTURES　 /　 V5　 /　 D14–D16<h1>上下手势 · 离线复核</h1>
<p>采用 10 点加派生掌心。方向在运动中判断。当前只记录候选，不执行滚动。</p>''',
    f"""<div class="grid"><div>整段命中<strong>{top['hits']} / 15</strong></div><div>额外触发<strong>{top['extras']}</strong></div><div>70 ms 内命中<strong>{top['in70']} / 15</strong></div></div></header>""",
    '''<section><h2>01　整段回放，未提供动作起点</h2><p>方向、起点与终点都未输入识别器。每帧滚动检查，允许复用历史。候选需落在估计起手至到达后 20 毫秒之内且方向相符，每个参考只匹配一次。回正附近指尾帧起 10 帧内的额外候选。参考边界由原片估计，额外触发仍需确认。</p>
    <table><tr><th>实验</th><th>命中</th><th>额外</th><th>回正附近</th><th>到达前命中</th><th>70 ms 内</th></tr>''']
    for key,title in [('s10_0_0','只看独立窗口'),('s10_0_1','加手形与回正保护'),('s10_0_2','再参考下划前的双指状态'),('s10_1_2','再引入 D17 分支'),('s9_0_2','9 点同条件'),('s14_0_2','14 点同条件')]:
        r=stream[key]
        html.append(f"""<tr><td>{title}</td><td>{r['hits']} / 15</td><td>{r['extras']}</td><td>{r['return_extra']}</td><td>{r['before']}</td><td>{r['in70']}</td></tr>""")
    html.append('''</table><p>这里用完整逐帧输入定位候选，不能用单个窗口的帧数估计整体开销。重复同向候选在 200 毫秒内合并。记录的是新动作，不计算维持期间的滚动次数。双指先向上准备、向下触发与手掌收回仍会混淆。</p></section>
    <section><h2>02　逐段复核</h2><p>点击时间可打开本地原片。时间取视频时间轴，识别延迟另按采集时钟计算。回放需保留工程目录。</p>''')
    for tag in ['D14','D15','D16']:
        samples=list(con.execute("select * from segments where clip=? order by departure",(tag,)))
        def link(i):
            ms=con.execute('select capture_ms from frames where clip=? and frame=?',(tag,i)).fetchone()[0]
            raw=DB/'recordings/raw'/f'P01_S04_L_stream_{int(tag[1:]):04d}.mp4'
            with sqlite3.connect((DB/'hold_study/scroll.sqlite').as_uri()+'?mode=ro',uri=True) as d:
                sec=d.execute('select video_ms from scroll_frames where clip=? and frame=?',(tag,i)).fetchone()[0]/1000
            return f'<a target="_blank" href="../recordings/raw/{raw.name}#t={max(0,sec-.65):.3f},{sec+1:.3f}">{sec:.2f} 秒 ↗</a>'
        html.append(f'<details open><summary><b>{tag}</b>　{len(samples)} 段参考</summary><table><tr><th>编号</th><th>起手 → 到达 → 尾帧</th><th>方向</th><th>结果</th><th>原片</th></tr>')
        for r in samples:
            hit=next((e for e in events if e['match']==r['source']),None)
            value=hit['delay']+' ms' if hit else '<span>漏判</span>'
            html.append(f"""<tr><td>{r['source']}</td><td>{r['departure']} → {r['arrival']} → {r['last']}</td><td>{'上' if r['label']=='up' else '下'}</td><td>{value}</td><td>{link(r['departure'])}</td></tr>""")
        html.append('</table><p>额外候选　'+'　'.join(('↑' if e['direction']=='up' else '↓')+link(int(e['frame'])) for e in events if e['clip']==tag and not e['match'])+'</p></details>')
    html.append('''</section><section><h2>03　已知起手附近位置，比较帧数</h2>
    <p>帧号从 0 起算。起手取连续 2 或 3 帧，随后在第 5 帧之前或第 5 帧复验，不读取参考终点。随机方案枚举全部等概率组合，同一段会被重复评分。时间是采样中位数，不含推理和传输。</p>
    <table><tr><th>起手帧数</th><th>复验帧号</th><th>第一层方向</th><th>第二层命中</th><th>复验时刻</th><th>回正误触</th></tr>''')
    for start,mid,count in [(2,'2',3),(2,'4',3),(3,'4',4),(2,'3-5',4),(2,'random',4),(3,'random',4),(3,'random',5)]:
        r=con.execute("select * from sampling where model='s10' and branch=0 and start=? and middle=? and count=?",(start,mid,count)).fetchone()
        title=mid.replace('-', '、') if mid!='random' else '随机 '+str(count-start)+' 帧'
        html.append(f"""<tr><td>{start}</td><td>{title}</td><td>{r['stage1']}/{r['trials']}</td><td>{r['hits']}/{r['trials']}</td><td>{r['ms2']} ms</td><td>{r['return']}/{r['return_n']}</td></tr>""")
    html.append('''</table><p>第一层只在上、下两种候选中选一个，静止或回正也可能产生预测。3＋1 取 0、1、2、4 帧，已知起手时命中 15/15，另有回正 9/13 被误判。不能把 15/15 当作实际准确率。</p></section>
    <section><h2>04　定位模型</h2><p>三个重训头使用冻结的 V4 卷积层，训练与裁剪校准仅使用 S01–S03。D01–D05 的 641 帧采用融合参考，拇指、食指和中指三个指尖均在 0.2 个掌尺度以内算达标。负样本为 300 帧右手或双手画面。</p>
    <table><tr><th>方案</th><th>参数字节</th><th>每次乘加</th><th>三指达标</th><th>同时通过存在判断</th><th>负样本通过</th></tr>''')
    for label,r in [('V4',stats['v4'])]+[(f'重训 {n} 点',stats[n]) for n in ['14','10','9']]+[(f'裁剪 {n} 点',prune[n]) for n in ['14','10','9']]:
        html.append(f"""<tr><td>{label}</td><td>{r['weights']:,}</td><td>{r['mac']:,}</td><td>{r['passed']}</td><td>{r['gated_pass']}</td><td>{r['neg_accept']}</td></tr>""")
    html.append('''</table><p>V4 隐藏层保留 19/64 单元。裁剪 10 点方案保留拇指的 3 点，掌心由腕和两侧掌指关节均值推导。掌面有向面积仅是朝向线索。14,809 帧上保留的原始输出与 V4 一致。裁剪仅影响局部定位头，仍需 V3 定位器，未做实机速度验证。</p></section>
    <section><h2>05　数据用途</h2>白名单从 D06–D13 的 56 个规则候选提取起手、中段和尾段特征。D17 的 23 段只作分支参考，缺失点位不补造。D14–D16 未写入匹配模板，但用于调试规则，正式上行只来自 D16。以上是开发结果，尚无独立跨场景验证。</section></html>''')
    (OUT/'V5复核.html').write_text(''.join(html),encoding='utf8')
    con.close()
    with np.load(OUT/'slim10/student_int8.npz') as z:
        header='#pragma once\n#include <cstdint>\nnamespace roi_v5 {\nconstexpr int hidden=19, outputs=21;\n'+''.join(emit(k,z[k]) for k in z.files)+'}\n'
    (OUT/'slim10/roi_v5.hpp').write_text(header,encoding='ascii')
    with zipfile.ZipFile(OUT/'V5_10.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name in ['slim10/roi_v5.hpp','slim10/student_int8.npz','slim10/layout.json','s10_bank.json','slim.json','continuous.json']:
            archive.write(OUT/name,name)
        archive.write(DB/'edge_v1/triad/student_int8.npz','locator_v3/student_int8.npz')
        for script in ('v5_filter.py','v5_stream.py','v5_video.py','edge_predict.py'):
            archive.write(DB.parent/'pc'/script,'pc/'+script)
        archive.writestr('README.txt','''V5 离线开发包，不能直接刷入 ESP32。
先用 V3 的全图定位结果裁出宽 48%、高 60% 的区域。局部图像取 96×64 灰度，镜像与局部对比度处理见 pc/edge_predict.py 的 predict。
局部模型输入使用 slim10。全连接层宽度为 19，输出 21 个数。前 20 个为 10 组坐标，最后是存在分数。映射见 layout.json。
解压后从包目录运行 python -m pc.v5_video 录像路径.mp4 。需安装 numpy、torch、opencv-python 并保留同名 .timing.json。仅用 pc/v5_video.py 的 10 点适配器运行新模型，pc/edge_predict.py 仅提供 predict。离线批处理速度不代表设备延迟。
从 pc.v5_filter 导入 signals 和 Filter。对还原后的 N×21 数组用 signals(q,10)。用 s10_bank.json 的 records 创建 Filter，默认禁用分支增益。
pc.v5_stream.Stream(engine, history=True) 逐帧 push(采集毫秒, signals 的单行)，仅返回候选，不能绑定系统命令。依赖 numpy。批量实验请在原工程运行。
''')
if __name__=='__main__':run()
