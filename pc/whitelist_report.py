"""Generate the offline, searchable review page for the reference database."""
import json,sqlite3
from pc.whitelist import OUT

def build():
    db=sqlite3.connect((OUT/'gestures.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    def rows(sql):
        result=[]
        for r in db.execute(sql):
            row=dict(r)
            for k in ('summary','delta','quality','contrasts','members','evidence','sources','shapes'):
                if isinstance(row.get(k),str) and row[k].startswith(('[','{')):row[k]=json.loads(row[k])
            result.append(row)
        return result
    data=dict(
        classes=rows("SELECT * FROM class_profiles ORDER BY status DESC, samples DESC"),
        profiles=rows("SELECT * FROM motion_library WHERE level='相位' ORDER BY action,role,hand,engine"),
        actions=rows("""SELECT s.*,i.action AS original,c.filename,coalesce(e.visual,p.thumb,'') AS thumb,
            p.segment,p.proposal,p.mp_proposal,p.joint,x.prediction,x.reason FROM sequence_all s
            JOIN source_intervals i USING(source,clip) JOIN clips c USING(clip)
            LEFT JOIN examples e ON e.sample=s.source LEFT JOIN playback p ON p.event=s.source
            LEFT JOIN crosscheck x ON x.sample=s.source ORDER BY clip,s.start_ms"""),
        tracks=rows("SELECT source,engine,hand,status,measured,clean,summary,delta FROM signatures WHERE level='相位'"),
        families=rows("SELECT * FROM families ORDER BY windows DESC"),
        peers=rows("SELECT * FROM similarity ORDER BY distance"),
        links=rows('SELECT * FROM action_links ORDER BY clips DESC,n DESC'),
        edges=rows("SELECT * FROM edges WHERE level='组别' ORDER BY clips DESC,n DESC"),
        variants=rows("SELECT * FROM variants ORDER BY label,thumb"),
        triples=rows("SELECT * FROM triples WHERE level='组别' AND clips>=2"),
        windows=rows("SELECT segment,family,description,quality,thumb,peer FROM windows ORDER BY segment"))
    db.close()
    html=OUT/'特征白名单.html'
    from pathlib import Path
    content=Path(__file__).with_name('whitelist_report.html').read_text(encoding='utf8')
    html.write_text(content.replace('/*data*/null',json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')),encoding='utf8')
    print(html,html.stat().st_size)
if __name__=='__main__':build()
