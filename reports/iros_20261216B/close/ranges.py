"""Paired summaries for the held-start dynamic matrix. Use python -B ranges.py dynamic_summary.csv."""
from pathlib import Path
from statistics import median
import csv,sys,math
from collections import Counter

def report(source):
    data=list(csv.DictReader(Path(source).read_text(encoding='utf8').splitlines()))
    trial={r['case']:r for r in data if r['variant']=='replay'}
    slots=sorted(trial)
    assert len(trial)==6
    for group in ['replay','light','moderate','heavy']:
        rows=[r for r in data if r['variant']==group]
        if not rows:continue
        assert len(rows)==len({r['case']for r in rows})
        assert all(abs(float(r['at_onset_deg'])-float(trial[r['case']]['at_onset_deg']))<1e-10 for r in rows)
        reached=[r for r in rows if float(r['steps'])>12500]
        window=[r for r in rows if int(r['post300'])]
        wins=[r for r in rows if int(r['full'])]
        print(group,dict(n=len(rows),reached=len(reached),panel300=len(window),passed=len(wins),
              strict=sum(int(r['strict'])for r in rows),failed=Counter(r['failure']for r in rows if r['failure'])))
        for key,w in [('progress_under_load_deg',reached),('post300_progress_deg',window),
                      ('post300_abs_rate_deg_s',window),('post300_peak_N',window),('post300_gap_mm',window),
                      ('close_s',wins),('peak_N',wins),('end_deg',wins)]:
            if w:
                vals=[float(r[key])for r in w]
                delta=[v-float(trial[r['case']][key]) for v,r in zip(vals,w)]
                print(key,len(vals),*(round(f(vals),5)for f in (min,median,max)),round(median(delta),5))
        for r in rows:
            if not int(r['full']):print(r['case'],r['failure'],int(r['steps'])*.002,round(float(r['end_deg']),4))
if __name__=='__main__':report(sys.argv[1])
