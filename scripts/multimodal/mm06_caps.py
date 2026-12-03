"""Fund only complete, matched optional blocks with the remaining registered paid budget."""
from pathlib import Path
from scripts.multimodal.mm05_common import read,write
from scripts.multimodal.mm06_account import F,R

def funded_last_block(extension):
    recorded=F/'funded-blocks.json'
    if recorded.is_file():return read(recorded)['last_block']
    base_methods=[x for x in extension if x!='M06-CUR-WM']
    nwm=int('M06-CUR-WM' in extension)
    reserve=sum(read(p)['student_decisions_upper_bound'] for p in (F/'paid-reservations').glob('*.json'))
    per_block=524288
    for last in ((4,3,2) if extension else (2,)):
        max_base=9_437_184+(last-2)*3*len(base_methods)*per_block+reserve
        max_all=max_base+(last-2)*3*nwm*per_block
        if max_base<=18_874_368 and max_all<=22_020_096:
            write(recorded,dict(last_block=last,methods=extension,paid_unretained_reserved=reserve,
                   projected_main_paid_upper_bound=max_base,projected_all_paid_upper_bound=max_all,
                   rule='Keep complete same-budget comparisons and matched controls within paid caps, including recorded incidents.'))
            return last
    raise ValueError('Core block budget exceeds available authorization')

