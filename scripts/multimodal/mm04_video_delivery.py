"""Export the four recorded MM03 review cases and one MM04 training failure."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math
import statistics

import numpy as np
from PIL import ImageFont
from scripts.multimodal.mm04_evidence import CASES, directory, hash_file, video
from scripts.multimodal.mm03_launch import read, write

ROOT = Path("/root/autodl-tmp/mm04-20261201")
DEST = Path(__file__).resolve().parents[2] / "results/multimodal/mm04_20261201/videos"
STEMS = ("mm03-r59-h9-1702", "mm03-r104-d23-1701",
         "mm03-r104-h9-1702", "mm03-r104-h9-wm-1701", "mm04-m-bc-training-wheel-support")
HEADINGS = ("MM03 development  |  r59 H9 / 1702", "MM03 development  |  r104 D23 / 1701",
            "MM03 development  |  r104 H9 / 1702", "MM03 development  |  r104 H9-WM / 1701",
            "MM04 training collection  |  M-BC")


class WheelLoadChart:
    """Four traces share a fixed force scale throughout one video."""
    colors=((107,202,255),(255,183,94),(110,221,170),(214,170,250))
    def __init__(self,times,loads,labels):
        self.t=times
        self.loads=loads
        self.labels=labels
        self.limit=max(50,int(math.ceil(float(loads.max())/50))*50)
        self.heading=ImageFont.truetype("DejaVuSans-Bold.ttf",23)
        self.text=ImageFont.truetype("DejaVuSans.ttf",19)

    def draw(self,draw,index):
        left,top=1436,402
        x0,x1=left+101,left+424
        draw.rounded_rectangle((left,top,left+458,top+350),radius=10,fill=(24,30,36),outline=(90,103,112),width=2)
        draw.text((left+16,top+9),"Wheel normal loads (N)",font=self.heading,fill="white")
        draw.text((left+16,top+45),f"Offline reconstruction   |   0-{self.limit} N",font=self.text,fill=(210,219,225))
        right=max(6.,float(self.t[index]))
        start=right-6.
        first=int(np.searchsorted(self.t,start,side="left"))
        ts=self.t[first:index+1]
        px=x0+(ts-start)/6.*(x1-x0)
        for i,(wheel,color) in enumerate(zip(self.labels,self.colors)):
            y0=top+83+i*57
            y1=y0+43
            draw.text((left+16,y0-2),wheel,font=self.text,fill=color)
            draw.text((left+16,y0+20),f"{self.loads[index,i]:.0f} N",font=self.text,fill="white")
            for y in (y0,(y0+y1)//2,y1):
                draw.line((x0,y,x1,y),fill=(72,83,93),width=1)
            for j in range(4):
                x=int(x0+j*(x1-x0)/3)
                draw.line((x,y0,x,y1),fill=(61,70,78),width=1)
            points=[(float(x),float(y1-y/self.limit*(y1-y0))) for x,y in zip(px,self.loads[first:index+1,i])]
            if len(points)>=2:draw.line(points,fill=color,width=3)
            x,y=points[-1]
            draw.ellipse((x-3,y-3,x+3,y+3),fill=color)
        draw.text((x0,top+315),f"{start:.1f} s",font=self.text,fill=(208,217,221))
        draw.text((x1,top+315),f"{right:.1f} s",font=self.text,fill=(208,217,221),anchor="ra")


def specification(index):
    if index<4:
        return directory(CASES[index]),HEADINGS[index],"MM03 historical development",None
    eligible=[]
    population=[]
    for f in sorted(ROOT.glob("D/main/M-BC/seed*/block3/episodes/*/result.json")):
        row=read(f)
        failure=row.get("first_failure") or {}
        if not (row.get("origin")=="frame0" and row.get("mode")=="pure" and row.get("teacher_steps")==0
                and row.get("evaluation") is False and failure.get("reason")=="wheel_support_or_tilt"):
            continue
        population.append(row["physics_steps"])
        if (f.parent/"episode/metadata.json").is_file():
            eligible.append((row["physics_steps"],f.parent))
    target=statistics.median(population)
    chosen=min(eligible,key=lambda x:(abs(x[0]-target),str(x[1])))[1]
    return chosen,HEADINGS[index]+f" / {chosen.parents[2].name} / block 3","MM04 training collection",dict(
        criterion="Retained block-3 M-BC frame-zero failure nearest median duration of all eligible wheel-support failures.",
        population=len(population),retained=len(eligible),median_physics_steps=target)


def render(index):
    case,title,classification,selection=specification(index)
    dest=DEST/(STEMS[index]+".mp4")
    if classification=="MM04 training collection":
        result=read(case/"result.json")
        if read(case/"episode/metadata.json")["split"]!="train" or result["evaluation"] or result["origin"]!="frame0":
            raise ValueError("MM04 case identity changed")
    meta=read(case/"episode/metadata.json")
    title += f"   |   {meta['scene_id']} / {meta['side']} {meta['target_deg']:g} deg"
    video(case,dest,title,chart_type=WheelLoadChart,classification=classification)
    receipt=read(dest.with_suffix(".json"))
    receipt.update(file=dest.name,selection=selection,formal_evaluation=False)
    write(dest.with_suffix(".json"),receipt)
    return dest.name


def make_index():
    items=[]
    for stem in STEMS:
        meta=read(DEST/(stem+".json"))
        path=DEST/meta["file"]
        if meta["sha256"]!=hash_file(path):raise ValueError(f"Video digest changed: {path}")
        items.append(dict(file=path.name,receipt=stem+".json",classification=meta["classification"],
            seconds=meta["physical_seconds"],frames=meta["frames"],events=len(meta["events"]),
            first_failure=meta["failure"]["reason"],failure_seconds=meta["first_failure_seconds"],sha256=meta["sha256"]))
    write(DEST/"index.json",dict(schema="mm04-recorded-video-release-v1",width=1920,height=1080,fps=25,
        integration_steps=0,wheel_load="Offline reconstruction from saved states and controls",videos=items))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=int,choices=range(5))
    parser.add_argument("--workers",type=int,choices=range(1,6),default=1)
    args=parser.parse_args()
    if args.index is not None:render(args.index)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            for name in pool.map(render,range(5)):print(name,flush=True)
        make_index()
