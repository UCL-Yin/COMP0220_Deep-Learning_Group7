"""Build the English briefing from its editable storyboard, local narration and FFmpeg."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import wave

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from energy import Run

WIDTH, HEIGHT = 1280, 720
INK, TEAL, MUTED = "#132E38", "#006A63", "#49616B"
PAPER, LINE, LIGHT = "#F8F8F3", "#C3D0CC", "#E6EEE8"


def font(size, bold=False):
    candidates = ["C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
                  "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError("Install Segoe UI or DejaVu Sans to render the briefing.")


def lines(draw, text, face, width):
    result = [""]
    for word in text.split():
        proposed = (result[-1]+" "+word).strip()
        if result[-1] and draw.textlength(proposed, font=face) > width:
            result.append(word)
        else:
            result[-1] = proposed
    return result


def block(draw, x, y, text, size, width, color=INK, bold=False, spacing=6):
    face = font(size, bold)
    for line in lines(draw, text, face, width):
        draw.text((x,y), line, font=face, fill=color, anchor="lt")
        y += size+spacing
    return y


def visual(scene, point, index, path):
    im = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    d = ImageDraw.Draw(im)
    d.rectangle((0,0,WIDTH,11), fill=TEAL)
    d.text((65,41), "CrisisMMD  /  "+scene["section"], font=font(20, True), fill=TEAL, anchor="lt")
    d.text((1210,42), "COMP0220", font=font(19), fill=MUTED, anchor="rt")
    y = block(d,65,91,scene["title"],48,1160,bold=True)
    y = block(d,66,y+5,scene["subtitle"],24,1140,color=MUTED)+26
    if "bars" in scene:
        bars = scene["bars"]
        for j,(label,value) in enumerate(bars):
            cy = y+53*j
            d.text((70,cy+5), label, font=font(22), fill=INK, anchor="lt")
            d.rounded_rectangle((370,cy+8,1074,cy+29),8,fill=LIGHT)
            d.rounded_rectangle((370,cy+8,370+704*float(value),cy+29),8,fill=(TEAL if j>=2 else "#739496"))
            d.text((1194,cy),f"{value:.3f}",font=font(25, True),fill=INK,anchor="rt")
    elif "table" in scene:
        rows=scene["table"]
        widths=scene["widths"]
        rh=min(52, int(316/len(rows)))
        for j,row in enumerate(rows):
            cy=y+j*rh
            if j==0:
                d.rounded_rectangle((65,cy-3,1210,cy+rh-3),7,fill=LIGHT)
            else:
                d.line((65,cy+rh-5,1210,cy+rh-5),fill=LINE,width=1)
            x=74
            for k,cell in enumerate(row):
                face=font(20 if j==0 else 23,j==0 or k==0)
                if d.textlength(str(cell),font=face)>widths[k]-12:
                    face=font(17,j==0 or k==0)
                d.text((x,cy+8),str(cell),font=face,fill=TEAL if j==0 else INK,anchor="lt")
                x+=widths[k]
    else:
        cards = scene["cards"]
        gap = 20
        cw=(1144-(len(cards)-1)*gap)//len(cards)
        for j,(head,caption) in enumerate(cards):
            x=65+j*(cw+gap)
            d.rounded_rectangle((x,y,x+cw,y+223),18,fill=LIGHT)
            cy=block(d,x+22,y+22,head,34,cw-44,color=TEAL,bold=True)
            block(d,x+22,cy+17,caption,23,cw-44)
    d.line((65,557,1210,557), fill=LINE, width=2)
    block(d,67,582,point["focus"],29,1133,bold=True)
    d.text((66,674),scene["source"],font=font(16),fill=MUTED,anchor="lt")
    d.text((1210,672),f"{index:02d}",font=font(17),fill=MUTED,anchor="rt")
    im.save(path)


def segments(scenes):
    for i,scene in enumerate(scenes,1):
        for j,point in enumerate(scene["points"],1):
            for k,sentence in enumerate(re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])",point["narration"].strip()),1):
                yield f"{i:02d}-{j:02d}-{k:02d}",scene,point,sentence


def srt_time(seconds):
    ms=round(seconds*1000)
    h, ms=divmod(ms,3600000)
    m, ms=divmod(ms,60000)
    s, ms=divmod(ms,1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def build(args,scenes):
    work=args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    if args.step == "text":
        keys = []
        for key,_,_,sentence in segments(scenes):
            keys.append(key)
            (work/(key+".txt")).write_text(sentence,encoding="utf-8")
        (work/"speech_order.json").write_text(json.dumps(keys), encoding="utf-8")
        return
    entries = list(segments(scenes))
    if args.step=="speech":
        subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-ExecutionPolicy","Bypass",
                        "-File",str(HERE/"narrate.ps1"),"-WorkDirectory",str(work)],check=True)
        return
    ffmpeg=args.ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Supply --ffmpeg with the path to FFmpeg.")
    sections, subtitles, transcript = [], [], []
    total=0.
    with wave.open(str(work/"audio.wav"), "wb") as destination:
        for key,scene,point,sentence in entries:
            i,j,_=key.split("-")
            stem=f"{i}-{j}"
            with wave.open(str(work/(key+".wav")),"rb") as src:
                if not sections:
                    destination.setparams(src.getparams())
                if (src.getnchannels(),src.getsampwidth(),src.getframerate()) != (
                    destination.getnchannels(),destination.getsampwidth(),destination.getframerate()):
                    raise ValueError("Narration formats differ.")
                start=total
                frames=src.getnframes()
                destination.writeframes(src.readframes(frames))
                total+=frames/src.getframerate()
                subtitles.append((start,total,sentence))
                pause=.15 if sections and sections[-1][0]==stem else .30
                silence=round(pause*src.getframerate())
                destination.writeframes(bytes(silence*src.getnchannels()*src.getsampwidth()))
                total+=silence/src.getframerate()
            if not sections or sections[-1][0]!=stem:
                visual(scene,point,int(i),work/(stem+".png"))
                sections.append([stem,start,total])
                if not transcript or transcript[-1][0]!=i:
                    transcript.append([i,scene["title"],start,[]])
            sections[-1][2]=total
            transcript[-1][3].append(sentence)
    # Small pace adjustment aligns the narrated edit to the assignment window.
    # Reject a script too short or long for natural speech.
    pace=total/535
    if not .80<=pace<=1.23:
        raise ValueError(f"Narration is {total:.1f}s. Edit the script to achieve 8–10 minutes.")
    mux_list=[]
    for stem,start,end in sections:
        mux_list += [f"file '{stem}.png'", f"duration {(end-start)/pace:.6f}"]
    mux_list.append(f"file '{sections[-1][0]}.png'")
    (work/"frames.txt").write_text("\n".join(mux_list)+"\n",encoding="ascii")
    import textwrap
    captions="\n\n".join(f"{n}\n{srt_time(a/pace)} --> {srt_time(b/pace)}\n"+
                         "\n".join(textwrap.wrap(s,66)) for n,(a,b,s) in enumerate(subtitles,1))
    (HERE/"captions.srt").write_text(captions+"\n",encoding="utf-8")
    body = ["# CrisisMMD narrated technical briefing", "English synthetic narration. Times refer to the delivered video."]
    for _,title,start,words in transcript:
        body += [f"## {srt_time(start/pace)[3:8]} · {title}", " ".join(words)]
    (HERE/"transcript.md").write_text("\n\n".join(body)+"\n",encoding="utf-8")
    subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-y","-f","concat","-safe","0",
                    "-i",str(work/"frames.txt"),"-i",str(work/"audio.wav"),"-i",str(HERE/"captions.srt"),
                    "-map","0:v","-map","1:a","-map","2:s","-vf","fps=12,format=yuv420p",
                    "-af",f"atempo={pace:.8f}","-c:v","libx264","-preset","veryfast","-crf","20",
                    "-threads","4","-c:a","aac","-b:a","96k","-c:s","mov_text",
                    "-metadata:s:s:0","language=eng","-movflags","+faststart","-t","535",str(HERE/"briefing.mp4")],check=True)
    print(f"Narration {total:.1f}s; playback pace {pace:.3f}; video target 535s.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("text","speech","video"))
    parser.add_argument("--work",type=Path,default=HERE/"work")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--run-id")
    args=parser.parse_args()
    scenes=json.loads((HERE/"storyboard.json").read_text(encoding="utf-8"))
    if args.step=="text":
        build(args,scenes)
        return
    if not args.run_id:
        parser.error("Supply a fresh --run-id for the compute ledger.")
    with Run(args.run_id,part="shared",task="both",model="video",seed=None,stage="artefacts",
             activity="artefact",purpose="Generate "+args.step+" for the narrated local technical briefing") as job:
        with job.fixed():
            build(args,scenes)
        job.update(examples_processed=len(scenes))


if __name__=="__main__":
    main()

