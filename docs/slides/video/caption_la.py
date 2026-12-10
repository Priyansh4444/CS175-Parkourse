"""Caption a live lookahead run: map card, jump counter, miss banners, end card. Black + Google Sans."""

import json
import subprocess
import sys

m = sys.argv[1]
src, out = f"map{m}-la2-live.mp4", f"map{m}-la2-live-captioned.mp4"
with open(f"map{m}-la2-live.json") as fh:
    e = json.load(fh)
B = "/home/pronsh/.local/share/fonts/google/GoogleSans-Bold.ttf"
M = "/home/pronsh/.local/share/fonts/google/GoogleSans-Medium.ttf"
n = len(e)
role = {
    "1": "Map 1  ·  validation map",
    "2": "Map 2  ·  test map, never trained on",
    "3": "Map 3  ·  test map, never trained on",
}[m]
sim = {
    "1": "Simulator predicted 28 / 28",
    "2": "Same miss as the simulator  ·  no plan can land jump 15",
    "3": "Same misses as the simulator  ·  no plan can land 12, 15 or 21",
}[m]
T0 = 2.4


def esc(s):
    return s.replace(":", "\\:").replace("'", "’").replace(",", "\\,")


p = [
    "drawbox=x=0:y=0:w=iw:h=128:color=black:t=fill",  # HUD bar; also hides Minecraft's chat-verification toast
    f"drawtext=fontfile={B}:text='LIVE  ·  {esc(role)}':x=48:y=24:fontsize=36:fontcolor=white",
    f"drawtext=fontfile={M}:text='2-jump lookahead  ·  checks each plan in the simulator before jumping  ·  after a miss it restarts on the next block':x=48:y=78:fontsize=23:fontcolor=0x9fb3c8",
]
landed = 0
for i, ev in enumerate(e):
    a = ev["t_start"] - T0 - 0.6
    b = (e[i + 1]["t_start"] - T0 - 0.6) if i + 1 < n else 999
    p.append(
        f"drawtext=fontfile={B}:text='Jump {ev['jump']} / {n}':x=w-tw-48:y=20:fontsize=44:fontcolor=white:enable='gte(t,{a:.2f})*lt(t,{b:.2f})'"
    )
    p.append(
        f"drawtext=fontfile={M}:text='landed {landed}':x=w-tw-48:y=78:fontsize=24:fontcolor=0x22d3ee:enable='gte(t,{a:.2f})*lt(t,{b:.2f})'"
    )
    landed += ev["landed"]
    if not ev["landed"]:
        t = ev["t_end"] - T0
        p.append(
            f"drawtext=fontfile={B}:text='Missed jump {ev['jump']}  →  restart on the next block':x=(w-tw)/2:y=h*0.80:fontsize=46:fontcolor=white:box=1:boxcolor=0xdc2626@0.92:boxborderw=22:enable='between(t,{t:.2f},{t + 1.8:.2f})'"
        )
end = e[-1]["t_end"] - T0 + 0.4
p.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=black@0.86:t=fill:enable='gte(t,{end:.2f})'")
p.append(
    f"drawtext=fontfile={B}:text='{landed} of {n} jumps landed':x=(w-tw)/2:y=h*0.40:fontsize=96:fontcolor=white:enable='gte(t,{end:.2f})'"
)
p.append(
    f"drawtext=fontfile={M}:text='{esc(sim)}':x=(w-tw)/2:y=h*0.40+130:fontsize=40:fontcolor=0x22d3ee:enable='gte(t,{end:.2f})'"
)
subprocess.run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-ss",
        str(T0),
        "-i",
        src,
        "-vf",
        ",".join(p),
        "-c:v",
        "libx264",
        "-crf",
        "21",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        out,
    ],
    check=True,
)
print(out, landed, n)
