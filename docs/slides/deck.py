"""Build Google Slides batchUpdate requests for the Parkourse deck (dark "X-class" theme).

    python docs/slides/deck.py <commit-sha>

Writes docs/slides/requests/<slide>.json and all.json (gitignored), notes.json with the
speaker notes, and docs/slides/script.md. Images are served from GitHub at <commit-sha>.
    python docs/slides/deck.py <commit-sha> --notes ids.json
also writes requests/notes-requests.json, given {slideId: speakerNotesObjectId}.
"""

import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EMU = 914400
SHA = sys.argv[1] if len(sys.argv) > 1 else "main"
IMG = f"https://raw.githubusercontent.com/Priyansh4444/CS175-Parkourse/{SHA}/docs/slides/img/"
LOCAL = HERE / "img"
OUT = HERE / "requests"

# Theme tokens
BG, CARD, LINE = "0B0F17", "121826", "1F2A3A"
TEXT, MUTED, DIM = "E6EDF3", "8B98A9", "5C6878"
CYAN, VIOLET, GREEN, RED, AMBER = "22D3EE", "A78BFA", "34D399", "F87171", "FBBF24"
HEAD, BODY = "Space Grotesk", "Inter"
TOTAL = 17


def rgb(h):
    return {k: round(int(h[i:i + 2], 16) / 255, 3) for k, i in (("red", 0), ("green", 2), ("blue", 4))}


def box(page, x, y, w, h):
    return {
        "pageObjectId": page,
        "size": {"width": {"magnitude": round(w * EMU), "unit": "EMU"}, "height": {"magnitude": round(h * EMU), "unit": "EMU"}},
        "transform": {"scaleX": 1, "scaleY": 1, "translateX": round(x * EMU), "translateY": round(y * EMU), "unit": "EMU"},
    }


def png_size(name):
    with open(LOCAL / name, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def style(size=None, color=None, font=None, bold=None, weight=None):
    st, fields = {}, []
    if size is not None:
        st["fontSize"] = {"magnitude": size, "unit": "PT"}
        fields.append("fontSize")
    if color is not None:
        st["foregroundColor"] = {"opaqueColor": {"rgbColor": rgb(color)}}
        fields.append("foregroundColor")
    if font is not None:
        st["weightedFontFamily"] = {"fontFamily": font, "weight": weight or (700 if bold else 400)}
        fields.append("weightedFontFamily")
    if bold is not None:
        st["bold"] = bold
        fields.append("bold")
    return st, ",".join(fields)


class Slide:
    def __init__(self, sid, num=None, bg=True):
        self.id, self.n, self.num = sid, 0, num
        self.r = [{"createSlide": {"objectId": sid, "slideLayoutReference": {"predefinedLayout": "BLANK"}}}]
        fill = {"stretchedPictureFill": {"contentUrl": IMG + "bg.png"}} if bg else {"solidFill": {"color": {"rgbColor": rgb(BG)}}}
        self.r.append({"updatePageProperties": {"objectId": sid, "pageProperties": {"pageBackgroundFill": fill}, "fields": "pageBackgroundFill"}})

    def oid(self):
        self.n += 1
        return f"{self.id}_{self.n}"

    def text(self, x, y, w, h, s, size=14, color=TEXT, font=BODY, bold=False, weight=None, align="START", runs=(),
             valign="TOP", spacing=None, space_below=None, bullets=False):
        """runs: (substring, {color, bold, size, font, weight}) applied after the base style."""
        o = self.oid()
        self.r.append({"createShape": {"objectId": o, "shapeType": "TEXT_BOX", "elementProperties": box(self.id, x, y, w, h)}})
        if valign != "TOP":
            self.r.append({"updateShapeProperties": {"objectId": o, "shapeProperties": {"contentAlignment": valign}, "fields": "contentAlignment"}})
        self.r.append({"insertText": {"objectId": o, "text": s}})
        st, f = style(size, color, font, bold, weight)
        self.r.append({"updateTextStyle": {"objectId": o, "textRange": {"type": "ALL"}, "style": st, "fields": f}})
        ps, pf = {"alignment": align}, ["alignment"]
        if spacing:
            ps["lineSpacing"] = spacing
            pf.append("lineSpacing")
        if space_below is not None:
            ps["spaceBelow"] = {"magnitude": space_below, "unit": "PT"}
            pf.append("spaceBelow")
        if pf != ["alignment"] or align != "START":
            self.r.append({"updateParagraphStyle": {"objectId": o, "textRange": {"type": "ALL"}, "style": ps, "fields": ",".join(pf)}})
        if bullets:
            self.r.append({"createParagraphBullets": {"objectId": o, "textRange": {"type": "ALL"}, "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE"}})
        for sub, rs in runs:
            i = s.index(sub)
            st, f = style(rs.get("size"), rs.get("color"), rs.get("font"), rs.get("bold"), rs.get("weight"))
            self.r.append({"updateTextStyle": {"objectId": o, "textRange": {"type": "FIXED_RANGE", "startIndex": i, "endIndex": i + len(sub)},
                                               "style": st, "fields": f}})
        return o

    def shape(self, x, y, w, h, fill=CARD, outline=LINE, shape="ROUND_RECTANGLE", alpha=None, weight=1, dash=None):
        o = self.oid()
        self.r.append({"createShape": {"objectId": o, "shapeType": shape, "elementProperties": box(self.id, x, y, w, h)}})
        sp = {}
        if fill:
            sf = {"color": {"rgbColor": rgb(fill)}}
            if alpha is not None:
                sf["alpha"] = alpha
            sp["shapeBackgroundFill"] = {"solidFill": sf}
        else:
            sp["shapeBackgroundFill"] = {"propertyState": "NOT_RENDERED"}
        if outline:
            sp["outline"] = {"outlineFill": {"solidFill": {"color": {"rgbColor": rgb(outline)}}}, "weight": {"magnitude": weight, "unit": "PT"}}
            if dash:
                sp["outline"]["dashStyle"] = dash
        else:
            sp["outline"] = {"propertyState": "NOT_RENDERED"}
        self.r.append({"updateShapeProperties": {"objectId": o, "shapeProperties": sp, "fields": ",".join(sp)}})
        return o

    card = shape

    def image(self, name, x, y, w, h, outline=None):
        o = self.oid()
        self.r.append({"createImage": {"objectId": o, "url": IMG + name, "elementProperties": box(self.id, x, y, w, h)}})
        if outline:
            self.r.append({"updateImageProperties": {"objectId": o, "imageProperties": {"outline": {
                "outlineFill": {"solidFill": {"color": {"rgbColor": rgb(outline)}}}, "weight": {"magnitude": 2, "unit": "PT"}}},
                "fields": "outline"}})
        return o

    def chart(self, name, x, y, w, h, card=True, pad=0.12):
        """Fit a 200-dpi chart into a card, centred, never upscaled past its native size."""
        if card:
            self.card(x, y, w, h)
        pw, ph = png_size(name)
        nw, nh = pw / 200, ph / 200
        k = min(1.0, (w - 2 * pad) / nw, (h - 2 * pad) / nh)
        iw, ih = nw * k, nh * k
        self.image(name, x + (w - iw) / 2, y + (h - ih) / 2, iw, ih)

    def arrow(self, x1, y1, x2, y2, color=MUTED, weight=1.75):
        o = self.oid()
        w, h = abs(x2 - x1) or 0.0001, abs(y2 - y1) or 0.0001
        el = box(self.id, min(x1, x2), min(y1, y2), w, h)
        if x2 < x1:
            el["transform"]["scaleX"] = -1
            el["transform"]["translateX"] = round(max(x1, x2) * EMU)
        if y2 < y1:
            el["transform"]["scaleY"] = -1
            el["transform"]["translateY"] = round(max(y1, y2) * EMU)
        self.r.append({"createLine": {"objectId": o, "category": "STRAIGHT", "elementProperties": el}})
        self.r.append({"updateLineProperties": {"objectId": o, "lineProperties": {"lineFill": {"solidFill": {"color": {"rgbColor": rgb(color)}}},
                       "weight": {"magnitude": weight, "unit": "PT"}, "endArrow": "FILL_ARROW"}, "fields": "lineFill,weight,endArrow"}})

    def head(self, kicker, title):
        self.text(0.5, 0.3, 9.0, 0.3, kicker.upper(), 10.5, CYAN, BODY, True, 600)
        self.text(0.5, 0.56, 9.0, 0.92, title, 24, TEXT, HEAD, True, spacing=95)

    def foot(self, s):
        self.text(0.5, 5.18, 8.3, 0.3, s, 9.5, MUTED, BODY, valign="MIDDLE")
        if self.num:
            self.text(8.8, 5.18, 0.7, 0.3, f"{self.num:02d} / {TOTAL}", 9.5, DIM, BODY, align="END", valign="MIDDLE")

    def look(self, x, y, w, h, s, size=13, label="Look here:"):
        """Amber call-out card: the one non-obvious takeaway on the slide."""
        self.card(x, y, w, h, fill=AMBER, outline=AMBER, alpha=0.08)
        self.text(x + 0.18, y, w - 0.36, h, f"{label} {s}", size, TEXT, BODY, valign="MIDDLE",
                  runs=[(label, {"color": AMBER, "bold": True, "font": BODY, "weight": 700})])

    def stat(self, x, y, w, num, label, color=CYAN, nsize=30, lsize=12, lh=0.6):
        self.text(x, y, w, 0.6, num, nsize, color, HEAD, True)
        self.text(x, y + 0.62, w, lh, label, lsize, MUTED, BODY)


S = []
NOTES = {}


def new(sid, num=None, bg=True):
    s = Slide(sid, num, bg)
    S.append(s)
    return s


# 1. Title -------------------------------------------------------------------
s = new("sl_01", bg=False)
s.image("live-final.png", 0, 0, 10, 5.625)
s.shape(0, 0, 10, 5.625, fill=BG, outline=None, shape="RECTANGLE", alpha=0.9)
s.text(0.6, 0.85, 8.8, 0.32, "CS 175 · REINFORCEMENT LEARNING · FINAL PROJECT", 11, CYAN, BODY, True, 600)
s.text(0.6, 1.15, 8.8, 1.0, "Parkourse", 60, TEXT, HEAD, True)
s.text(0.6, 2.15, 8.8, 0.6, "Teaching a bot Minecraft parkour with a Q-table", 26, TEXT, HEAD, False, 500)
s.text(0.6, 2.78, 8.4, 0.6, "What failed first, what fixed it, how close it gets to the best possible,\nand what the table learns about which jumps are hard",
       13.5, MUTED, BODY, spacing=115)
for i, (n, t, c) in enumerate([("28 / 28", "jumps of Map 1 landed\nlive in one run", GREEN), ("150", "jump plans the\ntable chooses from", CYAN),
                               ("1,199", "held-out jumps in\nour yardstick", VIOLET)]):
    x = 0.6 + i * 2.75
    s.card(x, 3.65, 2.55, 1.05, alpha=0.85)
    s.text(x + 0.18, 3.7, 2.2, 0.5, n, 24, c, HEAD, True)
    s.text(x + 0.18, 4.17, 2.25, 0.5, t, 10.5, MUTED, BODY, spacing=105)
s.text(0.6, 4.92, 8.8, 0.32, "[Team member names]", 12, MUTED, BODY)
NOTES["sl_01"] = [
    "Hi, we're Team Parkourse. We taught a bot to do Minecraft parkour: sprinting and jumping from block to block without falling off.",
    "Its brain is a Q-table, a big lookup table that scores every choice in every situation. That's the method from lecture 7.",
    "We'll show what failed first, what fixed it, how close we get to the best possible, and what the table learns.",
]

# 2. Task ---------------------------------------------------------------------
s = new("sl_02", 2)
s.head("The problem · a Markov decision process (lectures 1–2)", "The task: land jumps of up to 4 blocks across three Minecraft courses without falling")
cards = [
    ("STATE", "The next block", "Gap, rise and sideways offset to the landing block, our speed, on ground or not", CYAN),
    ("ACTIONS", "Seven buttons", "Idle, walk, run, walk-jump, run-jump, back, sneak; one press every 2 ticks (0.1 s)", VIOLET),
    ("REWARD", "+100 land, −100 fall", "The only real signal comes at the end of a jump: a sparse reward", GREEN),
]
for i, (k, h, b, c) in enumerate(cards):
    x = 0.5 + i * 3.05
    s.card(x, 1.62, 2.9, 1.95)
    s.text(x + 0.18, 1.72, 2.55, 0.3, k, 10.5, c, BODY, True, 600)
    s.text(x + 0.18, 2.0, 2.6, 0.45, h, 18, TEXT, HEAD, True)
    s.text(x + 0.18, 2.48, 2.6, 1.0, b, 12, MUTED, BODY, spacing=110)
for i, (n, t) in enumerate([("28 · 24 · 28", "jumps on Maps 1, 2 and 3"), ("¼ block", "of takeoff error makes a long jump fall short"),
                            ("1,199", "jumps in our held-out yardstick: 150 made-up courses")]):
    s.stat(0.5 + i * 3.05 + 0.05, 3.8, 2.85, n, t, CYAN, 28, 12, 0.55)
s.foot("Map 1 = validation, Maps 2–3 = test. Yardstick: 150 generated courses the learners never train on (seed 999).")
NOTES["sl_02"] = [
    "We set it up as a Markov decision process, the framework from the first lectures. The state is what the bot knows about the next block: how far, how high, how far sideways, plus its own speed.",
    "It has seven buttons, like walk, run and run-jump, and presses one every two game ticks, a tenth of a second.",
    "Reward is plus 100 for landing and minus 100 for falling, so it only hears back at the end of each jump.",
    "Timing is tight: a quarter block of takeoff error is enough to make a long jump fall short.",
]

# 3. Attempt 1 ---------------------------------------------------------------
s = new("sl_03", 3)
s.head("Attempt 1 · Q-learning with epsilon-greedy exploration (lecture 7)", "A Q-table that pressed buttons memorised one path instead of learning to jump")
nums = [
    ("0.05%", "of random runs land Map 3's first jump, so ε-greedy almost never sees +100", MUTED),
    ("40 / 40", "landings once random buttons were held 1–4 steps and successes replayed backward", GREEN),
    ("3 / 100", "landings on Map 3 when the start moved up to 0.2 blocks", RED),
]
for i, (n, t, c) in enumerate(nums):
    x = 0.5 + i * 3.1
    s.text(x, 1.65, 2.8, 0.85, n, 44, c, HEAD, True)
    s.text(x, 2.55, 2.65, 1.0, t, 13, MUTED, BODY, spacing=110)
s.arrow(2.75, 2.08, 3.35, 2.08, DIM)
s.arrow(6.0, 2.08, 6.5, 2.08, DIM)
s.look(0.5, 3.85, 9.0, 0.95, "the same table that never misses at home falls apart when the start moves up to a fifth of a block. "
       "It memorised a path, not a skill: overfitting.", 14)
s.foot("Simulator, button-press Q-table (before jump plans). Start moved up to 0.2 blocks: Maps 1 / 2 / 3 landed 40 / 5 / 3 of 100.")
NOTES["sl_03"] = [
    "Our first try was plain Q-learning with epsilon-greedy: mostly press the best-known button, sometimes a random one.",
    "Random pressing almost never lands. Only 0.05 percent of random runs clear Map 3's first jump, so the table rarely sees a reward. That's the exploration problem.",
    "Holding random buttons for 1 to 4 steps and replaying successes backward got it to 40 out of 40. At home, it looked perfect.",
    "But move the start by up to a fifth of a block and Map 3 lands only 3 out of 100; Map 2 lands 5. It memorised a path. That's overfitting.",
]

# 4. Diagnosis ---------------------------------------------------------------
s = new("sl_04", 4)
s.head("Diagnosis · credit assignment (lecture 8)", "Twenty button presses shared one reward, so the table could not tell which press failed")
s.text(0.5, 1.62, 2.1, 0.5, "Buttons every\n2 ticks", 13, TEXT, BODY, True, 600, spacing=100)
for i in range(20):
    s.shape(2.6 + i * 0.25, 1.7, 0.19, 0.34, fill=RED if i == 19 else "334155", outline=None)
s.arrow(7.65, 1.87, 8.1, 1.87, DIM)
s.text(8.15, 1.6, 1.35, 0.55, "−100", 22, RED, HEAD, True, valign="MIDDLE")
s.text(2.6, 2.1, 5.2, 0.35, "Which press caused the fall? All 20 share the blame.", 12, MUTED, BODY)
s.text(0.5, 2.68, 2.1, 0.5, "One plan\nper jump", 13, CYAN, BODY, True, 600, spacing=100)
s.shape(2.6, 2.7, 4.94, 0.4, fill=CYAN, outline=None)
s.text(2.6, 2.7, 4.94, 0.4, "back up 0.8 · sprint · jump at the edge · brake in air", 11.5, BG, BODY, True, 600, align="CENTER", valign="MIDDLE")
s.arrow(7.65, 2.9, 8.1, 2.9, DIM)
s.text(8.15, 2.62, 1.35, 0.55, "+100", 22, GREEN, HEAD, True, valign="MIDDLE")
s.text(2.6, 3.16, 5.2, 0.35, "The reward lands on the one choice that caused it.", 12, MUTED, BODY)
for i, (a, b) in enumerate([("Same row, different jump:", " \"0.75 blocks from the edge, slow\" comes before both a 2-block and a 4-block gap."),
                            ("Too coarse to time:", " a 2-tick step can skip the last moment a long jump must take off.")]):
    x = 0.5 + i * 4.6
    s.card(x, 3.85, 4.4, 1.0)
    s.text(x + 0.18, 3.85, 4.05, 1.0, a + b, 12.5, MUTED, BODY, valign="MIDDLE", spacing=110, runs=[(a, {"color": TEXT, "bold": True})])
s.foot("Illustration of one jump; the plan shown is one of our 150. One step = 2 game ticks = 0.1 s.")
NOTES["sl_04"] = [
    "Why did it fail? Credit assignment, from lecture 8. One jump is about twenty button presses, and they all share a single reward at the end.",
    "When the bot falls, the table can't tell which press was the mistake, so all twenty get blamed.",
    "Two more problems: the same table row comes before both short and long gaps, and a two-tick step can skip the last moment to take off.",
    "In short, each decision was too small for the reward to reach it.",
]

# 5. Plans -------------------------------------------------------------------
s = new("sl_05", 5)
s.head("The fix · options, a.k.a. temporal abstraction", "A jump plan bundles run-up, takeoff and air control into one choice per jump")
parts = [("RUN-UP", "5", "keep speed, or stop and back up 0 / 0.8 / 1.6 / max blocks"), ("PACE", "2", "sprint or walk"),
         ("TAKEOFF", "5", "jump at once, or 0.5 / 0 / −0.25 / −0.5 blocks from the edge"), ("IN THE AIR", "3", "keep going, let go, or brake over the block")]
for i, (k, n, t) in enumerate(parts):
    x = 0.5 + i * 1.95
    s.card(x, 1.62, 1.68, 2.3)
    s.text(x + 0.14, 1.72, 1.45, 0.3, k, 10, CYAN, BODY, True, 600)
    s.text(x + 0.14, 1.98, 1.45, 0.7, n, 36, TEXT, HEAD, True)
    s.text(x + 0.14, 2.72, 1.45, 1.15, t, 11, MUTED, BODY, spacing=108)
    s.text(x + 1.66, 2.45, 0.3, 0.5, "×" if i < 3 else "=", 20, DIM, HEAD, True, align="CENTER")
s.text(8.3, 1.9, 1.3, 0.8, "150", 40, CYAN, HEAD, True)
s.text(8.3, 2.7, 1.3, 0.4, "plans", 15, CYAN, BODY, True, 600)
s.look(0.5, 4.17, 9.0, 0.8, "plans only use what the bot measures. Which plan suits which jump is still learned by Q-learning: "
       "one row per takeoff situation, one score per plan.", 12.5)
s.foot("5 × 2 × 5 × 3 = 150 fixed plans. Each plan runs one jump from takeoff to landing; the table picks one per jump.")
NOTES["sl_05"] = [
    "So we changed what one choice means. Instead of a button, the agent picks a whole jump plan. In lecture terms these are options, or temporal abstraction: one decision that lasts many steps.",
    "A plan has four parts: the run-up, walk or sprint, where to take off, and what to do in the air. Five times two times five times three is 150 plans.",
    "Q-learning still learns which plan fits which jump: one row per takeoff situation, and one score for each of the 150 plans.",
]

# 6. Plans result ------------------------------------------------------------
s = new("sl_06", 6)
s.head("Result · simulator, 3 seeds, maps never trained on", "Choosing one plan per jump doubled our streaks on maps the agent never saw")
s.chart("plans-result.png", 0.5, 1.6, 5.75, 3.4)
s.card(6.45, 1.6, 3.05, 1.6)
s.stat(6.63, 1.68, 2.75, "46–48 of 52", "test jumps landed from standing, up from 31–43. No plan can land more than 49.", CYAN, 24, 11.5, 0.75)
s.card(6.45, 3.4, 3.05, 1.6)
s.stat(6.63, 3.48, 2.75, "7 min", "of training per seed (60k plan runs), down from 55 min (600k button runs)", CYAN, 24, 11.5, 0.75)
s.foot("Streak = jumps landed in a row from every start on the map, as a share of the most possible. Mean of seeds 17, 43, 71. Times: 60k plan runs vs 600k button runs.")
NOTES["sl_06"] = [
    "It worked. These bars are streaks: jumps landed in a row from every start, as a share of the most possible. Grey is the old button table, cyan is plans.",
    "Map 1 went from 39 to 82 percent, and the two test maps it never trained on roughly doubled as well, so this isn't memorising.",
    "From standing it lands 46 to 48 of 52 test jumps, and no plan at all can land more than 49. Training dropped from 55 minutes to 7, partly because it needed 60 thousand plan runs instead of 600 thousand button runs.",
]

# 7. Yardstick ---------------------------------------------------------------
s = new("sl_07", 7)
s.head("Fixing our yardstick · bias and variance", "Map 1 scores swung by 100+ between checks, so we moved to 150 held-out courses")
s.chart("spiky.png", 0.5, 1.55, 9.0, 2.95)
for i, (a, b) in enumerate([("1", "Judge on 1,199 jumps, not 28"), ("2", "Step size 1 / visits, not 0.1"), ("3", "Report the mean of the last 3 checks")]):
    x = 0.5 + i * 3.05
    s.card(x, 4.62, 2.9, 0.45)
    s.text(x + 0.12, 4.62, 0.4, 0.45, a, 14, CYAN, HEAD, True, valign="MIDDLE")
    s.text(x + 0.45, 4.62, 2.4, 0.45, b, 11.5, TEXT, BODY, True, 600, valign="MIDDLE")
s.foot("Left: plan table seed 17, Map 1 checked every 2,000 runs. Right: parallel training, held-out courses (seed 999) every ~280k jumps.")
NOTES["sl_07"] = [
    "Then we found our yardstick was the problem. Map 1 has only 28 jumps, so its score swung by over 100 between checks, and we kept lucky peaks. That's variance.",
    "Three fixes: score on 1,199 jumps from 150 generated courses it never trains on; set the step size to one over the visit count, so each cell averages every try; and report the mean of the last three checks.",
    "On the right you can see the result: the new step size gives a much steadier curve.",
]

# 8. Live --------------------------------------------------------------------
s = new("sl_08", 8)
s.head("Live · real Minecraft server, no neural network", "On a real server the table lands all 28 jumps of Map 1 in one run")
s.image("live-final.gif", 0.5, 1.6, 4.4, 2.475, outline=GREEN)
s.image("live-60k.gif", 5.1, 1.6, 4.4, 2.475, outline=RED)
s.text(0.5, 4.17, 4.4, 0.38, "28 of 28 · table after 1.2M practice runs", 14, GREEN, BODY, True, 600)
s.text(0.5, 4.52, 4.4, 0.5, "No resets, no retries. Every jump is one table lookup.", 11.5, MUTED, BODY)
s.text(5.1, 4.17, 4.4, 0.38, "Misses jumps 4 and 19 · after 60k runs", 14, RED, BODY, True, 600)
s.text(5.1, 4.52, 4.4, 0.55, "The simulator predicted exactly these two misses, which is why we trust its numbers.", 11.5, MUTED, BODY)
s.foot("Live server, played at 4× speed. Map 1 is our validation map, so this is a demo, not a test score.")
NOTES["sl_08"] = [
    "Here it is on a real Minecraft server, sped up four times. No neural network: every jump is one table lookup.",
    "On the left, after 1.2 million practice runs, it lands all 28 jumps of Map 1 in one go.",
    "On the right, an early table after 60 thousand runs misses jumps 4 and 19, exactly the two our simulator predicted. That's why we trust the simulator numbers.",
    "Map 1 is our validation map, so treat this as a demo, not a test score.",
]

# 9. Learning curve ----------------------------------------------------------
s = new("sl_09", 9)
s.head("Table vs DQN · function approximation (lectures 9–10)", "DQN needs 20–40× fewer jumps; the table catches up, then levels off 30–50 below")
s.chart("learning-curve.png", 0.5, 1.55, 9.0, 3.5)
s.foot("Simulator, 150 held-out courses (seed 999). Q-table: step size 1/visits, 14 workers merged each round. Both: mean of 2 seeds, no checkpoint picking.")
NOTES["sl_09"] = [
    "Next we raced the table against DQN, a deep Q-network: a neural network that estimates the same scores, from lectures 9 and 10.",
    "The height is the chain score: jumps landed in a row across the 150 held-out courses, out of 1,199. DQN passes 640 after 50 thousand jumps. The table needs about a million, twenty to forty times more, then levels off 30 to 50 points below.",
    "Why? The network shares what it learns between similar jumps, while each table row has to learn alone, from its own tries.",
]

# 10. Ceiling ----------------------------------------------------------------
s = new("sl_10", 10)
s.head("How good can it get? · search ceiling", "Our best learner reaches 82% of the best the 150 plans allow; only planners get there")
s.chart("ceiling.png", 0.5, 1.55, 9.0, 3.5)
s.foot("Search = try every plan from every state on the 150 held-out courses (seed 999). Planners call the simulator while playing; learners do not.")
NOTES["sl_10"] = [
    "How good could any agent be with these 150 plans? We searched every plan from every state, which takes minutes per course, and got at least 911.",
    "Our best learner, PPO, a policy-gradient method, reaches 748: 82 percent of that. Our Q-table is at 638.",
    "Only the planners come close, at 821 and 907, because they test plans in the simulator before each jump. Learners have to guess from experience, so the gap between 748 and 911 is the price of not looking ahead.",
]

# 11. Waterfall --------------------------------------------------------------
s = new("sl_11", 11)
s.head("Error analysis · where the 451 missed jumps go", "About half the missed jumps are impossible with these plans; only 1 in 3 is the learner's fault")
s.chart("waterfall.png", 0.5, 1.55, 9.0, 3.05)
s.text(0.5, 4.66, 9.0, 0.4, "Learner mistakes = picked a plan that misses when one would land (choice), or landed where the next jump is impossible (set-up).",
       11, MUTED, BODY, valign="MIDDLE", runs=[("Learner mistakes", {"color": RED, "bold": True})])
s.foot("Simulator, 150 held-out courses (seed 999). Each missing jump is classified by searching every plan from that state.")
NOTES["sl_11"] = [
    "So where do the missing jumps go? This is our error analysis. Start from all 1,199 and take away each kind of miss.",
    "223 can't be landed by any plan, so they need new moves. For 65 more, the search ran out of time, so we don't know.",
    "That leaves 163 real learner mistakes: picking a plan that misses when another would land, or landing somewhere that makes the next jump impossible.",
    "So about half the misses are impossible with these plans, and only about one in three is the learner's fault. Better learning alone can win back at most 163.",
]

# 12. Full table -------------------------------------------------------------
s = new("sl_12", 12)
s.head("Testing our hypothesis · state abstraction", "A perfectly filled table would land 98.9% of landable jumps; filling it is the problem")
s.card(0.5, 1.6, 3.8, 3.4)
s.text(0.7, 1.72, 3.5, 1.0, "98.9%", 54, CYAN, HEAD, True)
s.text(0.7, 2.75, 3.4, 1.0, "of the 1,590 landable states a perfect table with our rows would land. Merging states into rows costs only 18.",
       12.5, MUTED, BODY, spacing=110)
s.text(0.7, 3.95, 3.4, 0.9, "DQN wins by sharing between rows, not by reading continuous inputs.", 13, AMBER, BODY, True, 600, spacing=105)
stats = [("611k", "cells (row × plan) to fill", TEXT), ("80k", "ever tried even once", RED), ("+105", "when trees share what nearby rows learned", GREEN),
         ("+40", "more from raw numbers instead of rows", MUTED)]
for i, (n, t, c) in enumerate(stats):
    y = 1.6 + i * 0.87
    s.card(4.5, y, 5.0, 0.75)
    s.text(4.68, y, 1.4, 0.75, n, 24, c, HEAD, True, valign="MIDDLE")
    s.text(6.1, y, 3.3, 0.75, t, 12.5, TEXT, BODY, valign="MIDDLE")
s.foot("Simulator. 1,706 states along the table's and the planner's runs; for each, every plan was tried.")
NOTES["sl_12"] = [
    "We tested why the table falls short. If every cell held the right answer, our rows would land 98.9 percent of landable states.",
    "Grouping similar states into one row costs only 18 of those. The problem is filling it: 611 thousand cells, and only 80 thousand were ever tried even once.",
    "Trees that share what nearby rows learned add 105, and raw numbers add 40 more. So DQN wins by sharing between rows, and the fix for the table is more sharing, not finer rows.",
]

# 13–14. Placeholders ---------------------------------------------------------
for sid, num, kick, title, what in (
    ("sl_t1", 13, "Generalisation · what transfers", "What the table learns vs what transfers to new geometry",
     "Which table knowledge carries over to jump shapes it never trained on, and which does not."),
    ("sl_t2", 14, "Planning · one-jump lookahead", "Learning to look one jump ahead",
     "A learner that looks one jump ahead, compared with the table and the planners."),
):
    s = new(sid, num)
    s.head(kick, title)
    s.card(0.5, 1.6, 9.0, 3.4, outline="2E3B50", dash="DASH", weight=1.25)
    s.shape(3.9, 2.45, 2.2, 0.44, fill=AMBER, outline=AMBER, alpha=0.12)
    s.text(3.9, 2.45, 2.2, 0.44, "RESULTS PENDING", 11.5, AMBER, BODY, True, 700, align="CENTER", valign="MIDDLE")
    s.text(1.5, 3.05, 7.0, 0.8, what, 14, MUTED, BODY, align="CENTER", spacing=110)
    s.foot("Placeholder: results pending. Chart, headline and method note to be added.")
NOTES["sl_t1"] = ["Results pending. This slide will show what the table learns, and which parts of it carry over to new jump shapes."]
NOTES["sl_t2"] = ["Results pending. This slide will show a learner that looks one jump ahead, the way the planners do."]

# 15. Speed + 2 ticks --------------------------------------------------------
s = new("sl_13", 15)
s.head("Speed vs accuracy · action timing", "Every learner decides within one tick; pressing buttons every 2 ticks costs 27 hard jumps")
s.chart("speed.png", 0.5, 1.55, 5.85, 3.5)
s.chart("two-ticks.png", 6.5, 1.55, 3.0, 3.5)
s.foot("Left: median per decision, one CPU thread; planners' slowest 5% take 0.6 s and 1.3 s. Right: standing jumps some plan lands, by press timing.")
NOTES["sl_13"] = [
    "Two checks on timing. Left: each dot is a method; higher scores better, further left decides faster. Every learner decides within one game tick, 50 milliseconds; the slowest, the trees, take 25. The planners are usually fast too, but their slowest decisions take over half a second.",
    "Right: once a plan is picked, pressing buttons only every two ticks loses 27 jumps, all hard shapes like a flat 4-block gap that need the very last takeoff tick.",
    "So: decide once per jump, but press buttons every tick. Minecraft agents like VPT also act every tick.",
]

# 16. Interpretability -------------------------------------------------------
s = new("sl_14", 16)
s.head("Interpretability · reading the table", "The table's scores reveal hard jumps; courses built from them cut every learner by 46–61%")
s.chart("tries.png", 0.5, 1.55, 4.4, 3.5)
s.chart("hard-maps.png", 5.1, 1.55, 4.4, 3.5)
s.foot("Simulator. The favourite plan lands on 36 of 37 jump types. Spearman 0.69 between table score and working plans (DQN's value: 0.61).")
NOTES["sl_14"] = [
    "Because a table is a lookup, we can read it: every number is one jump type and one plan. Its favourite plan lands on 36 of 37 jump types.",
    "Left: each dot is a jump type, and lower means the table found a working plan sooner. Hard jumps have few working plans. A flat 4-block gap has only 9 of 150, so the table needs about 60 tries to find one.",
    "Right: we built courses from the jumps the table scores lowest. They cut every learner's run by 46 to 61 percent, DQN included.",
]

# 17. Wrap-up ----------------------------------------------------------------
s = new("sl_15", 17)
s.head("Wrap-up", "What we learned, and what's next")
learned = ("Choosing one plan per jump fixed credit assignment and doubled streaks on unseen maps\n"
           "Judge on many held-out jumps; one small map rewards lucky peaks\n"
           "The table's rows are good enough (98.9%); filling them is the bottleneck\n"
           "A table is readable: its scores find the hardest jumps")
nxt = ("Share what nearby rows learn, so the table fills faster\n"
       "Learn to look one jump ahead, like the planners\n"
       "Add moves for the 223 jumps no plan can land\n"
       "Press buttons every tick inside each plan")
for i, (lab, body, c) in enumerate([("WHAT WE LEARNED", learned, CYAN), ("WHAT'S NEXT", nxt, VIOLET)]):
    x = 0.5 + i * 4.6
    s.card(x, 1.6, 4.4, 3.4)
    s.text(x + 0.2, 1.72, 4.0, 0.32, lab, 11, c, BODY, True, 700)
    s.text(x + 0.12, 2.1, 4.15, 2.8, body, 12.5, TEXT, BODY, spacing=108, space_below=9, bullets=True)
s.foot("All results from the simulator unless marked live. Held-out = 150 generated courses the learners never train on.")
NOTES["sl_15"] = [
    "What we learned: choosing the right unit of action mattered most. One plan per jump fixed credit assignment and doubled our streaks on unseen maps.",
    "Measure on many held-out jumps, or you end up keeping lucky peaks and fooling yourself.",
    "The table's rows are good enough. Filling them is the slow part, which is why sharing between rows wins.",
    "Next: share between rows, learn to look one jump ahead, and add moves for the 223 jumps no plan can land. Thanks for watching!",
]


# ---------------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    batches = {s.id: s.r for s in S}
    json.dump(batches, open(OUT / "all.json", "w"), separators=(",", ":"), ensure_ascii=False)
    for k, v in batches.items():
        (OUT / f"{k}.json").write_text(json.dumps(v, separators=(",", ":"), ensure_ascii=False))

    # Speaker notes with time cues at ~140 spoken words per minute.
    wpm, t, total = 140, 0.0, 0
    md = ["# Parkourse: talk script", ""]
    notes = {}
    for s in S:
        bl = NOTES[s.id]
        words = sum(len(b.split()) for b in bl)
        sec = int(round(t / 5) * 5)
        cue = f"[{sec // 60}:{sec % 60:02d}]"
        title = "Parkourse" if s.id == "sl_01" else next(
            r["insertText"]["text"] for r in s.r if "insertText" in r and r["insertText"]["objectId"] == f"{s.id}_2")
        notes[s.id] = {"cue": cue, "lines": bl, "words": words, "title": title}
        md += [f"## {cue} {title}", ""] + [f"- {b}" for b in bl] + [""]
        t += words / wpm * 60
        total += words
    md[1:1] = ["", f"{len(S)} slides, {total} spoken words, about {t / 60:.1f} minutes at {wpm} words per minute."]
    (OUT / "notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1))
    (HERE / "script.md").write_text("\n".join(md) + "\n")
    print("slides", len(S), "words", total, "minutes", round(t / 60, 2))

    if "--notes" in sys.argv:
        ids = json.loads(Path(sys.argv[sys.argv.index("--notes") + 1]).read_text())
        req = []
        for sid, nid in ids.items():
            n = notes[sid]
            body = "\n".join(n["lines"])
            txt = f"{n['cue']} {n['title']}\n{body}"
            head = len(n["cue"]) + 1 + len(n["title"]) + 1
            req.append({"insertText": {"objectId": nid, "text": txt}})
            req.append({"updateTextStyle": {"objectId": nid, "textRange": {"type": "FIXED_RANGE", "startIndex": 0, "endIndex": head - 1},
                                            "style": {"bold": True}, "fields": "bold"}})
            req.append({"createParagraphBullets": {"objectId": nid, "textRange": {"type": "FIXED_RANGE", "startIndex": head, "endIndex": len(txt)},
                                                   "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE"}})
        (OUT / "notes-requests.json").write_text(json.dumps(req, separators=(",", ":"), ensure_ascii=False))
        print("notes requests", len(req))


if __name__ == "__main__":
    main()
