"""Build Google Slides batchUpdate requests for the Parkourse deck (OLED black, Google Sans, results first).

    python docs/slides/deck.py <commit-sha> [--live live.json] [--notes ids.json]

Images are served from GitHub at <commit-sha>. Writes docs/slides/requests/ (gitignored):
  slides.json   {slideId: [requests]} that rebuild each of our slides in place. With --live
                ({slideId: [elementIds now on that slide]}) each list starts by deleting those
                elements, so only our own sl_ slides are touched.
  notes.json    speaker notes with time cues;  notes-requests.json  with --notes {slideId: notesShapeId}.
Also writes docs/slides/script.md.

Safety: every object this script creates or deletes has an id starting with "sl_". Slides made by
teammates (any other id) are never named in a request.
"""

import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EMU = 914400
SHA = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "main"
IMG = f"https://raw.githubusercontent.com/Priyansh4444/CS175-Parkourse/{SHA}/docs/slides/img/"
LOCAL = HERE / "img"
OUT = HERE / "requests"
VER = "r4"  # element-id generation; bump when rebuilding so new ids never clash with old ones


def arg(flag):
    return Path(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else None


# Theme tokens
BG, CARD, LINE = "000000", "0D0D0F", "26262C"
TEXT, MUTED, DIM = "F5F5F7", "A1A1AA", "6B6B73"
CYAN, VIOLET, GREEN, RED, AMBER = "22D3EE", "A78BFA", "34D399", "F87171", "FBBF24"
HEAD, BODY = "Google Sans", "Google Sans"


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
    def __init__(self, sid, bg="bg.png", create=False):
        assert sid.startswith("sl_")
        self.id, self.n, self.create, self.headline = sid, 0, create, ""
        self.r = []
        fill = {"stretchedPictureFill": {"contentUrl": IMG + bg}}
        self.r.append({"updatePageProperties": {"objectId": sid, "pageProperties": {"pageBackgroundFill": fill}, "fields": "pageBackgroundFill"}})

    def oid(self):
        self.n += 1
        return f"{self.id}_{VER}_{self.n}"

    def text(self, x, y, w, h, s, size=14, color=TEXT, font=BODY, bold=False, weight=None, align="START", runs=(),
             valign="TOP", spacing=None, space_below=None):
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
        for sub, rs in runs:
            i = s.index(sub)
            st, f = style(rs.get("size"), rs.get("color"), rs.get("font"), rs.get("bold"), rs.get("weight"))
            self.r.append({"updateTextStyle": {"objectId": o, "textRange": {"type": "FIXED_RANGE", "startIndex": i, "endIndex": i + len(sub)},
                                               "style": st, "fields": f}})
        return o

    def rect(self, x, y, w, h, fill=None, outline=LINE, weight=1, dash=None, alpha=None):
        """Sharp rectangle with a thin border (no big rounded cards)."""
        o = self.oid()
        self.r.append({"createShape": {"objectId": o, "shapeType": "RECTANGLE", "elementProperties": box(self.id, x, y, w, h)}})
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

    def image(self, name, x, y, w, h, outline=None):
        o = self.oid()
        self.r.append({"createImage": {"objectId": o, "url": IMG + name, "elementProperties": box(self.id, x, y, w, h)}})
        if outline:
            self.r.append({"updateImageProperties": {"objectId": o, "imageProperties": {"outline": {
                "outlineFill": {"solidFill": {"color": {"rgbColor": rgb(outline)}}}, "weight": {"magnitude": 1.5, "unit": "PT"}}},
                "fields": "outline"}})
        return o

    def chart(self, name, x, y, w, h):
        """Place a 200-dpi chart at its native size (drawn at slide scale), shrunk only if it must fit."""
        pw, ph = png_size(name)
        nw, nh = pw / 200, ph / 200
        k = min(1.0, w / nw, h / nh)
        iw, ih = nw * k, nh * k
        self.image(name, x + (w - iw) / 2, y + (h - ih) / 2, iw, ih)

    def head(self, kicker, title):
        assert len(title) <= 55, (self.id, len(title), title)
        self.headline = title
        if kicker:
            self.text(0.5, 0.3, 9.0, 0.28, kicker.upper(), 9.5, CYAN, BODY, True, 600)
        self.text(0.5, 0.52, 9.0, 0.55, title, 22, TEXT, HEAD, True)

    def tag(self, s):
        """One short source tag where it matters (simulator / live)."""
        self.text(0.5, 5.2, 9.0, 0.28, s, 9, DIM, BODY, valign="MIDDLE")

    def stat(self, x, y, w, num, label, color=TEXT, nsize=30, lsize=12, lh=0.6, gap=0.62):
        self.text(x, y, w, 0.62, num, nsize, color, HEAD, True)
        self.text(x, y + gap, w, lh, label, lsize, MUTED, BODY, spacing=110)


S = []
NOTES = {}


def new(sid, bg="bg.png", create=False):
    s = Slide(sid, bg, create)
    S.append(s)
    return s


# 1. Title -------------------------------------------------------------------
s = new("sl_01", bg="title.png")
s.headline = "Parkourse"
s.text(0.6, 1.45, 6.0, 0.3, "CS 175 · FINAL PROJECT", 11, CYAN, BODY, True, 600)
s.text(0.6, 1.75, 6.5, 1.0, "Parkourse", 60, TEXT, HEAD, True)
s.text(0.6, 2.75, 5.4, 0.9, "Teaching a bot Minecraft parkour with a Q-table", 22, TEXT, HEAD, False, 500, spacing=100)
s.text(0.6, 4.6, 6.0, 0.35, "[Team member names]", 13, MUTED, BODY)
NOTES["sl_01"] = [
    "Hi, we're Team Parkourse. We taught a bot to do Minecraft parkour: run, jump, land, repeat.",
    "Its brain is a Q-table, the plain lookup-table kind. We'll skip most of the how and just show you what it can do, and where it falls short.",
]

# 2. Task ---------------------------------------------------------------------
s = new("sl_02")
s.head("The task", "Land every jump in a row without falling")
s.image("live-60k.gif", 0.5, 1.35, 5.8, 3.2625, outline=LINE)
s.text(0.5, 4.66, 5.8, 0.3, "Live Minecraft server, sped up", 9, DIM, BODY)
facts = [("80 jumps", "on 3 maps, gaps up to 5 blocks"), ("+100 / −100", "for a landing / for a fall"),
         ("Score", "= jumps landed in a row")]
for i, (n, t) in enumerate(facts):
    y = 1.35 + i * 1.12
    s.text(6.75, y, 2.8, 0.55, n, 26, CYAN if i == 0 else TEXT, HEAD, True)
    s.text(6.75, y + 0.55, 2.8, 0.4, t, 12.5, MUTED, BODY)
NOTES["sl_02"] = [
    "Here's the task. Three maps, 80 jumps between them, with gaps up to five blocks.",
    "Landing a jump is plus 100, falling is minus 100. Our score is simple: how many jumps it lands in a row. One fall ends the streak, so one bad jump costs everything after it.",
    "This clip is an early version, so you'll see it miss.",
]

# 2b. Why plans (explainer visual) -------------------------------------------
s = new("sl_w1", create=True)
s.head("The idea", "Decide once per jump, not every two ticks")
s.chart("why-plans.png", 0.45, 1.3, 9.1, 3.75)
NOTES["sl_w1"] = ["[NEON]"]

# 3. Result: plans ------------------------------------------------------------
s = new("sl_06")
s.head("Result", "One choice per jump about doubled our streaks")
s.chart("plans-result.png", 0.4, 1.3, 6.15, 3.75)
s.rect(6.85, 1.55, 2.65, 2.9)
s.text(7.05, 1.7, 2.3, 0.28, "BEFORE: A BUTTON EVERY 2 TICKS", 8.5, MUTED, BODY, True, 600)
s.text(7.05, 2.02, 2.3, 0.55, "40/40 → 3/100", 21, TEXT, HEAD, True)
s.text(7.05, 2.62, 2.3, 1.7, "It memorised one path: perfect from its fixed start, 3 of 100 on Map 3 once the start moved 0.2 blocks.",
       11.5, MUTED, BODY, spacing=112)
s.tag("Simulator · streak = jumps landed in a row, % of the most possible · mean of 3 seeds")
NOTES["sl_06"] = [
    "Our first table pressed a button every two ticks. It memorised its path: perfect from its usual start, but move the start a fifth of a block and Map 3 drops to 3 out of 100.",
    "So we let it pick one whole jump plan per jump instead.",
    "Streaks roughly doubled, and that holds on Maps 2 and 3, which it never trained on. From standing, it lands 46 to 48 of the 52 test jumps, and no plan can land more than 49.",
]

# 4. Final run, live ----------------------------------------------------------
s = new("sl_08")
s.head("Final run", "Live, the simulator called every test-map miss")
for i, (m, res, sub) in enumerate((("1", "26 / 28", "validation · sim said 28"), ("2", "21 / 24", "test · same 3 misses as sim"),
                                   ("3", "23 / 28", "test · same 5 misses as sim"))):
    x = 0.5 + i * 3.05
    s.image(f"trees-live-map{m}.gif", x, 1.35, 2.9, 1.63, outline=LINE)
    s.text(x, 3.08, 2.9, 0.3, f"MAP {m}", 9.5, CYAN, BODY, True, 700)
    s.text(x, 3.36, 2.9, 0.6, res, 30, TEXT, HEAD, True)
    s.text(x, 3.98, 2.9, 0.5, sub, 11.5, MUTED, BODY)
s.tag("Live Minecraft server, 2× speed · trees (fitted Q), our strongest learner · after a miss it restarts on the next block")
NOTES["sl_08"] = [
    "And here it is live, on a real Minecraft server. It lands all 28 jumps of Map 1 in one run, no retries.",
    "Every jump is just one table lookup. Map 1 is our validation map, so think of this as a demo.",
    "The early table from the last clip missed exactly the jumps our simulator predicted, so we trust the simulator numbers.",
]

# 5. Learning curve -----------------------------------------------------------
s = new("sl_09")
s.head("Learning speed", "DQN learns 20–40× faster; the table stalls ~30 lower")
s.chart("learning-curve.png", 0.45, 1.3, 9.1, 3.75)
s.tag("Simulator · score on 150 generated courses never used for training (1,199 jumps) · mean of 2 seeds")
NOTES["sl_09"] = [
    "From here on we score on 150 made-up courses the agents never train on, about 1,200 jumps.",
    "We raced the table against DQN, a neural network. DQN hits 640 after about 50 thousand jumps; the table needs about a million.",
    "That's 20 to 40 times more practice, and then the table levels off about 30 points below. The network shares what it learns between similar jumps; each table row learns on its own.",
]

# 6. Ceiling ------------------------------------------------------------------
s = new("sl_10")
s.head("How close", "Best learner: at most ~80% of the best possible")
s.chart("ceiling.png", 0.45, 1.3, 9.1, 3.75)
s.tag("Simulator · best possible = search over every plan (a lower bound) · same 150 courses")
NOTES["sl_10"] = [
    "How good could anything get with our 150 plans? We searched every plan from every state and got at least 911.",
    "Our best learner is the trees, a fitted Q method, at 733. That's at most about 80 percent.",
    "Only the planners get close, and they cheat a bit: they test each plan in the simulator before jumping. Even a table trained to copy the planner only gets 676.",
]

# 7. Waterfall ----------------------------------------------------------------
s = new("sl_11")
s.head("Where misses go", "Of 466 misses, 223 can't be landed by any plan")
s.chart("waterfall.png", 0.45, 1.3, 9.1, 3.75)
s.tag("Simulator · same 150 courses · each miss classified by trying every plan from that state")
NOTES["sl_11"] = [
    "So where do the trees' 466 missed jumps go? 223 can't be landed by any of our plans, so those need new moves.",
    "For 65, the search ran out of time, so we just don't know.",
    "That leaves at least 178 that really are the learner's fault, and up to 243 if those unknowns turn out to be landable. So about half of what's missing isn't a learning problem at all.",
]

# 8. Table fill ---------------------------------------------------------------
s = new("sl_12")
s.head("Why the table stalls", "A perfect table would land 98.9%; only 13% got filled")
s.stat(0.5, 1.5, 3.6, "98.9%", "of landable jumps, if every cell held the right plan", CYAN, 44, 12.5, 0.6, 0.76)
s.stat(0.5, 3.05, 3.6, "13%", "of its 611k cells ever tried (80k)", RED, 44, 12.5, 0.6, 0.76)
s.chart("table-fill.png", 4.35, 1.3, 5.2, 3.75)
s.tag("Simulator · right: same 60k practice runs, mean of 2 seeds")
NOTES["sl_12"] = [
    "Why does the table stall? It's not the rows. If every cell held the right plan, it would land 98.9 percent.",
    "The problem is filling it: only 13 percent of its 611 thousand cells were ever tried.",
    "On the same practice data, trees that share between rows add 104, and raw inputs add 38 more. So the fix is more sharing, not finer rows.",
]

# 9. Transfer (placeholder) ---------------------------------------------------
s = new("sl_t1")
s.head("Transfer", "What carries over to new jump shapes")
s.rect(0.5, 1.35, 9.0, 3.6, outline="2E3B50", dash="DASH", weight=1.25)
s.text(0.5, 2.85, 9.0, 0.4, "RESULTS PENDING", 12, AMBER, BODY, True, 700, align="CENTER", valign="MIDDLE")
NOTES["sl_t1"] = [
    "This one's still running, so for now it's a placeholder.",
    "The question is transfer: when the table meets a jump shape it never practised, what still works and what doesn't? Think of it as a generalisation test for the table itself.",
    "We'll show which parts of what it learned carry over to new geometry, and where it breaks down. The chart and numbers go in once the runs finish.",
]

# 10. Learned lookahead -------------------------------------------------------
s = new("sl_t2")
s.head("Lookahead", "Learned lookahead helps a little; the simulator wins")
s.chart("lookahead.png", 0.45, 1.3, 9.1, 3.75)
s.tag("Simulator · 150 fresh courses, scored once · gaps under ~25 are within seed noise")
NOTES["sl_t2"] = [
    "Next we tried to learn the lookahead instead of simulating it. One model guesses if a plan lands, another guesses if the next jump is still possible from there.",
    "On fresh courses it beats the trees by 22, mostly from fewer set-up misses. That's about the size of our seed noise, so call it a little.",
    "It never calls the simulator while playing. The planners still win, because the simulator checks the exact state.",
]

# 11. Speed -------------------------------------------------------------------
s = new("sl_13")
s.head("Speed", "Every learner decides inside one 50 ms tick")
s.chart("speed.png", 0.4, 1.3, 6.25, 3.75)
s.rect(6.95, 1.55, 2.55, 2.6)
s.text(7.15, 1.7, 2.2, 0.55, "27 of 1,114", 22, TEXT, HEAD, True)
s.text(7.15, 2.3, 2.2, 1.7, "landable jumps lost if buttons were pressed every 2 ticks, so plans act every tick",
       11.5, MUTED, BODY, spacing=112)
s.tag("Simulator · wall clock per decision, one CPU thread")
NOTES["sl_13"] = [
    "Speed matters too, since a game tick is 50 milliseconds. Every learner decides well inside one tick, so they can play live with no lag.",
    "The planners usually do too, but their slowest decisions take over half a second.",
    "And once a plan is picked, it presses buttons every tick. Every two ticks would lose 27 of the 1,114 landable jumps.",
]

# 12. Hard courses ------------------------------------------------------------
s = new("sl_14")
s.head("Hard courses", "Courses from the table's worst jumps halve every run")
s.chart("hard-maps.png", 0.45, 1.45, 9.1, 3.5)
s.tag("Simulator · about 320 jumps per course set")
NOTES["sl_14"] = [
    "Because the table is readable, we can ask it which jumps are hard.",
    "We built courses out of its lowest-scoring jumps, and every learner's run dropped by about half.",
    "On those hard courses the table actually beats DQN, 39 to 35 percent. So the table's low scores point at jumps that are hard for everyone, not just for the table.",
]

# 12b. Reflection ---------------------------------------------------------------
s = new("sl_rf", create=True)
s.head("Reflection", "What we would tell ourselves at the start")
NOTES["sl_rf"] = ["[NEON]"]

# 13. Wrap-up -----------------------------------------------------------------
s = new("sl_15")
s.head("Wrap-up", "One plan per jump made the Q-table work")
tiles = [("~2×", "streaks on maps it never trained on", CYAN), ("28/28", "jumps of Map 1, live", GREEN),
         ("≤ 80%", "of the best possible, for our best learner", TEXT), ("13%", "of the table ever filled", RED)]
for i, (n, t, c) in enumerate(tiles):
    x = 0.5 + i * 2.29
    s.rect(x, 1.5, 2.13, 2.35)
    s.text(x + 0.2, 1.75, 1.8, 0.8, n, 36, c, HEAD, True)
    s.text(x + 0.2, 2.65, 1.75, 1.0, t, 12.5, MUTED, BODY, spacing=112)
s.text(0.5, 4.3, 9.0, 0.4, "Next: share between rows · add moves for the 223 jumps no plan lands · better learned lookahead",
       12, MUTED, BODY, runs=[("Next:", {"color": TEXT, "bold": True})])
NOTES["sl_15"] = [
    "To wrap up: one plan per jump roughly doubled streaks on unseen maps, and live it lands all of Map 1.",
    "Our best learner gets at most about 80 percent of the best possible, and the table's real problem is that only 13 percent of it ever gets filled.",
    "Next, we'd share between rows and add moves for the jumps no plan can land. Thanks for watching!",
]

# 14. Appendix ----------------------------------------------------------------
s = new("sl_16", create=True)
s.head("Appendix", "How we measured")
left = [
    ("Score.", " Jumps landed in a row from each course start, summed over 150 generated courses (1,199 jumps). Agents never train on them."),
    ("Fresh check.", " 150 new courses (1,200 jumps), scored once at the end. Used on the lookahead slide."),
    ("Maps.", " Map 1 (28 jumps) for validation; Maps 2 and 3 (24, 28) only for testing."),
    ("Reward.", " +100 landing, −100 fall, −1 per 0.1 s."),
]
right = [
    ("Plans.", " 150 per jump: 5 run-ups × 2 paces × 5 takeoff points × 3 air moves. Buttons pressed every tick."),
    ("Q-table.", " Step size 1 / visits; score = mean of the last 3 checks, 2 seeds."),
    ("Best possible.", " Search over every plan from every state. Some courses timed out, so it is a lower bound."),
    ("Where.", " Our simulator unless marked live; live runs on a real Minecraft server. Times on one CPU thread."),
]
for col, items in ((0, left), (1, right)):
    body = "\n".join(a + b for a, b in items)
    s.text(0.5 + col * 4.6, 1.4, 4.4, 3.6, body, 11.5, MUTED, BODY, spacing=115, space_below=10,
           runs=[(a, {"color": TEXT, "bold": True}) for a, _ in items])
NOTES["sl_16"] = ["Appendix, not narrated: how we measured, for questions."]

ORDER = ["sl_01", "sl_02", "sl_w1", "sl_06", "sl_08", "sl_09", "sl_10", "sl_11", "sl_12", "sl_t1", "sl_t2", "sl_13", "sl_14", "sl_rf", "sl_15",
         "sl_16"]
DROP = ["sl_03", "sl_04", "sl_05", "sl_07"]


# ---------------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    live = json.loads(arg("--live").read_text()) if arg("--live") else {}
    batches = {}
    for sl in S:
        req = []
        if sl.create:
            if sl.id not in live:
                req.append({"createSlide": {"objectId": sl.id, "slideLayoutReference": {"predefinedLayout": "BLANK"}}})
        for oid in live.get(sl.id, []):
            assert oid.startswith("sl_"), oid
            req.append({"deleteObject": {"objectId": oid}})
        batches[sl.id] = req + sl.r
    for k, v in batches.items():
        for r in v:
            (op, body), = r.items()
            oid = body.get("objectId") or body.get("elementProperties", {}).get("pageObjectId")
            assert oid is None or oid.startswith("sl_"), (k, r)
    (OUT / "slides.json").write_text(json.dumps(batches, separators=(",", ":"), ensure_ascii=False))

    # Speaker notes with time cues at ~140 spoken words per minute.
    wpm, t, total = 140, 0.0, 0
    md = ["# Parkourse: talk script", ""]
    notes = {}
    by_id = {sl.id: sl for sl in S}
    for sid in ORDER:
        sl, bl = by_id[sid], NOTES[sid]
        words = sum(len(b.split()) for b in bl)
        sec = int(round(t / 5) * 5)
        cue = f"[{sec // 60}:{sec % 60:02d}]"
        notes[sid] = {"cue": cue, "lines": bl, "words": words, "title": sl.headline}
        md += [f"## {cue} {sl.headline}", ""] + [f"- {b}" for b in bl] + [""]
        if sid != "sl_16":
            t += words / wpm * 60
            total += words
    md[1:1] = ["", f"{len(ORDER)} slides, {total} spoken words, about {t / 60:.1f} minutes at {wpm} words per minute. "
               "The appendix is not narrated."]
    (OUT / "notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1))
    (HERE / "script.md").write_text("\n".join(md) + "\n")
    print("slides", len(S), "words", total, "minutes", round(t / 60, 2))
    for sid in ORDER:
        print(f"  {sid}: {notes[sid]['words']:3d}  {by_id[sid].headline} ({len(by_id[sid].headline)})")

    if arg("--notes"):
        ids = json.loads(arg("--notes").read_text())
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
