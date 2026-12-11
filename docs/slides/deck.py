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
VER = "r13"  # element-id generation; bump when rebuilding so new ids never clash with old ones


def arg(flag):
    return Path(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else None


# Theme tokens
BG, CARD, LINE = "000000", "0D0D0F", "26262C"
TEXT, MUTED, DIM = "F5F5F7", "A1A1AA", "6B6B73"
CYAN, VIOLET, GREEN, RED, AMBER, PINK = (
    "22D3EE",
    "A78BFA",
    "34D399",
    "F87171",
    "FBBF24",
    "F06292",
)
HEAD, BODY = "Google Sans", "Google Sans"


def rgb(h):
    return {
        k: round(int(h[i : i + 2], 16) / 255, 3)
        for k, i in (("red", 0), ("green", 2), ("blue", 4))
    }


def box(page, x, y, w, h):
    return {
        "pageObjectId": page,
        "size": {
            "width": {"magnitude": round(w * EMU), "unit": "EMU"},
            "height": {"magnitude": round(h * EMU), "unit": "EMU"},
        },
        "transform": {
            "scaleX": 1,
            "scaleY": 1,
            "translateX": round(x * EMU),
            "translateY": round(y * EMU),
            "unit": "EMU",
        },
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
        st["weightedFontFamily"] = {
            "fontFamily": font,
            "weight": weight or (700 if bold else 400),
        }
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
        self.r.append(
            {
                "updatePageProperties": {
                    "objectId": sid,
                    "pageProperties": {"pageBackgroundFill": fill},
                    "fields": "pageBackgroundFill",
                }
            }
        )

    def oid(self):
        self.n += 1
        return f"{self.id}_{VER}_{self.n}"

    def text(
        self,
        x,
        y,
        w,
        h,
        s,
        size=14,
        color=TEXT,
        font=BODY,
        bold=False,
        weight=None,
        align="START",
        runs=(),
        valign="TOP",
        spacing=None,
        space_below=None,
    ):
        """runs: (substring, {color, bold, size, font, weight}) applied after the base style."""
        o = self.oid()
        self.r.append(
            {
                "createShape": {
                    "objectId": o,
                    "shapeType": "TEXT_BOX",
                    "elementProperties": box(self.id, x, y, w, h),
                }
            }
        )
        if valign != "TOP":
            self.r.append(
                {
                    "updateShapeProperties": {
                        "objectId": o,
                        "shapeProperties": {"contentAlignment": valign},
                        "fields": "contentAlignment",
                    }
                }
            )
        self.r.append({"insertText": {"objectId": o, "text": s}})
        st, f = style(size, color, font, bold, weight)
        self.r.append(
            {
                "updateTextStyle": {
                    "objectId": o,
                    "textRange": {"type": "ALL"},
                    "style": st,
                    "fields": f,
                }
            }
        )
        ps, pf = {"alignment": align}, ["alignment"]
        if spacing:
            ps["lineSpacing"] = spacing
            pf.append("lineSpacing")
        if space_below is not None:
            ps["spaceBelow"] = {"magnitude": space_below, "unit": "PT"}
            pf.append("spaceBelow")
        if pf != ["alignment"] or align != "START":
            self.r.append(
                {
                    "updateParagraphStyle": {
                        "objectId": o,
                        "textRange": {"type": "ALL"},
                        "style": ps,
                        "fields": ",".join(pf),
                    }
                }
            )
        for sub, rs in runs:
            i = s.index(sub)
            st, f = style(
                rs.get("size"),
                rs.get("color"),
                rs.get("font"),
                rs.get("bold"),
                rs.get("weight"),
            )
            self.r.append(
                {
                    "updateTextStyle": {
                        "objectId": o,
                        "textRange": {
                            "type": "FIXED_RANGE",
                            "startIndex": i,
                            "endIndex": i + len(sub),
                        },
                        "style": st,
                        "fields": f,
                    }
                }
            )
        return o

    def rect(
        self, x, y, w, h, fill=None, outline=LINE, weight=1, dash=None, alpha=None
    ):
        """Sharp rectangle with a thin border (no big rounded cards)."""
        o = self.oid()
        self.r.append(
            {
                "createShape": {
                    "objectId": o,
                    "shapeType": "RECTANGLE",
                    "elementProperties": box(self.id, x, y, w, h),
                }
            }
        )
        sp = {}
        if fill:
            sf = {"color": {"rgbColor": rgb(fill)}}
            if alpha is not None:
                sf["alpha"] = alpha
            sp["shapeBackgroundFill"] = {"solidFill": sf}
        else:
            sp["shapeBackgroundFill"] = {"propertyState": "NOT_RENDERED"}
        if outline:
            sp["outline"] = {
                "outlineFill": {"solidFill": {"color": {"rgbColor": rgb(outline)}}},
                "weight": {"magnitude": weight, "unit": "PT"},
            }
            if dash:
                sp["outline"]["dashStyle"] = dash
        else:
            sp["outline"] = {"propertyState": "NOT_RENDERED"}
        self.r.append(
            {
                "updateShapeProperties": {
                    "objectId": o,
                    "shapeProperties": sp,
                    "fields": ",".join(sp),
                }
            }
        )
        return o

    def image(self, name, x, y, w, h, outline=None):
        o = self.oid()
        self.r.append(
            {
                "createImage": {
                    "objectId": o,
                    "url": IMG + name,
                    "elementProperties": box(self.id, x, y, w, h),
                }
            }
        )
        if outline:
            self.r.append(
                {
                    "updateImageProperties": {
                        "objectId": o,
                        "imageProperties": {
                            "outline": {
                                "outlineFill": {
                                    "solidFill": {"color": {"rgbColor": rgb(outline)}}
                                },
                                "weight": {"magnitude": 1.5, "unit": "PT"},
                            }
                        },
                        "fields": "outline",
                    }
                }
            )
        return o

    def chart(self, name, x, y, w, h):
        """Place a 200-dpi chart at its native size (drawn at slide scale), shrunk only if it must fit."""
        pw, ph = png_size(name)
        nw, nh = pw / 200, ph / 200
        k = min(1.0, w / nw, h / nh)
        iw, ih = nw * k, nh * k
        self.image(name, x + (w - iw) / 2, y + (h - ih) / 2, iw, ih)

    def head(self, kicker, title):
        assert len(title) <= 58, (self.id, len(title), title)
        self.headline = title
        if kicker:
            self.text(0.5, 0.3, 9.0, 0.28, kicker.upper(), 9.5, CYAN, BODY, True, 600)
        self.text(0.5, 0.52, 9.0, 0.55, title, 22, TEXT, HEAD, True)

    def tag(self, s):
        """One short source tag where it matters (simulator / live)."""
        self.text(0.5, 5.2, 9.0, 0.28, s, 9.5, MUTED, BODY, valign="MIDDLE")

    def stat(
        self, x, y, w, num, label, color=TEXT, nsize=30, lsize=12, lh=0.6, gap=0.62
    ):
        self.text(x, y, w, 0.62, num, nsize, color, HEAD, True)
        self.text(x, y + gap, w, lh, label, lsize, MUTED, BODY, spacing=110)


S = []
NOTES = {}


def new(sid, bg="bg.png", create=False):
    s = Slide(sid, bg, create)
    S.append(s)
    return s


# Slide words and speaker notes come from content.json when it exists (written last, after every result is in);
# the strings below are fallbacks.
CONTENT = HERE / "content.json"
C = json.loads(CONTENT.read_text()) if CONTENT.exists() else {}


def c(sid, key, default):
    return C.get(sid, {}).get(key, default)


def head(s, kicker, title):
    s.head(c(s.id, "kicker", kicker), c(s.id, "headline", title))


def notes(sid, default):
    NOTES[sid] = c(sid, "notes", default)


def chart_slide(sid, kicker, title, img, tag, y=1.3, h=3.75):
    s = new(sid)
    head(s, kicker, title)
    s.chart(img, 0.45, y, 9.1, h)
    s.tag(c(sid, "tag", tag))
    return s


# 1. Title -------------------------------------------------------------------
s = new("sl_01", bg="title.png")
s.headline = "Parkourse"
s.text(0.6, 1.45, 6.0, 0.3, "CS 175 · FINAL PROJECT", 11, CYAN, BODY, True, 600)
s.text(0.6, 1.75, 6.5, 1.0, "Parkourse", 60, TEXT, HEAD, True)
s.text(
    0.6,
    2.75,
    5.4,
    0.9,
    c("sl_01", "subtitle", "Teaching a bot Minecraft parkour with a Q-table"),
    22,
    TEXT,
    HEAD,
    False,
    500,
    spacing=100,
)
s.text(0.6, 4.6, 6.0, 0.35, "[Team member names]", 13, MUTED, BODY)
notes("sl_01", ["Hi, we're Team Parkourse. We taught a bot to do Minecraft parkour."])

# 2. Task ---------------------------------------------------------------------
s = new("sl_02")
head(s, "The task", "Land every jump in a row without falling")
s.image("live-60k-zoom.gif", 0.5, 1.35, 5.8, 3.2625, outline=LINE)
s.text(
    0.5,
    4.66,
    5.8,
    0.3,
    c("sl_02", "caption", "Live Minecraft server, sped up · an early table"),
    9,
    DIM,
    BODY,
)
facts = c(
    "sl_02",
    "facts",
    [
        {"number": "80 jumps", "label": "on 3 maps, gaps up to 5 blocks"},
        {"number": "+100 / −100", "label": "for a landing / for a fall"},
        {"number": "Streak", "label": "= jumps landed in a row"},
    ],
)
for i, f in enumerate(facts):
    y = 1.35 + i * 1.12
    s.text(6.75, y, 2.8, 0.55, f["number"], 26, CYAN if i == 0 else TEXT, HEAD, True)
    s.text(6.75, y + 0.55, 2.8, 0.5, f["label"], 12.5, MUTED, BODY)
notes("sl_02", ["Three maps, 80 jumps, gaps up to five blocks."])

# 3. The idea (explainer visual) ---------------------------------------------
chart_slide(
    "sl_w1",
    "The idea",
    "Decide once per jump, not every two ticks",
    "why-plans.png",
    "One plan per jump: the table picks among 150 plans, then the plan presses the buttons every tick",
)
notes(
    "sl_w1",
    ["One decision per jump, so the reward lands on the choice that caused it."],
)

# 4. Result: plans ------------------------------------------------------------
s = new("sl_06")
head(s, "Result", "One choice per jump about doubled our streaks")
s.chart("plans-result.png", 0.4, 1.3, 6.15, 3.75)
s.rect(6.85, 1.55, 2.65, 2.9)
s.text(
    7.05,
    1.7,
    2.3,
    0.28,
    c("sl_06", "box_label", "BEFORE: A BUTTON EVERY 2 TICKS").upper(),
    8.5,
    MUTED,
    BODY,
    True,
    600,
)
s.text(
    7.05, 2.02, 2.3, 0.55, c("sl_06", "box_stat", "40/40 → 3/100"), 21, TEXT, HEAD, True
)
s.text(
    7.05,
    2.62,
    2.3,
    1.7,
    c(
        "sl_06",
        "box_body",
        "It memorised one path: perfect from its usual start, 3 of 100 on Map 3 once the start moved 0.2 blocks.",
    ),
    11.5,
    MUTED,
    BODY,
    spacing=112,
)
s.tag(
    c(
        "sl_06",
        "tag",
        "Simulator · streak = jumps landed in a row, % of the most possible · mean of 3 seeds",
    )
)
notes("sl_06", ["Streaks roughly doubled on maps it never trained on."])

# 5. Final run, live ----------------------------------------------------------
s = new("sl_08")
head(s, "Final run", "Live on Map 1, both learners land all 28 jumps")
s.image(c("sl_08", "gif", "live-final.gif"), 0.5, 1.35, 5.6, 3.15, outline=LINE)
s.text(
    6.45,
    1.35,
    3.1,
    0.3,
    c("sl_08", "live_label", "MAP 1 · LIVE"),
    9.5,
    CYAN,
    BODY,
    True,
    700,
)
y = 1.68
for name, res, col in c(
    "sl_08", "live_rows", [["Q-table", "28 / 28", CYAN], ["DQN", "28 / 28", VIOLET]]
):
    s.text(6.45, y, 1.4, 0.5, name, 14, TEXT, BODY, valign="MIDDLE")
    s.text(7.85, y, 1.7, 0.5, res, 24, col, HEAD, True, valign="MIDDLE")
    y += 0.52
s.rect(6.45, 2.85, 3.05, 0.015, fill=LINE, outline=None)
s.text(
    6.45,
    2.95,
    3.1,
    0.3,
    c("sl_08", "test_label", "MAPS 2–3 · TEST · SIMULATOR"),
    9.5,
    MUTED,
    BODY,
    True,
    700,
)
# One column per map, so every score reads as a fraction.
cols = c("sl_08", "test_cols", ["MAP 1", "MAP 2", "MAP 3"])
xs = (7.3, 8.05, 8.8)
for x, h in zip(xs, cols, strict=True):
    s.text(x, 3.25, 0.75, 0.25, h, 8.5, DIM, BODY, True, 700, align="CENTER")
y = 3.5
for name, res, col in c("sl_08", "test_rows", []):
    s.text(6.45, y, 0.85, 0.4, name, 12.5, TEXT, BODY, valign="MIDDLE")
    for x, v in zip(xs, res, strict=True):
        s.text(x, y, 0.75, 0.4, v, 14, col, HEAD, True, align="CENTER", valign="MIDDLE")
    y += 0.4
s.text(
    6.45,
    max(4.32, y + 0.02),
    3.1,
    0.4,
    c("sl_08", "test_note", "maps they never trained on"),
    10.5,
    MUTED,
    BODY,
)
s.tag(
    c("sl_08", "tag", "Live Minecraft server · one take, no edits · video: the Q-table")
)
notes("sl_08", ["Live on Map 1."])

# 6-9. Chart slides -----------------------------------------------------------
chart_slide(
    "sl_09",
    "Learning speed",
    "DQN needs ~20× less practice; the table stalls ~30 lower",
    "learning-curve.png",
    "Simulator · 150 validation courses (1,199 jumps) · mean of 2 seeds",
)
notes("sl_09", ["DQN passes 640 after about 50k jumps; the table needs about 1M."])

s = new("sl_11")
head(s, "Wrong choices only", "On landable jumps, both learners pick right ~95%")
s.chart("choices.png", 0.4, 1.3, 6.25, 3.75)
s.rect(6.95, 1.55, 2.55, 2.9)
s.text(
    7.15,
    1.7,
    2.2,
    0.28,
    c("sl_11", "box_label", "WHY THE TABLE PICKS WRONG").upper(),
    8.5,
    MUTED,
    BODY,
    True,
    600,
)
s.text(7.15, 2.02, 2.2, 0.55, c("sl_11", "box_stat", "53 of 53"), 22, TEXT, HEAD, True)
s.text(
    7.15,
    2.62,
    2.2,
    1.7,
    c("sl_11", "box_body", "mistakes where the right plan was tried but scored lower"),
    11.5,
    MUTED,
    BODY,
    spacing=112,
)
s.tag(
    c("sl_11", "tag", "Simulator · 150 validation courses · impossible jumps skipped")
)
notes(
    "sl_11",
    ["223 lost behind unlandable jumps, 65 unknown, 178 or more learner mistakes."],
)

s = new("sl_12")
head(s, "Why the table stalls", "A perfect table would land 98.9%; only 13% got filled")
st = c(
    "sl_12",
    "stats",
    [
        {
            "number": "98.9%",
            "label": "of landable jumps, if every cell held the right plan",
        },
        {"number": "13%", "label": "of its 611k cells ever tried (80k)"},
    ],
)
s.stat(0.5, 1.5, 3.6, st[0]["number"], st[0]["label"], CYAN, 44, 12.5, 0.6, 0.76)
s.stat(0.5, 3.05, 3.6, st[1]["number"], st[1]["label"], RED, 44, 12.5, 0.6, 0.76)
s.chart("table-cells.png", 5.0, 1.25, 4.5, 3.8)
s.tag(c("sl_12", "tag", "Simulator · right: same 60k practice runs, mean of 2 seeds"))
notes(
    "sl_12",
    ["Only 13% of the table was ever tried; sharing between rows fixes most of it."],
)

chart_slide(
    "sl_t1",
    "Transfer",
    "On new shapes the table falls toward random",
    "transfer.png",
    "Simulator · 150 validation courses · one shape group held out at a time, one seed · DQN climbs: 97% kept copy, 72% last",
)
notes(
    "sl_t1", ["Trees and DQN carry over between practised shapes; the table does not."]
)
chart_slide(
    "sl_14",
    "Hard courses",
    "Every learner loses 30–47% on the table's worst jumps",
    "hard-maps.png",
    "Simulator · about 320 jumps per course set, one run",
    y=1.5,
    h=3.4,
)
notes("sl_14", ["The table's scores point at jumps that are hard for everyone."])

# 10b. What the results mean (the questions we expect) ----------------------
s = new("sl_qa", create=True)
head(
    s,
    "What the results mean",
    "The results hold on unseen maps, live and fresh courses",
)
cards = c("sl_qa", "cards", [])
for i, card in enumerate(cards):
    x = 0.5 + i * 3.05
    s.rect(x, 1.45, 2.9, 3.45)
    s.text(x + 0.22, 1.6, 2.5, 0.5, card["q"], 12, CYAN, HEAD, True, 600, spacing=105)
    s.text(x + 0.22, 2.12, 2.5, 0.6, card["stat"], 28, TEXT, HEAD, True)
    s.text(x + 0.22, 2.78, 2.5, 2.05, card["a"], 11, MUTED, BODY, spacing=115)
s.tag(c("sl_qa", "tag", "Simulator unless marked live"))
notes("sl_qa", ["Three questions we expect."])

# 11. Reflection --------------------------------------------------------------
s = new("sl_rf", create=True)
head(s, "Reflection", "What we would tell ourselves at the start")
lessons = c(
    "sl_rf",
    "lessons",
    [
        {
            "title": "Pick the actions before the learner",
            "body": "One decision per jump did more than any change of learner.",
        },
        {
            "title": "Build a steady yardstick early",
            "body": "Map 1 swung by 100+ between checks; 150 held-out courses made ideas comparable.",
        },
        {
            "title": "Finer rows made the table worse",
            "body": "More cells meant fewer tries per cell, even with 10× more data.",
        },
    ],
)
for i, L in enumerate(lessons):
    x = 0.5 + i * 3.05
    s.rect(x, 1.45, 2.9, 3.3)
    s.text(x + 0.22, 1.62, 2.5, 0.4, f"0{i + 1}", 20, CYAN, HEAD, True)
    s.text(x + 0.22, 2.12, 2.5, 0.9, L["title"], 16, TEXT, HEAD, True, spacing=105)
    s.text(x + 0.22, 3.05, 2.5, 1.6, L["body"], 12, MUTED, BODY, spacing=115)
notes("sl_rf", ["What we learned."])

# 12. Wrap-up -----------------------------------------------------------------
s = new("sl_15")
head(s, "Wrap-up", "One plan per jump made the Q-table work")
tiles = c(
    "sl_15",
    "tiles",
    [
        {"number": "~2×", "label": "streaks on maps it never trained on"},
        {"number": "21/24", "label": "Map 2 live, misses as the sim predicted"},
        {"number": "≤ 80%", "label": "of the best possible, for our learners"},
        {"number": "13%", "label": "of the table ever filled"},
    ],
)
for i, (t, col) in enumerate(zip(tiles, (CYAN, VIOLET, PINK, GREEN), strict=False)):
    x = 0.5 + i * 2.29
    s.rect(x, 1.5, 2.13, 2.35)
    s.text(x + 0.2, 1.75, 1.8, 0.8, t["number"], 36, col, HEAD, True)
    s.text(x + 0.2, 2.65, 1.75, 1.1, t["label"], 12.5, MUTED, BODY, spacing=112)
nxt = c(
    "sl_15",
    "next",
    "Next: share between rows · add moves for jumps no plan lands · better sharing in the table",
)
s.text(
    0.5,
    4.3,
    9.0,
    0.4,
    nxt,
    12,
    MUTED,
    BODY,
    runs=[
        (k, {"color": TEXT, "bold": True}) for k in ("Upgrade:", "Next:") if k in nxt
    ],
)
notes("sl_15", ["Thanks for watching!"])

# 2b. The Q-table, a real row from the trained table ---------------------------
s = new("sl_qt", create=True)
head(s, "The Q-table", "One row per jump situation, one score per plan")
s.rect(0.5, 1.35, 5.55, 3.7)
s.text(
    0.72,
    1.5,
    5.1,
    0.3,
    c("sl_qt", "row_label", "A REAL ROW"),
    9.5,
    CYAN,
    BODY,
    True,
    700,
)
s.text(0.72, 1.8, 5.1, 0.55, c("sl_qt", "situation", ""), 11.5, TEXT, BODY, spacing=110)
s.text(0.72, 2.42, 3.6, 0.25, "PLAN", 8.5, DIM, BODY, True, 700)
s.text(4.3, 2.42, 0.75, 0.25, "SCORE", 8.5, DIM, BODY, True, 700, align="END")
s.text(5.05, 2.42, 0.8, 0.25, "TRIES", 8.5, DIM, BODY, True, 700, align="END")
y = 2.7
for plan, score, tries, col in c("sl_qt", "plans", []):
    s.text(
        0.72,
        y,
        3.6,
        0.36,
        plan,
        10.5,
        MUTED if col == "dim" else TEXT,
        BODY,
        valign="MIDDLE",
    )
    if score:
        s.text(
            4.3,
            y,
            0.75,
            0.36,
            score,
            12,
            PINK if col == "pink" else CYAN,
            HEAD,
            True,
            align="END",
            valign="MIDDLE",
        )
        s.text(
            5.05, y, 0.8, 0.36, tries, 10.5, MUTED, BODY, align="END", valign="MIDDLE"
        )
    y += 0.4
s.rect(6.25, 1.35, 3.25, 3.7)
s.text(
    6.45,
    1.5,
    2.9,
    0.3,
    c("sl_qt", "rule_label", "HOW IT LEARNS"),
    9.5,
    CYAN,
    BODY,
    True,
    700,
)
s.text(6.45, 1.85, 2.95, 0.4, c("sl_qt", "rule", ""), 12, TEXT, HEAD, True)
s.text(
    6.45,
    2.38,
    2.9,
    2.6,
    "\n".join(c("sl_qt", "rule_lines", [])),
    10.5,
    MUTED,
    BODY,
    spacing=112,
    space_below=5,
)
s.tag(c("sl_qt", "tag", "Our trained Q-table"))
notes("sl_qt", ["Each row is one jump situation, with one score per plan."])

# 12b. Hidden: the DQN upgrade -------------------------------------------------
s = new("sl_up", create=True)
head(
    s,
    "Hidden slide · DQN upgrade",
    "Double DQN + 3-step returns: 754 → 809 on fresh courses",
)
for col_x, label_key, rows_key in (
    (0.5, "val_label", "val_rows"),
    (5.1, "fresh_label", "fresh_rows"),
):
    s.rect(col_x, 1.35, 4.4, 2.75)
    s.text(
        col_x + 0.22,
        1.5,
        4.0,
        0.3,
        c("sl_up", label_key, ""),
        9.5,
        CYAN,
        BODY,
        True,
        700,
    )
    y = 1.88
    for name, val, col in c("sl_up", rows_key, []):
        s.text(col_x + 0.22, y, 2.5, 0.5, name, 12, TEXT, BODY, valign="MIDDLE")
        s.text(
            col_x + 2.55,
            y,
            1.7,
            0.5,
            val,
            18,
            col,
            HEAD,
            True,
            align="END",
            valign="MIDDLE",
        )
        y += 0.52
s.text(0.5, 4.3, 9.0, 0.7, c("sl_up", "note", ""), 11.5, MUTED, BODY, spacing=112)
s.tag(c("sl_up", "tag", "Simulator"))
notes("sl_up", ["Hidden slide, not narrated."])

# 12c. Hidden: first practice mix vs the balanced mix -----------------------------
s = new("sl_mx", create=True)
head(
    s,
    "Hidden slide · practice mix",
    "Rebalanced practice: lower raw scores, same ranking",
)
s.rect(0.5, 1.3, 9.0, 3.78)
# One text box per column, same size and spacing, so the rows line up.
cols = c("sl_mx", "cols", ["", "FIRST MIX", "BALANCED (ON SLIDES)"])
rows = c("sl_mx", "rows", [])
for i, (x, w, col, bold, align) in enumerate(
    (
        (0.72, 4.7, TEXT, False, "START"),
        (5.4, 1.8, MUTED, True, "END"),
        (7.3, 2.0, CYAN, True, "END"),
    )
):
    if cols[i]:
        s.text(
            x,
            1.42,
            w,
            0.3,
            cols[i],
            9.5,
            CYAN if i == 2 else MUTED,
            BODY,
            True,
            700,
            align=align,
        )
    s.text(
        x,
        1.8,
        w,
        3.2,
        "\n".join(r[i] for r in rows),
        12,
        col,
        BODY,
        bold,
        align=align,
        space_below=11,
    )
s.tag(c("sl_mx", "tag", "Simulator"))
notes("sl_mx", ["Hidden slide, not narrated."])

# 12d. PPO: Casey's map agents next to ours ----------------------------------------
s = new("sl_pp", create=True)
head(s, c("sl_pp", "kicker", "PPO"), c("sl_pp", "headline", "PPO"))
s.rect(0.5, 1.3, 9.0, 3.78)
cols = c("sl_pp", "cols", ["", "MAP 1", "MAP 2", "MAP 3"])
rows = c("sl_pp", "rows", [])  # [label, sub, color, [m1, m2, m3]]
xs = (6.0, 7.15, 8.3)
for i, name in enumerate(cols[1:]):
    s.text(xs[i], 1.42, 1.05, 0.3, name, 9.5, MUTED, BODY, True, 700, align="CENTER")
y = 1.82
for label, sub, color, vals in rows:
    s.rect(0.72, y + 0.06, 0.07, 0.44, color, outline=None)
    s.text(0.92, y, 4.9, 0.3, label, 12.5, TEXT, BODY, True)
    s.text(0.92, y + 0.29, 4.9, 0.26, sub, 9.5, MUTED, BODY)
    for i, v in enumerate(vals):
        s.text(xs[i], y + 0.05, 1.05, 0.4, v, 15, color, BODY, True, align="CENTER")
    y += 0.6
s.tag(c("sl_pp", "tag", "Simulator"))
notes("sl_pp", ["PPO."])

# 13. Appendix ----------------------------------------------------------------
s = new("sl_16", create=True)
s.head("Appendix", "How we measured")
left = [
    (
        "Score.",
        " Streak = jumps landed in a row from each course start, summed over 150 generated courses (1,199 jumps). No agent trains on them; we compared ideas on them, so they are validation.",
    ),
    (
        "Fresh check.",
        " 150 new courses (1,200 jumps), scored once at the end; same order of agents.",
    ),
    (
        "Maps.",
        " Map 1 (28 jumps) for validation; Maps 2 and 3 (24, 28) only for testing. Map 3 landing 21 is lowered one block (a 5-block gap is past normal reach).",
    ),
    ("Reward.", " +100 landing, −100 fall, −1 per 0.1 s."),
]
right = [
    (
        "Plans.",
        " 150 per jump: 5 run-ups × 2 paces × 5 take-off points × 3 air moves. Buttons pressed every tick.",
    ),
    (
        "Agents.",
        " Q-table: step size 1 / visits; DQN and PPO (Casey): same plans; 2 seeds each. Curves: mean of last 3 checks; fresh courses and maps: each learner's last copy. All three decide on their own while playing; the simulator is only for practice and scoring.",
    ),
    (
        "Where.",
        " Our simulator unless marked live; live runs on a real Minecraft 26.1.2 server. Times on one CPU thread.",
    ),
    (
        "Live run.",
        " One take per map per agent, restart on the next block after a miss, every jump shown. Map 3 landing 21 lowered one block, as in the simulator.",
    ),
]
for col, items in ((0, left), (1, right)):
    body = "\n".join(a + b for a, b in items)
    s.text(
        0.5 + col * 4.6,
        1.4,
        4.4,
        3.6,
        body,
        10.5,
        MUTED,
        BODY,
        spacing=112,
        space_below=8,
        runs=[(a, {"color": TEXT, "bold": True}) for a, _ in items],
    )
NOTES["sl_16"] = ["Appendix, not narrated: how we measured, for questions."]

ORDER = [
    "sl_01",
    "sl_02",
    "sl_w1",
    "sl_qt",
    "sl_06",
    "sl_09",
    "sl_11",
    "sl_08",
    "sl_t1",
    "sl_qa",
    "sl_rf",
    "sl_15",
    "sl_up",
    "sl_mx",
    "sl_16",
]
# Hidden slides are skipped when presenting and not narrated.
HIDDEN = ["sl_up", "sl_mx"]
# Backup slides after the appendix: in the deck for questions, not narrated (5-minute talk).
BACKUP = ["sl_12", "sl_14", "sl_pp"]
DROP = ["sl_03", "sl_04", "sl_05", "sl_07", "sl_t2", "sl_la", "sl_13", "sl_10"]


# ---------------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    live = json.loads(arg("--live").read_text()) if arg("--live") else {}
    batches = {}
    for sl in S:
        req = []
        if sl.create and sl.id not in live:
            req.append(
                {
                    "createSlide": {
                        "objectId": sl.id,
                        "slideLayoutReference": {"predefinedLayout": "BLANK"},
                    }
                }
            )
        for oid in live.get(sl.id, []):
            assert oid.startswith("sl_"), oid
            req.append({"deleteObject": {"objectId": oid}})
        batches[sl.id] = req + sl.r
    for k, v in batches.items():
        for r in v:
            ((_op, body),) = r.items()
            oid = body.get("objectId") or body.get("elementProperties", {}).get(
                "pageObjectId"
            )
            assert oid is None or oid.startswith("sl_"), (k, r)
    (OUT / "slides.json").write_text(
        json.dumps(batches, separators=(",", ":"), ensure_ascii=False)
    )

    # Speaker notes with time cues at ~140 spoken words per minute.
    wpm, t, total = 140, 0.0, 0
    md = ["# Parkourse: talk script", ""]
    notes = {}
    by_id = {sl.id: sl for sl in S}
    for sid in ORDER + BACKUP:
        sl, bl = by_id[sid], NOTES[sid]
        words = sum(len(b.split()) for b in bl)
        sec = int(round(t / 5) * 5)
        cue = (
            "[backup]"
            if sid in BACKUP
            else "[hidden]"
            if sid in HIDDEN
            else f"[{sec // 60}:{sec % 60:02d}]"
        )
        notes[sid] = {"cue": cue, "lines": bl, "words": words, "title": sl.headline}
        md += [f"## {cue} {sl.headline}", ""] + [f"- {b}" for b in bl] + [""]
        if sid != "sl_16" and sid not in BACKUP + HIDDEN:
            t += words / wpm * 60
            total += words
    md[1:1] = [
        "",
        f"{len(ORDER) - 1 - len(HIDDEN)} narrated slides, {total} spoken words, about {t / 60:.1f} minutes at {wpm} words per minute. "
        f"The appendix, {len(HIDDEN)} hidden slide and {len(BACKUP)} backup slides after it are not narrated.",
    ]
    (OUT / "notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1))
    (HERE / "script.md").write_text("\n".join(md) + "\n")
    print("slides", len(S), "words", total, "minutes", round(t / 60, 2))
    for sid in ORDER + BACKUP:
        print(
            f"  {sid}: {notes[sid]['words']:3d}  {by_id[sid].headline} ({len(by_id[sid].headline)})"
        )

    if arg("--notes"):
        ids = json.loads(arg("--notes").read_text())
        req = []
        for sid, nid in ids.items():
            n = notes[sid]
            body = "\n".join(n["lines"])
            txt = f"{n['cue']} {n['title']}\n{body}"
            head = len(n["cue"]) + 1 + len(n["title"]) + 1
            req.append({"insertText": {"objectId": nid, "text": txt}})
            req.append(
                {
                    "updateTextStyle": {
                        "objectId": nid,
                        "textRange": {
                            "type": "FIXED_RANGE",
                            "startIndex": 0,
                            "endIndex": head - 1,
                        },
                        "style": {"bold": True},
                        "fields": "bold",
                    }
                }
            )
            req.append(
                {
                    "createParagraphBullets": {
                        "objectId": nid,
                        "textRange": {
                            "type": "FIXED_RANGE",
                            "startIndex": head,
                            "endIndex": len(txt),
                        },
                        "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE",
                    }
                }
            )
        (OUT / "notes-requests.json").write_text(
            json.dumps(req, separators=(",", ":"), ensure_ascii=False)
        )
        print("notes requests", len(req))


if __name__ == "__main__":
    main()
