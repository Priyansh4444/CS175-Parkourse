"""Render FinalReport.md to FinalReport.pdf (Markdown -> HTML -> headless Chromium).

    uv run --no-project --with markdown python docs/report/build.py [--chrome PATH]

The HTML is written next to the Markdown only for the duration of the print,
so relative figure and font paths resolve, then removed.
"""

import argparse
import glob
import os
import subprocess
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
CSS = """
@font-face { font-family: Inter; src: url(../slides/fonts/Inter-Regular.ttf); font-weight: 400; }
@font-face { font-family: Inter; src: url(../slides/fonts/Inter-SemiBold.ttf); font-weight: 600; }
@font-face { font-family: Inter; src: url(../slides/fonts/Inter-Bold.ttf); font-weight: 700; }
@page { size: Letter; margin: 1in;
  @bottom-center { content: counter(page); font: 9pt Inter, sans-serif; color: #555; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Liberation Serif", "Times New Roman", serif; font-size: 11pt;
  line-height: 1.18; color: #111; margin: 0; text-align: justify; hyphens: auto; }
p { margin: 0 0 0.4em; }
h1 { font-family: Inter, sans-serif; font-size: 17pt; font-weight: 700; margin: 0 0 6pt;
  text-align: left; line-height: 1.2; }
h2 { font-family: Inter, sans-serif; font-size: 12.5pt; font-weight: 700; margin: 10pt 0 3pt;
  break-after: avoid; text-align: left; }
h3 { font-family: Inter, sans-serif; font-size: 10.5pt; font-weight: 600; margin: 10pt 0 3pt;
  break-after: avoid; }
.titleblock { border-bottom: 1.2px solid #222; padding-bottom: 6pt; margin-bottom: 8pt; }
.titleblock p.meta { font-family: Inter, sans-serif; font-size: 9.5pt; text-align: left;
  margin: 2pt 0; line-height: 1.45; }
.fill, .pending { background: #fff2a8; padding: 0 2px; font-family: Inter, sans-serif;
  font-size: 0.86em; font-weight: 600; color: #7a4b00; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 0.8em; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0 9pt; font-family: Inter, sans-serif;
  font-size: 8pt; line-height: 1.2; text-align: left; }
thead { display: table-header-group; } tr { break-inside: avoid; }
th { border-top: 1.2px solid #222; border-bottom: 0.8px solid #222; padding: 2.5pt 4pt;
  font-weight: 600; vertical-align: bottom; }
td { border-bottom: 0.4px solid #ccc; padding: 2pt 4pt; vertical-align: top; }
tr:last-child td { border-bottom: 1.2px solid #222; }
table code { font-size: 0.92em; }
p.tcap, figcaption { font-family: Inter, sans-serif; font-size: 8.3pt; line-height: 1.3;
  text-align: left; color: #222; }
p.tcap { margin: 8pt 0 2pt; break-after: avoid; }
figure { margin: 6pt 0 6pt; text-align: center; break-inside: avoid; }
figure img { display: block; margin: 0 auto 3pt; max-width: 100%; }
figcaption { margin: 0 4%; }
p.eq { text-align: center; font-style: italic; margin: 4pt 0 6pt; }
ul { margin: 0 0 0.45em; padding-left: 1.3em; }
li { margin: 0 0 2pt; }
.refs li, h2#references + ul li { font-size: 9.5pt; text-align: left; }
h2#references + ul { list-style: none; padding-left: 0; }
h2#references + ul li { padding-left: 1.4em; text-indent: -1.4em; }
.appendix { break-before: page; }
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chrome", default=None)
    o = parser.parse_args()
    chrome = o.chrome or next(
        iter(
            sorted(
                glob.glob(
                    os.path.expanduser(
                        "~/.cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"
                    )
                )
            )[::-1]
        ),
        "chromium",
    )
    md = (HERE / "FinalReport.md").read_text()
    body = markdown.markdown(
        md, extensions=["tables", "attr_list", "md_in_html", "toc"]
    )
    html = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>Parkourse: Final Report</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>"
    )
    tmp = HERE / ".FinalReport.print.html"
    tmp.write_text(html)
    try:
        subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--allow-file-access-from-files",
                "--no-pdf-header-footer",
                "--run-all-compositor-stages-before-draw",
                "--virtual-time-budget=5000",
                f"--print-to-pdf={HERE / 'FinalReport.pdf'}",
                tmp.as_uri(),
            ],
            check=True,
            capture_output=True,
        )
    finally:
        tmp.unlink(missing_ok=True)
    print(HERE / "FinalReport.pdf")


if __name__ == "__main__":
    main()
