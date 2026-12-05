"""Render the C1 ten-example table from the examples the notebook recorded in results.json.

    python tools/examples_figure.py

Urdu is the whole difficulty here. It needs a font that carries the letters, contextual
joining (every letter changes shape depending on its neighbours), and right-to-left
reordering. Matplotlib does the first and none of the rest -- it has no text shaper -- so the
first version of this figure came out as disconnected boxes. The brief's own tip is to set
the table with Noto Nastaliq Urdu, so that is what happens here: the table is laid out as
HTML and printed to a vector PDF by headless Chromium, whose HarfBuzz shaper handles Urdu
properly, mixed Latin runs and all. Nastaliq is the style Urdu is actually read in.

The cells are the exact strings in results.json["examples"], so the figure cannot disagree
with the run that produced it.
"""
import base64
import json
import html as _html
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "C1_EN_UR_Translation"
FONTS = ROOT / "tools" / "fonts"

PAGE_W_IN = 7.0          # \textwidth for this geometry: 21cm paper less 2 x 1.6cm margin
COLS = [("Source (English)", "source", False),
        ("Reference (human)", "reference", True),
        ("Model 1 (GRU + attention)", "model1", True),
        ("Model 2 (MarianMT)", "marian", True)]
WIDTHS = ["22%", "26%", "26%", "26%"]
# One OPUS-100 test sentence is a long Quranic verse whose four cells alone are taller than
# the rest of the table put together. Clipping the displayed text keeps all ten examples and
# all four columns while letting the float sit on page 2, where the report's content has to
# end. The untruncated strings stay in results.json.
CLIP_EN, CLIP_UR = 72, 88


def data_uri(name):
    return "data:font/ttf;base64," + base64.b64encode((FONTS / name).read_bytes()).decode()


MAX_H_IN = 2.80          # a full-width float costs twice its height in column space,
                         # and the report's content has to end on page 2


def build_html(examples, ur_pt, lh, en_pt, pad):
    urdu = data_uri("NotoNastaliqUrdu.ttf")
    naskh = data_uri("NotoNaskhArabic-Regular.ttf")
    head = "".join(
        f'<th style="width:{w}" class="{"ur" if rtl else "en"}">{_html.escape(t)}</th>'
        for (t, _, rtl), w in zip(COLS, WIDTHS))
    def clip(t, n):
        t = str(t)
        return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " \u2026"

    def cell(text):
        """Escape, then isolate <unk>.

        Angle brackets are bidi-neutral, so inside a right-to-left cell the algorithm
        mirrors and reorders them and the token comes out as "unk> <unk>>". Wrapping each
        one in a left-to-right isolate keeps it readable without altering the text.
        """
        return _html.escape(str(text)).replace(
            "&lt;unk&gt;", '<bdi dir="ltr">&lt;unk&gt;</bdi>')

    body = []
    for i, ex in enumerate(examples):
        cells = "".join(
            f'<td class="{"ur" if rtl else "en"}" {"dir=rtl" if rtl else "dir=ltr"}>'
            f'{cell(clip(ex[key], CLIP_UR if rtl else CLIP_EN))}</td>'
            for _, key, rtl in COLS)
        body.append(f"<tr><td class='n'>{i + 1}</td>{cells}</tr>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
@font-face {{ font-family:'Nastaliq'; src:url({urdu}) format('truetype'); }}
@font-face {{ font-family:'Naskh';    src:url({naskh}) format('truetype'); }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:0; width:{PAGE_W_IN}in; background:#fff;
        font-family:'Times New Roman',Times,serif; }}
table {{ width:100%; border-collapse:collapse; table-layout:fixed; }}
th, td {{ vertical-align:top; padding:{pad}pt 4pt; }}
thead th {{ font-size:7.6pt; font-weight:700; text-align:left;
            border-top:0.9pt solid #000; border-bottom:0.6pt solid #000; }}
tbody tr + tr td {{ border-top:0.35pt solid #bbb; }}
tbody tr:last-child td {{ border-bottom:0.9pt solid #000; }}
td.en {{ font-size:{en_pt}pt; line-height:1.28; }}
/* Nastaliq is steeply sloped, so its lines need far more leading than Latin type. */
td.ur {{ font-family:'Nastaliq','Naskh',serif; font-size:{ur_pt}pt; line-height:{lh};
         text-align:right; }}
th.ur {{ text-align:right; }}
td.n {{ width:3.2%; font-size:6.4pt; color:#777; padding-top:4pt; }}
thead th:first-child {{ width:3.2%; }}
</style></head><body>
<table><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>
</body></html>"""


def main():
    R = json.loads((FOLDER / "results.json").read_text())
    examples = R["examples"]
    out = FOLDER / "figures"
    out.mkdir(parents=True, exist_ok=True)
    # Nastaliq needs generous leading to stay legible, which makes the table tall. Step the
    # type down until all ten examples fit one page rather than dropping any of them.
    ladder = [(8.6, 2.05, 7.4, 3.2), (8.2, 1.95, 7.1, 2.9), (7.8, 1.85, 6.8, 2.6),
              (7.4, 1.78, 6.5, 2.4), (7.0, 1.72, 6.2, 2.2), (6.6, 1.68, 5.9, 2.0),
              (6.2, 1.62, 5.6, 1.8), (5.9, 1.58, 5.4, 1.7),
              (5.6, 1.54, 5.2, 1.6)]

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": int(PAGE_W_IN * 96), "height": 1200},
                                device_scale_factor=2)
        for ur_pt, lh, en_pt, pad in ladder:
            page.set_content(build_html(examples, ur_pt, lh, en_pt, pad), wait_until="load")
            page.wait_for_timeout(500)      # let the embedded fonts finish loading
            # Measure the table itself: documentElement.scrollHeight never reports less
            # than the viewport, which silently floored every size to the same number.
            h_px = page.evaluate(
                "document.querySelector('table').getBoundingClientRect().height")
            h_in = h_px / 96.0 + 0.04
            print(f"  try {ur_pt}pt/{lh} -> {h_in:.2f} in")
            if h_in <= MAX_H_IN:
                break
        page.pdf(path=str(out / "examples.pdf"), width=f"{PAGE_W_IN}in",
                 height=f"{h_in}in", print_background=True,
                 margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        page.set_viewport_size({"width": int(PAGE_W_IN * 96), "height": int(h_px) + 8})
        page.screenshot(path=str(out / "examples.png"), full_page=True)
        browser.close()

    print(f"{len(examples)} examples at {ur_pt}pt Nastaliq -> {h_in:.2f} in tall")
    for ext in ("pdf", "png"):
        p = out / f"examples.{ext}"
        print(f"  figures/examples.{ext}  {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
