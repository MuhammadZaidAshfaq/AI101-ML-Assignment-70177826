"""Render a task's two-page double-column report from the results.json its notebook wrote.

    python tools/report.py A1          # one task
    python tools/report.py             # every task that has a results.json

Prose for each task lives in tools/prose/<TASK>.py. Numbers are never written by hand:
every figure in the PDF is pulled from results.json, so the report cannot disagree with
the notebook. A task whose notebook has not been run yet is skipped with a message.
"""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROSE = Path(__file__).resolve().parent / "prose"

NAME = "Zaid Ashfaq"
ROLL = "70177826"
SECTION = "BSRAI"
REPO_URL = f"https://github.com/MuhammadZaidAshfaq/AI101-ML-Assignment-{ROLL}"

FOLDERS = {
    "A1": "A1_Breast_Cancer", "A2": "A2_Concrete_Strength", "A3": "A3_Dry_Bean",
    "B1": "B1_Fake_Job_Postings", "B2": "B2_Wine_Reviews", "B3": "B3_Clothing_Reviews",
    "C1": "C1_EN_UR_Translation", "C2": "C2_News_Summarisation", "C3": "C3_Image_Captioning",
}

PREAMBLE = r"""\documentclass[10pt,twocolumn,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{times}
\usepackage[margin=1.6cm,columnsep=0.6cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\newcolumntype{R}[1]{>{\raggedleft\arraybackslash}p{#1}}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\usepackage{amsmath,amssymb}
\usepackage{caption}
\usepackage[hidelinks]{hyperref}
\usepackage{titlesec}
\captionsetup{font=small,labelfont=bf,skip=3pt}
\titleformat{\section}{\normalfont\large\bfseries}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalfont\normalsize\bfseries}{\thesubsection}{0.6em}{}
\titlespacing*{\section}{0pt}{1.6ex plus .3ex}{0.8ex}
\titlespacing*{\subsection}{0pt}{1.2ex plus .2ex}{0.5ex}
\setlength{\parskip}{0.35ex}
% A two-page report carries a lot of floats; without this LaTeX defers them past the limit.
\setcounter{topnumber}{4}
\setcounter{dbltopnumber}{4}
\setcounter{totalnumber}{6}
\renewcommand{\topfraction}{0.92}
\renewcommand{\dbltopfraction}{0.92}
\renewcommand{\bottomfraction}{0.6}
\renewcommand{\textfraction}{0.06}
\renewcommand{\floatpagefraction}{0.75}
\renewcommand{\dblfloatpagefraction}{0.75}
\pagestyle{plain}
\begin{document}
"""


def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def fmt(v, nd=3):
    if isinstance(v, bool):
        return esc(v)
    if isinstance(v, float):
        if v != v:
            return "--"
        return f"{v:.{nd}f}".rstrip("0").rstrip(".") if abs(v) < 1e4 else f"{v:.1f}"
    return esc(v)


def latex_table(spec, label, caption, nd=3, align=None, star=None, fontsize=r"\footnotesize"):
    """align=None auto-sizes: first column left, the rest right-aligned numbers.

    Pass an explicit align string (using the L{} / R{} column types) when a column holds
    long text that has to wrap, and star=True to span both columns of the page.
    """
    cols, rows = spec["cols"], spec["rows"]
    better = spec.get("better") or [None] * len(cols)
    better = list(better) + [None] * (len(cols) - len(better))
    bold = set()
    for j, direction in enumerate(better):
        if direction not in ("max", "min"):
            continue
        nums = [(i, r[j]) for i, r in enumerate(rows)
                if isinstance(r[j], (int, float)) and not isinstance(r[j], bool)]
        if not nums:
            continue
        pick = max(nums, key=lambda t: t[1]) if direction == "max" else min(nums, key=lambda t: t[1])
        bold.add((pick[0], j))
    # A table wider than about five columns will not fit one text column, so span the page.
    if star is None:
        star = len(cols) >= 7
    if align is None:
        align = "@{}l" + "r" * (len(cols) - 1) + "@{}"
    # Anything still close to the column width is shrunk to fit rather than allowed to overflow.
    fit = (not star) and len(cols) >= 4 and "p{" not in align
    env = "table*" if star else "table"
    out = [rf"\begin{{{env}}}[t]", r"\centering", fontsize,
           r"\caption{" + esc(caption) + "}", r"\label{tab:" + label + "}"]
    if fit:
        out.append(r"\resizebox{\columnwidth}{!}{%")
    out += [r"\begin{tabular}{" + align + "}", r"\toprule",
            " & ".join(r"\textbf{" + esc(c) + "}" for c in cols) + r" \\", r"\midrule"]
    for i, r in enumerate(rows):
        cells = []
        for j, v in enumerate(r):
            t = fmt(v, nd)
            cells.append(r"\textbf{" + t + "}" if (i, j) in bold else t)
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    if fit:
        out.append("}")
    out.append(rf"\end{{{env}}}")
    return "\n".join(out)


def stats_table(stats, caption="Dataset statistics."):
    return latex_table({"cols": ["Property", "Value"], "rows": [[a, b] for a, b in stats], "better": []},
                       "stats", caption, star=False,
                       align=r"@{}L{0.44\columnwidth}R{0.49\columnwidth}@{}")


def params_table(rows, caption="Hyperparameter search spaces and selected values.",
                 cols=("Model", "Search space", "Selected"), star=True):
    """Hyperparameter rows hold long strings, so this one wraps. It spans both columns by
    default; pass star=False on a report that already has its fill of double-column floats,
    since those can only be placed at the top of a page."""
    if star:
        align = {3: r"@{}L{0.20\textwidth}L{0.46\textwidth}L{0.28\textwidth}@{}",
                 2: r"@{}L{0.30\textwidth}L{0.64\textwidth}@{}"}[len(cols)]
    else:
        align = {3: r"@{}L{0.20\columnwidth}L{0.42\columnwidth}L{0.30\columnwidth}@{}",
                 2: r"@{}L{0.30\columnwidth}L{0.62\columnwidth}@{}"}[len(cols)]
    return latex_table({"cols": list(cols), "rows": rows, "better": []}, "params", caption,
                       align=align, star=star, fontsize=r"\scriptsize")


def figure(path, caption, label, star=False, maxheight=None):
    """maxheight caps the vertical space a float takes, e.g. "4.2cm", so a wide multi-panel
    figure cannot push later floats past the two-page content limit."""
    env = "figure*" if star else "figure"
    width = r"\textwidth" if star else r"\columnwidth"
    box = f"width={width}"
    if maxheight:
        box = f"width={width},height={maxheight},keepaspectratio"
    # "!t" tells LaTeX to ignore its top-fraction limits for this float. Without it, a
    # page-wide figure in a dense two-page report gets deferred onto a third page.
    where = "!t" if star else "t"
    return "\n".join([rf"\begin{{{env}}}[{where}]", r"\centering",
                      rf"\includegraphics[{box}]{{{path}}}",
                      r"\caption{" + esc(caption) + "}", r"\label{fig:" + label + "}",
                      rf"\end{{{env}}}"])


def header(task, title):
    # Every ] inside the optional argument of \twocolumn[...] must be hidden inside braces,
    # otherwise it closes the argument early.
    return "\n".join([
        r"\twocolumn[\begin{@twocolumnfalse}",
        r"\begin{center}",
        r"{\footnotesize THE UNIVERSITY OF LAHORE $\bullet$ DEPARTMENT OF INTELLIGENT SYSTEMS "
        r"$\bullet$ AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE}",
        r"\par\vspace{3pt}",
        r"{\Large\bfseries Task {[}" + task + r"{]}: " + esc(title) + r"}",
        r"\par\vspace{4pt}",
        rf"{{\small {esc(NAME)} \quad $|$ \quad Roll No. {ROLL} \quad $|$ \quad Section {esc(SECTION)}}}",
        r"\par\vspace{3pt}",
        r"{\footnotesize Repository: \url{" + REPO_URL + r"} \quad $|$ \quad Instructor: Dr.\ Muhammad Awais, AI Architect}",
        r"\end{center}\vspace{2ex}",
        r"\end{@twocolumnfalse}]",
    ])


def load_prose(task):
    spec = importlib.util.spec_from_file_location(f"prose_{task}", PROSE / f"{task}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(task):
    folder = ROOT / FOLDERS[task]
    rj = folder / "results.json"
    if not rj.exists():
        print(f"[{task}] no results.json yet - run {FOLDERS[task]}/{task}_notebook.ipynb first, then re-run this script.")
        return False
    R = json.loads(rj.read_text())

    # C1's examples table is typeset Urdu, not a plot: it is rendered from results.json the
    # same way this report is, so the two cannot drift. See tools/examples_figure.py.
    if task == "C1" and "examples" in R:
        try:
            import examples_figure
            examples_figure.main()
        except Exception as e:
            print(f"[{task}] could not render the examples figure ({e}); "
                  f"using the committed figures/examples.pdf")

    prose = load_prose(task)
    body = prose.render(R, dict(latex_table=latex_table, stats_table=stats_table, figure=figure,
                                params_table=params_table, esc=esc, fmt=fmt,
                                name=NAME, roll=ROLL, repo=REPO_URL))
    tex = PREAMBLE + header(task, prose.TITLE) + "\n" + body + "\n\\end{document}\n"

    src = folder / "report" / "source"
    src.mkdir(parents=True, exist_ok=True)
    (src / f"{ROLL}_{task}_Report.tex").write_text(tex)
    for fig in list((folder / "figures").glob("*.png")) + list((folder / "figures").glob("*.pdf")):
        shutil.copy(fig, src / fig.name)

    for _ in range(2):
        p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                            f"{ROLL}_{task}_Report.tex"], cwd=src, capture_output=True, text=True)
    pdf = src / f"{ROLL}_{task}_Report.pdf"
    if not pdf.exists():
        print(f"[{task}] pdflatex failed:")
        print("\n".join(p.stdout.splitlines()[-25:]))
        return False
    shutil.copy(pdf, folder / "report" / f"{ROLL}_{task}_Report.pdf")
    for junk in src.glob("*"):
        if junk.suffix in {".aux", ".log", ".out", ".pdf", ".png"}:
            junk.unlink()
    pages = int(subprocess.run(["pdfinfo", str(folder / "report" / f"{ROLL}_{task}_Report.pdf")],
                               capture_output=True, text=True).stdout.split("Pages:")[1].split()[0])
    flag = "" if pages <= 3 else "   <-- TOO LONG, trim the prose"
    print(f"[{task}] report/{ROLL}_{task}_Report.pdf  ({pages} pages){flag}")
    return True


if __name__ == "__main__":
    targets = [t.upper() for t in sys.argv[1:]] or list(FOLDERS)
    ok = [build(t) for t in targets]
    print(f"\n{sum(ok)}/{len(ok)} reports built")
