"""Build the Cureus Journal of Computer Science submission package.

Reads cureus/manuscript_src.txt, fills in the numbers from latex/tables/numbers.tex, numbers the
citations in order of first mention, converts the LaTeX tables to cell-based tables, renders the two
schematic diagrams of latex/main.tex to PNG, and writes

    cureus/AMTEAD_Cureus_manuscript.docx   text per form field, tables, figures, references
    cureus/references.txt                  reference list in Cureus style, one per line
    cureus/figures/Figure_NN_*.png         figures to upload (PNG, at least 1,600 px wide)

Run from the repository root:  python cureus/build.py
"""
import os
import re
import shutil
import subprocess
import sys

import fitz
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUR = os.path.join(ROOT, "cureus")
LATEX = os.path.join(ROOT, "latex")
FIGOUT = os.path.join(CUR, "figures")
ACCESSED = "December 14, 2026"

REFS = {
    "jahangir": "Jahangir H, Lakshminarayana S, Poor HV: Charge manipulation attacks against smart electric vehicle charging stations and deep learning-based detection mechanisms. IEEE Transactions on Smart Grid. 2024, 15:5182-5194. 10.1109/TSG.2024.3401090",
    "kabir": "Kabir ME, Ghafouri M, Moussa B, Assi C: A two-stage protection method for detection and mitigation of coordinated EVSE switching attacks. IEEE Transactions on Smart Grid. 2021, 12:4377-4388. 10.1109/TSG.2021.3083696",
    "girdhar": "Girdhar M, Hong J, Lee H, Song TJ: Hidden Markov models-based anomaly correlations for the cyber-physical security of EV charging stations. IEEE Transactions on Smart Grid. 2022, 13:3903-3914. 10.1109/TSG.2021.3122106",
    "arp": "Arp D, Quiring E, Pendlebury F, et al.: Dos and don'ts of machine learning in computer security. Proceedings of the 31st USENIX Security Symposium. USENIX Association, Berkeley, CA; 2022. 3971-3988. https://www.usenix.org/conference/usenixsecurity22/presentation/arp",
    "kapoor": "Kapoor S, Narayanan A: Leakage and the reproducibility crisis in machine-learning-based science. Patterns. 2023, 4:100804. 10.1016/j.patter.2023.100804",
    "bergmeir": "Bergmeir C, Benítez JM: On the use of cross-validation for time series predictor evaluation. Information Sciences. 2012, 191:192-213. 10.1016/j.ins.2011.12.028",
    "kim": "Kim Y, Hakak S, Ghorbani A: DDoS attack dataset (CICEV2023) against EV authentication in charging infrastructure. 2023 20th Annual International Conference on Privacy, Security and Trust (PST). IEEE, Piscataway, NJ; 2023. 1-9. 10.1109/PST58708.2023.10320202",
    "kotsiopoulos": "Kotsiopoulos T, Sarigiannidis P, Ioannidis D, Tzovaras D: Machine learning and deep learning in smart manufacturing: the smart grid paradigm. Computer Science Review. 2021, 40:100341. 10.1016/j.cosrev.2020.100341",
    "ruff2018": "Ruff L, Vandermeulen RA, Görnitz N, et al.: Deep one-class classification. Proceedings of Machine Learning Research. 2018, 80:4393-4402. https://proceedings.mlr.press/v80/ruff18a.html",
    "ruff2020": "Ruff L, Vandermeulen RA, Görnitz N, Binder A, Müller E, Müller KR, Kloft M: Deep semi-supervised anomaly detection. International Conference on Learning Representations (ICLR). 2020. https://openreview.net/forum?id=HkgH0TEYwH",
    "rifai": "Rifai S, Vincent P, Muller X, Glorot X, Bengio Y: Contractive auto-encoders: explicit invariance during feature extraction. Proceedings of the 28th International Conference on Machine Learning. Omnipress, Madison, WI; 2011. 833-840. https://icml.cc/2011/papers/455_icmlpaper.pdf",
    "lof": "Breunig MM, Kriegel HP, Ng RT, Sander J: LOF: identifying density-based local outliers. Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data. ACM, New York, NY; 2000. 93-104. 10.1145/342009.335388",
    "iforest": "Liu FT, Ting KM, Zhou ZH: Isolation forest. 2008 Eighth IEEE International Conference on Data Mining. IEEE, Piscataway, NJ; 2008. 413-422. 10.1109/ICDM.2008.17",
    "ecod": "Li Z, Zhao Y, Hu X, Botta N, Ionescu C, Chen GH: ECOD: unsupervised outlier detection using empirical cumulative distribution functions. IEEE Transactions on Knowledge and Data Engineering. 2023, 35:12181-12193. 10.1109/TKDE.2022.3159580",
    "pyod": "Zhao Y, Nasrullah Z, Li Z: PyOD: a Python toolbox for scalable outlier detection. Journal of Machine Learning Research. 2019, 20:1-7. https://jmlr.org/papers/v20/19-011.html",
    "chandola": "Chandola V, Banerjee A, Kumar V: Anomaly detection: a survey. ACM Computing Surveys. 2009, 41:1-58. 10.1145/1541880.1541882",
    "aggarwal": "Aggarwal CC: Outlier Analysis. Springer, Cham; 2017. 10.1007/978-3-319-47578-3",
    "vovk": "Vovk V, Gammerman A, Shafer G: Algorithmic Learning in a Random World. Springer, New York, NY; 2005. 10.1007/b106715",
    "bates": "Bates S, Candès E, Lei L, Romano Y, Sesia M: Testing for outliers with conformal p-values. The Annals of Statistics. 2023, 51:149-178. 10.1214/22-AOS2244",
    "page": "Page ES: Continuous inspection schemes. Biometrika. 1954, 41:100-115. 10.1093/biomet/41.1-2.100",
    "hutchinson": "Hutchinson MF: A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines. Communications in Statistics - Simulation and Computation. 1989, 18:1059-1076. 10.1080/03610918908812806",
    "unb": "CICEV2023: CIC EV charger attack dataset 2023. (2023). Accessed: %s: https://www.unb.ca/cic/datasets/cicev2023.html" % ACCESSED,
    "kaggle": "Intrusion Detect. CICEV2023: DDoS attack profiling. Accessed: %s: https://www.kaggle.com/datasets/agungpambudi/secure-intrusion-detection-ddos-attacks-profiling" % ACCESSED,
    "scholkopf": "Schölkopf B, Platt JC, Shawe-Taylor J, Smola AJ, Williamson RC: Estimating the support of a high-dimensional distribution. Neural Computation. 2001, 13:1443-1471. 10.1162/089976601750264965",
    "breiman": "Breiman L: Random forests. Machine Learning. 2001, 45:5-32. 10.1023/A:1010933404324",
    "xgboost": "Chen T, Guestrin C: XGBoost: a scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. ACM, New York, NY; 2016. 785-794. 10.1145/2939672.2939785",
}

# Names as printed in the generated LaTeX tables -> names used in the running text.
CELL_NAMES = {
    "IsolationForest": "Isolation Forest", "PCA-recon": "PCA reconstruction", "DeepSVDD": "Deep SVDD",
    "DeepSAD": "Deep SAD", "RandomForest (sup.)": "Random forest (sup.)", "Gauss. hold-out": "Gaussian hold-out",
    "Chrono.": "Chronological", "cusum": "CUSUM", "Gaussian Off": "Gaussian off", "Gaussian On": "Gaussian on",
    "Gauss. Hold-Out": "Gaussian hold-out", "Legit served (normal)": "Legit served, normal run",
    "Legit served (attack)": "Legit served, attack run", "Legit p95 (s)": "Legit p95, seconds",
    "Median delay (s)": "Median delay, seconds", "Median rate (Hz)": "Median rate, Hz",
    "Total (after removing 4 duplicated traces)": "Total",
}

COMPARISON = [
    ["Property", "Jahangir et al. {c:jahangir}", "Kabir et al. {c:kabir}", "Girdhar et al. {c:girdhar}", "AMTEAD"],
    ["Attack", "Charge manipulation", "Coordinated EVSE switching", "Threats to an XFC station", "DDoS on authentication"],
    ["Monitored signal", "Charging parameters", "Charging and discharging requests", "Station cyber-physical events", "Host performance counters"],
    ["Model", "Unsupervised deep learning", "Neural network and wide-area control", "STRIDE and hidden Markov models", "LOF and two-sided sequence AE"],
    ["Evaluation setting", "Real charging-session data", "Kundur and Australian test grids", "XFC station model", "CICEV2023 test bed, {res:ntraces} traces"],
    ["Alarm threshold", "-", "-", "-", "Conformal, normal data only"],
    ["Response", "-", "Delay or discard requests, wide-area control", "Mitigation strategies per threat", "Five admission tiers and CUSUM"],
]


def load_numbers():
    out = {}
    pat = re.compile(r"\\csname res@(.+?)\\endcsname\{(.*)\}\s*$")
    for line in open(os.path.join(LATEX, "tables", "numbers.tex"), encoding="utf-8"):
        m = pat.search(line)
        if m:
            out[m.group(1)] = m.group(2).replace("\\,", "").replace("\\%", "%")
    return out


NUM = load_numbers()
cite_order = []
used_res = set()


def cite_fmt(nums):
    nums = sorted(set(nums))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(str(nums[i]) if j == i else ("%d-%d" % (nums[i], nums[j]) if j - i >= 2 else "%d,%d" % (nums[i], nums[j])))
        i = j + 1
    return "[" + ",".join(parts) + "]"


def inline(text):
    def res(m):
        key = m.group(1)
        if key not in NUM:
            sys.exit("unknown number key: " + key)
        used_res.add(key)
        return NUM[key]

    def cite(m):
        nums = []
        for k in m.group(1).split(","):
            k = k.strip()
            if k not in REFS:
                sys.exit("unknown citation key: " + k)
            if k not in cite_order:
                cite_order.append(k)
            nums.append(cite_order.index(k) + 1)
        return cite_fmt(nums)

    text = re.sub(r"\{res:([^}]+)\}", res, text)
    return re.sub(r"\{c:([^}]+)\}", cite, text)


def clean_cell(s):
    s = s.strip()
    m = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", s)
    span = 1
    if m:
        span, s = int(m.group(1)), m.group(2)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = s.replace("\\,$\\pm$\\,", " ± ").replace("$\\pm$", "±").replace("\\,", "").replace("\\%", "%")
    s = s.replace("\\ ", " ").replace("$", "").replace("--", "-").strip()
    return [CELL_NAMES.get(s, s)] + [""] * (span - 1)


def latex_table(name):
    src = open(os.path.join(LATEX, "tables", name + ".tex"), encoding="utf-8").read()
    body = src[src.index("\\begin{tabular}"):src.index("\\end{tabular}")]
    body = body[body.index("\n") + 1:]
    rows = []
    for raw in body.split("\\\\"):
        raw = re.sub(r"\\(toprule|midrule|bottomrule)", "", raw).strip()
        if not raw:
            continue
        cells = []
        for c in raw.split("&"):
            cells += clean_cell(c)
        if rows and not cells[0]:          # fill down the grouping column
            cells[0] = rows[-1][0]
        rows.append(cells)
    width = len(rows[0])
    assert all(len(r) == width for r in rows), name
    return rows


def render_tikz():
    """Render the two schematic diagrams of latex/main.tex to PNG."""
    tex = open(os.path.join(LATEX, "main.tex"), encoding="utf-8").read()
    colors = "\n".join(re.findall(r"^\\definecolor.*$", tex, flags=re.M))
    pics = re.findall(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", tex, flags=re.S)
    assert len(pics) == 2, len(pics)
    work = os.path.join(CUR, "_tikz")
    os.makedirs(work, exist_ok=True)
    out = {}
    for name, pic in zip(["architecture", "protocols_diagram"], pics):
        # the standalone font is slightly wider than the conference class: widen boxes, no hyphenation
        pic = pic.replace("text width=19mm", "text width=23mm").replace("text width=17mm", "text width=20mm")
        doc = ("\\documentclass[border=3pt]{standalone}\n\\usepackage{amsmath,amssymb}\n\\usepackage{times}\n"
               "\\usepackage{xcolor}\n\\usepackage{tikz}\n"
               "\\usetikzlibrary{positioning,arrows.meta,fit,backgrounds,calc}\n" + colors +
               "\n\\begin{document}\n\\hyphenpenalty=10000\\exhyphenpenalty=10000\n" + pic + "\n\\end{document}\n")
        open(os.path.join(work, name + ".tex"), "w", encoding="utf-8").write(doc)
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", name + ".tex"], cwd=work,
                           capture_output=True, text=True)
        pdf = os.path.join(work, name + ".pdf")
        if not os.path.exists(pdf):
            sys.exit("pdflatex failed for %s\n%s" % (name, r.stdout[-2000:]))
        page = fitz.open(pdf)[0]
        zoom = 2400 / page.rect.width
        png = os.path.join(work, name + ".png")
        page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).save(png)
        out[name] = png
    return out


def main():
    os.makedirs(FIGOUT, exist_ok=True)
    for f in os.listdir(FIGOUT):
        os.remove(os.path.join(FIGOUT, f))
    tikz = render_tikz()

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(11)

    def note(text):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.italic, r.font.size, r.font.color.rgb = True, Pt(9), RGBColor(0x8A, 0x3A, 0x00)

    doc.add_heading("Cureus Journal of Computer Science: submission text", 0)
    note("Each level-1 heading below is one field or step of the Cureus submission form. Paste the text under it "
         "into that field. Orange notes like this one are instructions and are not part of the manuscript. "
         "Figures, tables and equations are inserted with the form's own buttons at the marked places.")

    blocks = open(os.path.join(CUR, "manuscript_src.txt"), encoding="utf-8").read().split("\n\n")
    nfig = ntab = 0
    plain = {}                 # field -> list of text blocks, for the checks
    field = None
    for b in blocks:
        b = b.strip()
        if not b or b.startswith("@@"):
            continue
        if b.startswith("# "):
            field = b[2:]
            plain[field] = []
            doc.add_heading(field, 1)
        elif b.startswith("## "):
            doc.add_heading(b[3:], 2)
            note("Major subheader: sentence case, subheader style.")
            plain[field].append(b[3:])
        elif b.startswith("### "):
            p = doc.add_paragraph()
            p.add_run(b[4:]).italic = True
            plain[field].append(b[4:])
        elif b.startswith("[[FIG"):
            name, title, legend = [x.strip() for x in b[5:-2].split("|")]
            nfig += 1
            title, legend = inline(title), inline(legend)
            src = tikz.get(name) or os.path.join(LATEX, "figures", name + ".png")
            dst = os.path.join(FIGOUT, "Figure_%02d_%s.png" % (nfig, name))
            shutil.copyfile(src, dst)
            w = Image.open(dst).size[0]
            assert w >= 1600, (name, w)
            assert len(legend) <= 2000, name
            note("Insert figure here: upload figures/%s" % os.path.basename(dst))
            doc.add_picture(dst, width=Inches(6.0))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            p = doc.add_paragraph()
            p.add_run("FIGURE %d title: " % nfig).bold = True
            p.add_run(title)
            p = doc.add_paragraph()
            p.add_run("Legend: ").bold = True
            p.add_run(legend)
            plain[field] += [title, legend]
        elif b.startswith("[[TAB"):
            name, title, legend = [x.strip() for x in b[5:-2].split("|")]
            ntab += 1
            title, legend = inline(title), inline(legend)
            rows = COMPARISON if name == "comparison" else latex_table(name)
            rows = [[inline(c) for c in r] for r in rows]
            assert len(legend) <= 2000, name
            note("Insert table here: create a %d-column table with the form's table button and paste these cells." % len(rows[0]))
            t = doc.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Table Grid"
            for i, r in enumerate(rows):
                for j, c in enumerate(r):
                    cell = t.cell(i, j)
                    cell.text = c
                    for run in cell.paragraphs[0].runs:
                        run.font.size = Pt(8.5)
                        run.bold = i == 0
            p = doc.add_paragraph()
            p.add_run("TABLE %d title: " % ntab).bold = True
            p.add_run(title)
            p = doc.add_paragraph()
            p.add_run("Legend: ").bold = True
            p.add_run(legend)
            plain[field] += [title, legend] + [c for r in rows for c in r]
        elif b.startswith("[[EQ"):
            n, code = [x.strip() for x in b[4:-2].split("|", 1)]
            note("Insert equation %s here with the equation button, Center Aligned. LaTeX to paste:" % n)
            p = doc.add_paragraph()
            r = p.add_run(code + " \\tag{%s}" % n)
            r.font.name, r.font.size = "Consolas", Pt(9.5)
        else:
            text = inline(b)
            doc.add_paragraph(text)
            plain[field].append(text)

    doc.add_heading("References", 1)
    note("Cureus style, numbered in order of first citation. Enter them in the References step in this order.")
    refs = [REFS[k] for k in cite_order]
    for i, r in enumerate(refs, 1):
        doc.add_paragraph("%d. %s" % (i, r))
    open(os.path.join(CUR, "references.txt"), "w", encoding="utf-8").write("\n".join(refs) + "\n")
    out = os.path.join(CUR, "AMTEAD_Cureus_manuscript.docx")
    doc.save(out)

    # ---- checks against the author guidelines --------------------------------------------------
    problems = []
    abstract = "\n".join(plain["Abstract"])
    title = plain["Title"][0]
    kws = [k.strip() for k in plain["Keywords"][0].split(";")]
    if len(abstract) > 3500:
        problems.append("abstract longer than 3,500 characters")
    if not 5 <= len(kws) <= 10 or any(len(k.split()) > 4 for k in kws):
        problems.append("keywords: need 5-10, each at most four words")
    if title.endswith(".") or re.search(r"\b[A-Z]{2,}\b", title):
        problems.append("title has an acronym or a final period")
    if nfig + ntab > 25:
        problems.append("more than 25 media items")
    unused = sorted(set(REFS) - set(cite_order))
    if unused:
        problems.append("references never cited: " + ", ".join(unused))
    body_fields = ["Abstract", "Introduction", "Materials and Methods", "Results and Discussion", "Conclusion"]
    for f in body_fields:
        for t in plain[f]:
            stray = re.sub(r"\[\d+(?:[-,]\d+)*\]", "", t)
            if "[" in stray or "]" in stray:
                problems.append("square bracket outside a citation in %s: %s" % (f, t[:60]))
            if re.search(r"\?\?|\\[a-zA-Z]+", t):
                problems.append("leftover LaTeX in %s: %s" % (f, t[:60]))
    if any(re.search(r"\[\d", t) for f in ("Abstract", "Conclusion") for t in plain[f]):
        problems.append("citation in abstract or conclusion")
    words = sum(len(t.split()) for f in body_fields[1:] for t in plain[f])
    print("title: %d characters | abstract: %d characters | keywords: %d" % (len(title), len(abstract), len(kws)))
    print("figures: %d | tables: %d | references: %d | numbers filled in: %d | body words: about %d"
          % (nfig, ntab, len(refs), len(used_res), words))
    print("wrote", os.path.relpath(out, ROOT))
    if problems:
        print("PROBLEMS:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("all guideline checks passed")


if __name__ == "__main__":
    main()
