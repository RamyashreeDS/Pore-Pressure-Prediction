"""Build the Word version of the paper on the conference (IEEE) Word template.

Text lives in paper/docx_content.py. Every number in it is a {{key}} filled from
the results files here, every table is built from results CSVs, and references
come from paper/references.bib (all checked against Crossref).

Usage: python 10_build_docx.py [--anon]
"""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys

import numpy as np
import pandas as pd
import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

from common import FIG_DIR, RESULTS_DIR, ROOT

TEMPLATE = ROOT.parent / "word_build" / "template_transitional.docx"
CONTENT = ROOT / "paper" / "docx_content.py"
BIB = ROOT / "paper" / "references.bib"
GEN = ROOT / "paper" / "generated" / "numbers.tex"

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV"]
NAME = {"mean": "Training mean", "eaton": "Eaton (fitted n)", "eaton_g": "Eaton, fitted trend",
        "ridge": "Ridge", "rf": "Random forest", "xgb": "XGBoost", "xgbwin": "XGBoost, 16 m window",
        "mlp": "MLP", "cnn": "CNN, 16 m window", "avg": "Average of RF, XGB, MLP, CNN"}


# ----------------------------------------------------------------- numbers
def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def load_numbers():
    N = {}
    for line in GEN.read_text().splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", line)
        if m:
            N[m.group(1)] = m.group(2).replace("$<$", "<")
    pooled = pd.read_csv(RESULTS_DIR / "table_pooled.csv")
    summ = pd.read_csv(RESULTS_DIR / "table_per_well_summary.csv")
    for _, r in pooled.iterrows():
        N[f"r2_{r.features}_{r.protocol}_{r.model}"] = f"{r.r2:.3f}"
        N[f"rmse_{r.features}_{r.protocol}_{r.model}"] = f"{r.rmse:.0f}"
    for _, r in summ.iterrows():
        N[f"med_{r.features}_{r.protocol}_{r.model}"] = f"{r.r2_median:.3f}"
        N[f"neg_{r.features}_{r.protocol}_{r.model}"] = f"{int(r.wells_r2_below_0)}"
    for level, f in [("w", "table_paired_tests.csv"), ("g", "table_paired_tests_groups.csv")]:
        t = pd.read_csv(RESULTS_DIR / f)
        for _, r in t.iterrows():
            key = f"{level}{r.family[0]}_" + re.sub(r"[^a-z0-9]+", "_", r.comparison.lower()).strip("_")
            N[key + "_d"] = f"{r.mean_rmse_diff:.0f}"
            N[key + "_ad"] = f"{abs(r.mean_rmse_diff):.0f}"
            N[key + "_lo"] = f"{r.ci_lo:.0f}"
            N[key + "_hi"] = f"{r.ci_hi:.0f}"
            N[key + "_p"] = fmt_p(r.wilcoxon_p)
            N[key + "_holm"] = fmt_p(r.holm_p)
            N[key + "_k"] = f"{int(r.wells_improved)}"
            N[key + "_n"] = f"{int(r.n_wells)}"
    for model, suf in [("xgb", ""), ("rf", "_rf")]:
        j = json.loads((RESULTS_DIR / f"shap_rank_stability{suf}.json").read_text())
        N[f"shap_{model}_tau"] = f"{j['kendall_tau_mean']:.2f}"
        N[f"shap_{model}_taumin"] = f"{j['kendall_tau_min']:.2f}"
        N[f"shap_{model}_hptop"] = f"{j['top_feature_counts'].get('hp', 0)}"
        g = pd.read_csv(RESULTS_DIR / f"shap_group_importance{suf}.csv", index_col=0)
        share = g.div(g.sum(axis=1), axis=0).mean() * 100
        for c, v in share.items():
            N[f"shap_{model}_{c.split(' ')[0]}"] = f"{v:.0f}"
    a = pd.read_csv(RESULTS_DIR / "shap_fold_importance.csv", index_col=0).mean()
    b = pd.read_csv(RESULTS_DIR / "shap_fold_importance_rf.csv", index_col=0).mean()
    from scipy import stats
    N["shap_xgb_rf_tau"] = f"{stats.kendalltau(a.rank(), b.rank()).statistic:.2f}"
    return N


# ----------------------------------------------------------------- references
def parse_bib():
    entries = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", BIB.read_text(), re.S):
        kind, key, body = m.group(1), m.group(2).strip(), m.group(3)
        fields = {k.lower(): v for k, v in re.findall(r"(\w+)\s*=\s*\{(.*?)\},?\s*$", body, re.M)}
        entries[key] = (kind, fields)
    return entries


def clean(s):
    s = re.sub(r"\\textsubscript\{(.*?)\}", r"\1", s)
    s = s.replace("\\&", "&").replace("{", "").replace("}", "").replace("--", "–")
    s = s.replace("\\'e", "é").replace("\\o", "ø").replace("&amp;", "&")
    return s


def initials(name):
    if "," not in name:
        return name.strip()
    last, first = [x.strip() for x in name.split(",", 1)]
    ini = " ".join(p[0] + "." for p in re.split(r"[\s\-]+", first) if p and p[0].isalpha())
    return f"{ini} {last}".strip()


def format_ref(kind, f):
    names = [initials(clean(a)) for a in f.get("author", "").split(" and ") if a.strip()]
    if len(names) > 6:
        au = names[0] + " et al."
    elif len(names) > 2:
        au = ", ".join(names[:-1]) + ", and " + names[-1]
    else:
        au = " and ".join(names)
    title = clean(f.get("title", ""))
    venue = clean(f.get("journal") or f.get("booktitle") or "")
    parts = [f"{au}, “{title},”"]
    if kind == "inproceedings":
        parts.append(f"in *{venue}*,")
    else:
        parts.append(f"*{venue}*,")
    if f.get("volume"):
        parts.append(f"vol. {f['volume']},")
    if f.get("number"):
        parts.append(f"no. {f['number']},")
    pages = clean(f.get("pages", ""))
    if pages:
        parts.append(f"pp. {pages}," if "–" in pages else f"Art. no. {pages},")
    if f.get("note"):
        parts.append(clean(f["note"]) + ",")
    parts.append(f"{f.get('year', '')}.")
    if f.get("doi"):
        parts.append(f"doi: {f['doi']}.")
    return " ".join(parts)


# ----------------------------------------------------------------- inline text
TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|_\{.+?\}|\^\{.+?\})")


def add_runs(par, text, size=None, bold=None):
    for piece in TOKEN.split(text):
        if not piece:
            continue
        if piece.startswith("**"):
            r = par.add_run(piece[2:-2]); r.bold = True
        elif piece.startswith("*"):
            r = par.add_run(piece[1:-1]); r.italic = True
        elif piece.startswith("_{"):
            r = par.add_run(piece[2:-1]); r.font.subscript = True
        elif piece.startswith("^{"):
            r = par.add_run(piece[2:-1]); r.font.superscript = True
        else:
            r = par.add_run(piece)
        if size:
            r.font.size = Pt(size)
        if bold is not None and not piece.startswith("**"):
            r.bold = bold


# ----------------------------------------------------------------- tables from results
def tables(N):
    T = {}
    T["dataset"] = (["Feature", "Description", "Unit", "Source"], [
        ["TVD", "True vertical depth", "m", "Supplied"],
        ["GR", "Gamma ray", "API", "Measured log"],
        ["DT", "Compressional sonic slowness", "µs/ft", "Measured log"],
        ["DT_{NCT}", "Normal-compaction trend for DT", "µs/ft", "Interpreter (per well)"],
        ["SPHI", "Sonic porosity", "v/v", "Supplied, from DT"],
        ["RHOB", "Bulk density", "g/cm^{3}", "Measured log"],
        ["log RES", "Deep resistivity, log_{10}", "ohm·m", "Measured log"],
        ["HP", "Hydrostatic pressure", "psi", "Supplied, computed"],
        ["OB", "Overburden stress", "psi", "Supplied, computed"],
        ["Eaton ratio", "(DT/DT_{NCT})^{3}", "–", "This study"],
        ["HP gradient", "HP / TVD", "psi/ft", "This study"],
        ["OB gradient", "OB / TVD", "psi/ft", "This study"],
        ["Pore pressure", "Interpreted curve (target)", "psi", "Interpreter (per well)"],
    ], [0.62, 1.33, 0.52, 0.93])

    pooled = pd.read_csv(RESULTS_DIR / "table_pooled.csv")
    summ = pd.read_csv(RESULTS_DIR / "table_per_well_summary.csv")
    pa = pooled[pooled.features == "all"].set_index(["protocol", "model"])
    sa = summ[summ.features == "all"].set_index(["protocol", "model"])
    rows = []
    for m in ["mean", "eaton", "ridge", "rf", "xgb", "xgbwin", "mlp", "cnn", "avg"]:
        def g(p, frame, col):
            try:
                v = frame.loc[(p, m), col]
                return "–" if pd.isna(v) else f"{v:.3f}".replace("-0.000", "0.000")
            except KeyError:
                return "–"
        rows.append([NAME[m].replace(", 16 m window", " (window)").replace("Average of RF, XGB, MLP, CNN", "Average (4 models)"),
                     g("random", pa, "r2"), g("random", sa, "r2_median"),
                     g("lowo", pa, "r2"), g("lowo", sa, "r2_median"),
                     g("logo", pa, "r2"), g("logo", sa, "r2_median"),
                     g("blind", pa, "r2")])
    T["protocols"] = (["Model", "Random pool.", "Random med.", "LOWO pool.", "LOWO med.",
                       "Group pool.", "Group med.", "Holdout pool."], rows,
                      [0.98, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.36])

    def tests_table(csv, fams, labels):
        t = pd.read_csv(RESULTS_DIR / csv)
        rows = []
        for fam in fams:
            g = t[t.family.str[0] == fam]
            if g.empty:
                continue
            rows.append(["#" + labels[fam], "", "", "", "", ""])
            for _, r in g.iterrows():
                lab = r.comparison
                for k, v in {"_raw": " (uncapped)", "xgbwin": "XGB window", "eaton_g": "Eaton (fitted trend)",
                             "eaton": "Eaton", "avg": "Average", "cnn": "CNN", "mlp": "MLP", "xgb": "XGBoost",
                             "rf": "RF", "ridge": "Ridge", "depthstress": "depth+stress", "nointerp": "no NCT"}.items():
                    lab = lab.replace(k, v)
                lab = lab.replace(" - ", " − ").replace(": all", ": all")
                rows.append([lab, f"{r.mean_rmse_diff:.0f}", f"[{r.ci_lo:.0f}, {r.ci_hi:.0f}]",
                             fmt_p(r.wilcoxon_p), fmt_p(r.holm_p), f"{int(r.wells_improved)}/{int(r.n_wells)}"])
        return rows
    lab = {"A": "(A) Machine learning model vs. Eaton (capped outputs)",
           "E": "(E) Uncapped outputs vs. Eaton",
           "F": "(F) Window or architecture?",
           "B": "(B) Physics vs. raw feature set",
           "C": "(C) DT_{NCT}-free inputs vs. Eaton with fitted trend",
           "D": "(D) With vs. without DT_{NCT}",
           "G": "(G) All inputs vs. depth only / depth + stress"}
    hdr = ["Comparison", "ΔRMSE", "95% CI", "p", "p_{Holm}", "Better"]
    w = [1.14, 0.48, 0.62, 0.38, 0.4, 0.38]
    T["tests_models"] = (hdr, tests_table("table_paired_tests.csv", ["A", "E", "F"], lab), w)
    T["tests_features"] = (hdr, tests_table("table_paired_tests.csv", ["B", "D", "G", "C"], lab), w)
    T["tests_groups"] = (hdr, tests_table("table_paired_tests_groups.csv", ["A", "E", "F", "D"], lab), w)

    pw = pd.read_csv(RESULTS_DIR / "table_per_well.csv")
    pw = pw[(pw.protocol == "lowo") & (pw.features == "all")]
    r2 = pw.pivot(index="well", columns="model", values="r2")
    ws = pd.read_csv(RESULTS_DIR / "well_summary.csv", index_col=0)
    rows = []
    cols = ["eaton", "rf", "xgb", "xgbwin", "mlp", "cnn", "avg"]
    cols = [c for c in cols if c in r2.columns]
    for wl in r2.sort_values("avg").index:
        rows.append([wl.title() + ("*" if ws.loc[wl, "blind"] else ""), f"{int(ws.loc[wl, 'n'])}"] +
                    [("<−10" if r2.loc[wl, c] < -10 else f"{r2.loc[wl, c]:.2f}") for c in cols])
    short = {"eaton": "Eaton", "rf": "RF", "xgb": "XGB", "xgbwin": "XGBw", "mlp": "MLP", "cnn": "CNN", "avg": "Avg."}
    T["perwell"] = (["Well", "n"] + [short[c] for c in cols], rows,
                    [1.0, 0.36] + [round(2.04 / len(cols), 3)] * len(cols))

    b = pd.read_csv(RESULTS_DIR / "table_by_depth_regime.csv")
    rows = []
    bm = [c for c in ["eaton", "rf", "xgb", "xgbwin", "mlp", "cnn", "avg"] if c in b.columns]
    for _, r in b.iterrows():
        rows.append([r.level, f"{int(r.n)}"] + [f"{r[c]:.0f}" for c in bm])
    T["bands"] = (["Subset", "n"] + [short[c] for c in bm], rows, [0.82, 0.42] + [round(2.16 / len(bm), 3)] * len(bm))

    d = pd.read_csv(RESULTS_DIR / "dst_check.csv")
    rows = []
    for _, r in d.iterrows():
        e = r.eaton_g if r.features == "nointerp" else r.eaton
        rows.append(["no NCT" if r.features == "nointerp" else "physics", f"{r.tvd:.0f}", f"{r.dst:.0f}",
                     f"{r.dst_over_hp:.2f}", f"{r.label:.0f}", f"{e:.0f}", f"{r.xgb:.0f}", f"{r.cnn:.0f}"])
    T["dst"] = (["Inputs", "TVD (m)", "DST", "DST/HP", "Label", "Eaton", "XGB", "CNN"], rows,
                [0.5, 0.42, 0.4, 0.42, 0.42, 0.42, 0.4, 0.4])

    sh = []
    for model, suf in [("XGBoost", ""), ("Random forest", "_rf")]:
        g = pd.read_csv(RESULTS_DIR / f"shap_group_importance{suf}.csv", index_col=0)
        s = g.div(g.sum(axis=1), axis=0).mean() * 100
        j = json.loads((RESULTS_DIR / f"shap_rank_stability{suf}.json").read_text())
        sh.append([model, f"{s.iloc[1]:.0f}%", f"{s.iloc[0]:.0f}%", f"{s.iloc[2]:.0f}%",
                   f"{j['kendall_tau_mean']:.2f}", f"{j['top_feature_counts'].get('hp', 0)}/21"])
    T["shap"] = (["Model", "Depth & stress", "Compaction", "Lithology", "Mean τ", "HP top"], sh,
                 [0.85, 0.6, 0.6, 0.5, 0.45, 0.4])
    return T


def fix_widths(tb, widths):
    """Word's fixed layout uses tblW and tblGrid, not only cell widths."""
    tw = int(sum(widths) * 1440)
    tblPr = tb._tbl.tblPr
    w = tblPr.find(qn("w:tblW"))
    if w is None:
        w = OxmlElement("w:tblW"); tblPr.append(w)
    w.set(qn("w:w"), str(tw)); w.set(qn("w:type"), "dxa")
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "43"); e.set(qn("w:type"), "dxa"); mar.append(e)
    old = tblPr.find(qn("w:tblCellMar"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(mar)
    grid = tb._tbl.tblGrid
    for gc, wi in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(wi * 1440)))
    for row in tb.rows:
        for ci, cell in enumerate(row.cells):
            tcPr = cell._tc.get_or_add_tcPr()
            tcw = tcPr.find(qn("w:tcW"))
            if tcw is None:
                tcw = OxmlElement("w:tcW"); tcPr.insert(0, tcw)
            span = int(cell._tc.grid_span)
            tcw.set(qn("w:w"), str(int(sum(widths[ci:ci + span]) * 1440))); tcw.set(qn("w:type"), "dxa")


# ----------------------------------------------------------------- document
def build(anon=False):
    spec = importlib.util.spec_from_file_location("content", CONTENT)
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    N = load_numbers()
    bib = parse_bib()
    T = tables(N)

    blocks = C.BLOCKS
    # numbering of tables / figures in order of appearance; citations in order of first use
    tab_no, fig_no, cite_no = {}, {}, {}
    for b in blocks:
        if b[0] == "table":
            tab_no[b[1]] = ROMAN[len(tab_no)]
        if b[0] == "figure":
            fig_no[b[1]] = len(fig_no) + 1
    def all_text():
        for b in blocks:
            for x in b[1:]:
                if isinstance(x, str):
                    yield x
    for txt in all_text():
        for grp in re.findall(r"\[\[([^\]]+)\]\]", txt):
            for k in grp.split(","):
                k = k.strip()
                if k not in bib:
                    raise KeyError(f"citation key not in bib: {k}")
                cite_no.setdefault(k, len(cite_no) + 1)

    def resolve(txt):
        def num(m):
            k = m.group(1)
            if k not in N:
                raise KeyError(f"number key missing: {k}")
            return N[k]
        txt = re.sub(r"\{\{(\w+)\}\}", num, txt)
        def cites(m):
            ns = sorted(cite_no[k.strip()] for k in m.group(1).split(","))
            out, i = [], 0
            while i < len(ns):
                j = i
                while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
                    j += 1
                out.append(f"[{ns[i]}]" if i == j else (f"[{ns[i]}], [{ns[j]}]" if j == i + 1 else f"[{ns[i]}]–[{ns[j]}]"))
                i = j + 1
            return ", ".join(out)
        txt = re.sub(r"\[\[([^\]]+)\]\]", cites, txt)
        txt = txt.replace("= <0.001", "< 0.001")
        txt = re.sub(r"@tab:(\w+)", lambda m: f"Table {tab_no[m.group(1)]}", txt)
        txt = re.sub(r"@fig:(\w+)", lambda m: f"Fig. {fig_no[m.group(1)]}", txt)
        return txt

    d = docx.Document(str(TEMPLATE))
    body = d.element.body
    kids = list(body.iterchildren())
    sect_title = copy.deepcopy(kids[2].find(qn("w:pPr")).find(qn("w:sectPr")))
    sect_auth = copy.deepcopy(kids[3].find(qn("w:pPr")).find(qn("w:sectPr")))
    sect_body = copy.deepcopy(kids[98].find(qn("w:pPr")).find(qn("w:sectPr")))
    tblpr = copy.deepcopy(kids[75].find(qn("w:tblPr")))
    for el in kids[:-1]:
        body.remove(el)

    def attach_sect(par, sect, cols=None):
        s = copy.deepcopy(sect)
        if cols is not None:
            c = s.find(qn("w:cols"))
            c.set(qn("w:num"), str(cols)); c.set(qn("w:space"), "216")
        par._p.get_or_add_pPr().append(s)

    p = d.add_paragraph(style="paper title")
    add_runs(p, resolve(C.TITLE))
    p = d.add_paragraph(style="Author")
    attach_sect(p, sect_title)

    p = d.add_paragraph(style="Author")
    p.paragraph_format.space_before = Pt(0)
    authors = C.ANON_AUTHORS if anon else C.AUTHORS
    for i, lines in enumerate(authors):
        for j, line in enumerate(lines):
            r = p.add_run(line)
            if j == 0:
                r.italic = False
            if j < len(lines) - 1:
                r.add_break()
        if i < len(authors) - 1:
            p.add_run().add_break(WD_BREAK.COLUMN)
    attach_sect(p, sect_auth, cols=len(authors))

    last = None
    for b in blocks:
        kind = b[0]
        if kind == "abstract":
            last = p = d.add_paragraph(style="Abstract")
            r = p.add_run("Abstract—"); r.italic = True
            add_runs(p, resolve(b[1]))
        elif kind == "keywords":
            last = p = d.add_paragraph(style="Keywords")
            r = p.add_run("Keywords—"); r.italic = True
            add_runs(p, resolve(b[1]))
        elif kind in ("h1", "h2", "h5"):
            style = {"h1": "Heading 1", "h2": "Heading 2", "h5": "Heading 5"}[kind]
            last = p = d.add_paragraph(style=style)
            add_runs(p, resolve(b[1]))
        elif kind == "p":
            last = p = d.add_paragraph(style="Body Text")
            add_runs(p, resolve(b[1]))
        elif kind == "bullet":
            last = p = d.add_paragraph(style="bullet list")
            add_runs(p, resolve(b[1]))
        elif kind == "eq":
            last = p = d.add_paragraph(style="equation")
            p.add_run("\t")
            add_runs(p, resolve(b[1]))
            p.add_run(f"\t({b[2]})")
            for r_ in p.runs:          # the template's equation style uses the Symbol font
                r_.font.name = "Times New Roman"
                rf = r_._r.get_or_add_rPr().get_or_add_rFonts()
                for att in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                    rf.set(qn(att), "Times New Roman")
        elif kind == "figure":
            _, key, path, caption, width = b
            last = p = d.add_paragraph(style="Body Text")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0)
            p.add_run().add_picture(str(path), width=Inches(width))
            last = c = d.add_paragraph(style="figure caption")
            add_runs(c, resolve(caption))
        elif kind == "table":
            _, key, caption = b
            hdr, rows, widths = T[key]
            c = d.add_paragraph(style="table head")
            add_runs(c, resolve(caption))
            tb = d.add_table(rows=1 + len(rows), cols=len(hdr))
            tb.alignment = WD_TABLE_ALIGNMENT.CENTER
            old = tb._tbl.tblPr
            tb._tbl.replace(old, copy.deepcopy(tblpr))
            for i, h in enumerate(hdr):
                cell = tb.rows[0].cells[i]
                cell.width = Inches(widths[i])
                cp = cell.paragraphs[0]; cp.style = d.styles["table col head"]
                add_runs(cp, h, size=7)
            for ri, row in enumerate(rows, start=1):
                section_row = row[0].startswith("#")
                if section_row:
                    merged = tb.rows[ri].cells[0].merge(tb.rows[ri].cells[-1])
                    cp = merged.paragraphs[0]; cp.style = d.styles["table copy"]
                    add_runs(cp, row[0][1:], size=7)
                    for r_ in cp.runs:
                        r_.italic = True
                    continue
                for ci, val in enumerate(row):
                    cell = tb.rows[ri].cells[ci]
                    cell.width = Inches(widths[ci])
                    cp = cell.paragraphs[0]; cp.style = d.styles["table copy"]
                    if ci > 0:
                        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    add_runs(cp, val, size=7)
            fix_widths(tb, widths)
            last = d.add_paragraph(style="Body Text")   # small gap after the table
            last.paragraph_format.space_after = Pt(0)
        elif kind == "refs":
            for k, n in sorted(cite_no.items(), key=lambda kv: kv[1]):
                kind_b, f = bib[k]
                last = p = d.add_paragraph(style="references")
                add_runs(p, format_ref(kind_b, f))
        else:
            raise ValueError(kind)
    attach_sect(last, sect_body)
    out = ROOT / "paper" / ("aicconf_anonymous.docx" if anon else "aicconf_revision.docx")
    d.save(str(out))
    unused = sorted(set(bib) - set(cite_no))
    print(f"wrote {out.name}: {len(tab_no)} tables, {len(fig_no)} figures, {len(cite_no)} references"
          f" (not cited: {', '.join(unused) or 'none'})")


if __name__ == "__main__":
    build(anon="--anon" in sys.argv)
