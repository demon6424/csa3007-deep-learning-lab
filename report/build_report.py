"""Build the CSA3007 lab record PDF from the five experiment folders.

Every number in the report is read from expN_*/metrics.json. The code listing is read
from each notebook's code cells. Usage:

    python report/build_report.py [--root ROOT] [--repo-url URL] [--out PDF]

ROOT defaults to $LAB_ROOT or the parent folder of this script's folder.
"""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import nbformat
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle, CondPageBreak)

STUDENT = "Saksham Singh"
REG_NO = "24BAI10949"
COURSE = "CSA3007 Deep Learning"
UNIVERSITY = "VIT Bhopal"
DEFAULT_REPO = "https://github.com/demon6424/csa3007-deep-learning-lab"

PAGE_W, PAGE_H = A4
MARGIN_L = MARGIN_R = 18 * mm
MARGIN_T = 20 * mm
MARGIN_B = 18 * mm
FRAME_W = PAGE_W - MARGIN_L - MARGIN_R
FRAME_H = PAGE_H - MARGIN_T - MARGIN_B

CODE_FONT = "Courier"
CODE_SIZE = 7.5
CODE_PAD = 4
CONT = "\u00bb "  # continuation marker for wrapped code lines (in Courier's charset)

BANNED = ["robust", "powerful", "state-of-the-art", "seamless", "leverage", "delve"]
GRID = colors.HexColor("#808080")
HEAD_BG = colors.HexColor("#d9d9d9")
CODE_BG = colors.HexColor("#f2f2f2")

# ---------------------------------------------------------------- text helpers

ASCII_MAP = {"\u2014": ", ", "\u2013": "-", "\u2212": "-", "\u2192": "->", "\u2190": "<-",
             "\u2264": "<=", "\u2265": ">=", "\u2248": "~", "\u2018": "'", "\u2019": "'",
             "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u2022": "*",
             "\u2713": "yes", "\u2717": "no", "\u2260": "!=", "\u03b1": "alpha",
             "\u03bb": "lambda", "\u03b7": "eta", "\u2208": "in"}

PROSE_LOG = []  # every prose string, checked for dashes and banned words at the end


def clean(text):
    """Map characters the standard PDF fonts cannot draw to plain ASCII."""
    text = str(text)
    text = re.sub(r"(\d)\s*[\u2013\u2014]\s*(\d)", r"\1 to \2", text)
    out = []
    for ch in text:
        if ch in ASCII_MAP:
            out.append(ASCII_MAP[ch])
            continue
        try:
            ch.encode("cp1252")
            out.append(ch)
        except UnicodeEncodeError:
            out.append("?")
    return "".join(out)


def prose(text):
    """Clean, escape and log a prose string for a Paragraph."""
    t = clean(text)
    PROSE_LOG.append(t)
    return escape(t)


def pct(v):
    return f"{100 * float(v):.2f}%"


def f4(v):
    t = f"{float(v):.4f}"
    return "0.0000" if t == "-0.0000" else t


def dollars(v):
    v = float(v)
    sign = "-" if v < 0 else ""
    return f"{sign}${abs(round(v)):,}"


def secs(v):
    return f"{float(v):.1f}\u00a0s"


def integer(v):
    return f"{int(v):,}"


PCT_KEYS = ("accuracy", "acc", "precision", "recall", "f1", "auc", "specificity",
            "sensitivity", "ap", "average_precision", "balanced_accuracy", "within",
            "macro", "weighted", "rate", "top")
FOUR_KEYS = ("loss", "mae", "mse", "rmse", "r2", "mape", "error", "kappa", "mcc")


def key_kind(key):
    """Guess how a value should be printed from its key name."""
    k = str(key).lower()
    if "dollar" in k or k.endswith("_usd"):
        return "dollars"
    if "time" in k or k.endswith("_seconds") or k.endswith("_s") or "seconds" in k:
        return "secs"
    if "param" in k or k.startswith("n_") or "count" in k or "epoch" in k or \
            k in ("support", "units", "batch_size", "tp", "tn", "fp", "fn"):
        return "int"
    if "dropout" in k or "factor" in k or "threshold" in k:
        return "g"
    if "lr" == k or "learning_rate" in k or k.endswith("_lr") or k == "min_lr":
        return "g"
    toks = re.split(r"[_\s\-]+", k)
    if any(t in FOUR_KEYS for t in toks) or k in FOUR_KEYS:
        return "f4"
    if any(t in PCT_KEYS for t in toks) or any(p in k for p in ("accuracy", "precision",
                                                                    "recall", "f1")):
        return "pct"
    return "auto"


def fmt(key, v):
    """Format a value for a table cell or sentence using the rounding rules."""
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (list, tuple)):
        return ", ".join(fmt(key, x) for x in v)
    if isinstance(v, dict):
        return "; ".join(f"{label(k)} {fmt(k, x)}" for k, x in v.items())
    if isinstance(v, str):
        return v
    k = str(key).lower()
    toks = re.split(r"[_\s\-]+", k)
    if "index" in toks or "id" in toks or k in ("index", "row", "test_row"):
        return str(int(v)) if float(v).is_integer() else str(v)
    if "pct" in toks or "percent" in toks:
        return f"{float(v):.2f}%"
    if "prob" in k or "probability" in k or re.match(r"^p_\w+", k):
        return f4(v)
    kind = key_kind(key)
    if kind == "dollars":
        return dollars(v)
    if kind == "secs":
        return secs(v)
    if kind == "int" and float(v).is_integer():
        return integer(v)
    if kind == "g":
        return f"{float(v):g}"
    if kind == "f4":
        return f4(v)
    if kind == "pct" and -1 <= float(v) <= 1:
        return pct(v)
    if isinstance(v, int) or float(v).is_integer():
        return integer(v)
    av = abs(float(v))
    if av != 0 and (av < 1e-3 or av >= 1e6):
        return f"{float(v):.3g}"
    return f4(v)


LABELS = {"f1": "F1 score", "auc": "ROC AUC", "mae": "MAE", "rmse": "RMSE", "mse": "MSE",
          "r2": "R2 score", "lr": "Learning rate", "ap": "Average precision",
          "mae_dollars": "MAE (dollars)", "rmse_dollars": "RMSE (dollars)",
          "tp": "True positives", "tn": "True negatives", "fp": "False positives",
          "fn": "False negatives", "n_total": "Total samples", "n_train": "Training samples",
          "n_val": "Validation samples", "n_test": "Test samples",
          "n_features": "Input features", "n_classes": "Classes",
          "max_epochs": "Max epochs", "batch_size": "Batch size", "min_lr": "Min LR"}
UPPER = {"mae", "rmse", "mse", "lr", "auc", "roc", "tfidf", "id", "mape", "r2", "relu",
         "sgd", "mlp", "ann"}


def lname(key):
    """Label for use inside a sentence: lower case except acronyms."""
    t = label(key)
    return " ".join(w if w.isupper() and len(w) > 1 else w.lower() for w in t.split())


def hp_fmt(key, v):
    """Hyperparameter values: floats in short general form."""
    if isinstance(v, float) and not isinstance(v, bool) and key_kind(key) not in (
            "dollars", "secs"):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return ", ".join(hp_fmt(key, x) for x in v)
    return fmt(key, v)


def label(key):
    k = str(key)
    if k.lower() in LABELS:
        return LABELS[k.lower()]
    words = re.split(r"[_\s]+", k)
    out = []
    for i, w in enumerate(words):
        if w.lower() in UPPER:
            out.append(w.upper())
        elif i == 0:
            out.append(w[:1].upper() + w[1:])
        else:
            out.append(w)
    return " ".join(out)


# ---------------------------------------------------------------- styles

SS = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=SS["Normal"], fontName="Helvetica", fontSize=9.5,
                      leading=13, spaceAfter=4)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10, spaceAfter=0)
SMALL_B = ParagraphStyle("smallb", parent=SMALL, fontName="Helvetica-Bold")
CAPTION = ParagraphStyle("cap", parent=BODY, fontSize=8.5, leading=11,
                         textColor=colors.HexColor("#333333"), alignment=TA_CENTER,
                         spaceBefore=2, spaceAfter=10, fontName="Helvetica-Oblique")
H1 = ParagraphStyle("h1", parent=SS["Heading1"],
                    keepWithNext=1, fontName="Helvetica-Bold", fontSize=15,
                    leading=19, spaceAfter=8, spaceBefore=0)
H2 = ParagraphStyle("h2", parent=SS["Heading2"],
                    keepWithNext=1, fontName="Helvetica-Bold", fontSize=11.5,
                    leading=15, spaceBefore=10, spaceAfter=5)
H3 = ParagraphStyle("h3", parent=BODY,
                    keepWithNext=1, fontName="Helvetica-Bold", fontSize=9.5,
                    spaceBefore=6, spaceAfter=3)
HEADER_LINE = ParagraphStyle("hl", parent=BODY, fontSize=10, leading=14, spaceAfter=2)
CELL_TAG = ParagraphStyle("tag", parent=SMALL, fontName="Courier-Bold", fontSize=7.5,
                          textColor=colors.HexColor("#555555"), spaceBefore=5, spaceAfter=1)
CODE = ParagraphStyle("code", fontName=CODE_FONT, fontSize=CODE_SIZE, leading=9.2,
                      backColor=CODE_BG, borderColor=colors.HexColor("#b0b0b0"),
                      borderWidth=0.4, borderPadding=CODE_PAD, leftIndent=CODE_PAD,
                      rightIndent=CODE_PAD, spaceBefore=2, spaceAfter=6)

CODE_CHARS = int((FRAME_W - 4 * CODE_PAD - 2) / (0.6 * CODE_SIZE))


def P(text, style=BODY):
    return Paragraph(prose(text), style)


def table(rows, col_fracs, header=True, bold_last=False, font=8):
    """Black and gray table with wrapping Paragraph cells that fills the frame."""
    st = ParagraphStyle("c", parent=SMALL, fontSize=font, leading=font + 2)
    stb = ParagraphStyle("cb", parent=st, fontName="Helvetica-Bold")
    data = []
    for i, r in enumerate(rows):
        bold = (header and i == 0) or (bold_last and i == len(rows) - 1)
        data.append([Paragraph(prose(c), stb if bold else st) for c in r])
    total = sum(col_fracs)
    widths = [FRAME_W * f / total for f in col_fracs]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    style = [("GRID", (0, 0), (-1, -1), 0.4, GRID),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), HEAD_BG))
    if bold_last:
        style.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#efefef")))
    t.setStyle(TableStyle(style))
    return t


def kv_table(pairs, fracs=(1, 2)):
    rows = [["Item", "Value"]] + [[a, b] for a, b in pairs]
    return table(rows, list(fracs))


def numbered(items):
    return ListFlowable([ListItem(P(s), leftIndent=14, value=i + 1)
                         for i, s in enumerate(items)],
                        bulletType="1", bulletFontName="Helvetica", bulletFontSize=9.5,
                        leftIndent=14, spaceAfter=4)


def bullets(items):
    return ListFlowable([ListItem(P(s), leftIndent=12) for s in items], bulletType="bullet",
                        start="-", bulletFontName="Helvetica", bulletFontSize=9.5,
                        leftIndent=12, spaceAfter=4)


# ---------------------------------------------------------------- code listing

def wrap_code_line(line, width):
    """Split a long code line into pieces; continuation pieces start with CONT."""
    line = line.expandtabs(4).rstrip()
    if len(line) <= width:
        return [line]
    indent = len(line) - len(line.lstrip(" "))
    pieces, first = [], True
    while line:
        room = width if first else width - indent - len(CONT)
        room = max(room, 20)
        if len(line) <= room:
            chunk, line = line, ""
        else:
            cut = line.rfind(" ", int(room * 0.6), room)
            if cut <= 0:
                cut = room
            chunk, line = line[:cut], line[cut:].lstrip(" ")
        pieces.append(chunk if first else " " * indent + CONT + chunk)
        first = False
    return pieces


def code_flowables(nb_path):
    nb = nbformat.read(str(nb_path), as_version=4)
    out, n = [], 0
    for cell in nb.cells:
        if cell.cell_type != "code" or not cell.source.strip():
            continue
        n += 1
        num = cell.get("execution_count") or n
        lines = []
        for raw in clean(cell.source).split("\n"):
            lines.extend(wrap_code_line(raw, CODE_CHARS))
        out.append(CondPageBreak(min(60, 20 + 9.2 * len(lines))))
        out.append(Paragraph(f"In [{num}]:", CELL_TAG))
        out.append(Preformatted("\n".join(lines), CODE))
    return out, n


# ---------------------------------------------------------------- images

MAX_IMG_H = FRAME_H * 0.78


def image_block(path, caption):
    ir = ImageReader(str(path))
    pw, ph = ir.getSize()
    nat_w = pw * 72.0 / 200.0  # screenshots are saved at 200 dpi
    w = min(FRAME_W, nat_w * 1.3)
    h = w * ph / pw
    if h > MAX_IMG_H:
        h = MAX_IMG_H
        w = h * pw / ph
    img = Image(str(path), width=w, height=h)
    img.hAlign = "CENTER"
    return KeepTogether([img, Paragraph(prose(caption), CAPTION)])


# ---------------------------------------------------------------- page decoration

def make_on_page(repo_url):
    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawRightString(PAGE_W - MARGIN_R, PAGE_H - 12 * mm, REG_NO)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(MARGIN_L, PAGE_H - 12 * mm, f"{COURSE} Lab Record")
        canvas.setStrokeColor(GRID)
        canvas.setLineWidth(0.4)
        canvas.line(MARGIN_L, PAGE_H - 13.8 * mm, PAGE_W - MARGIN_R, PAGE_H - 13.8 * mm)
        canvas.line(MARGIN_L, 12.5 * mm, PAGE_W - MARGIN_R, 12.5 * mm)
        canvas.setFillColor(colors.black)
        canvas.setFont("Helvetica", 9)
        canvas.drawCentredString(PAGE_W / 2, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()
    return on_page


# ---------------------------------------------------------------- metrics helpers

def primary_metric(hist):
    """First non-loss metric that has a validation twin in the history."""
    for k in hist:
        if k.startswith("val_") or k in ("loss", "lr", "learning_rate"):
            continue
        if "val_" + k in hist:
            return k
    return None


def higher_is_better(metric):
    return key_kind(metric) == "pct"


def metric_value_text(metric, v):
    return fmt(metric, v)


def metric_name(sanity):
    """Readable metric name for prose, e.g. 'test accuracy of best config' -> 'test accuracy'."""
    return str(sanity.get("metric", "")).replace(" of best config", "").strip()


def target_kind(sanity):
    """Pick a formatter key from the sanity target's metric description."""
    m = str(sanity.get("metric", "")).lower().replace("r^2", "r2").replace("r\u00b2", "r2")
    for k in ("dollar", "mae", "rmse", "r2", "loss", "accuracy", "f1", "auc", "recall",
              "precision"):
        if k in m:
            return "mae_dollars" if k == "dollar" else k
    return m


def lr_sentence(tr, hp=None):
    changes = tr.get("lr_changes") or []
    init = tr.get("initial_lr")
    if init is None:
        return None
    if hp is not None and hp.get("reduce_lr") is None and not changes:
        return (f"No learning-rate schedule was used, so the learning rate stayed at "
                f"{init:g} for the whole run.")
    if not changes:
        return (f"The learning rate stayed at {init:g} for the whole run, so "
                f"ReduceLROnPlateau never lowered it.")
    parts = [f"epoch {c['epoch']} (to {float(c['lr']):g})" for c in changes]
    times = {1: "once", 2: "twice"}.get(len(changes), f"{len(changes)} times")
    return (f"The learning rate started at {init:g} and was reduced {times}: at "
            + ", ".join(parts) + f". The final learning rate was {tr['final_lr']:g}.")


def history_facts(m):
    tr = m.get("training") or {}
    h = tr.get("history") or {}
    metric = primary_metric(h)
    return tr, h, metric


# ---------------------------------------------------------------- sections

def dataset_section(m):
    d = m.get("dataset") or {}
    out = [Paragraph("Dataset", H2)]
    if d.get("description"):
        out.append(P(d["description"]))
    pairs = []
    for k in ("name", "source", "n_total", "n_train", "n_val", "n_test", "n_features",
              "n_classes"):
        if d.get(k) is not None:
            pairs.append((label(k), fmt(k, d[k])))
    if d.get("class_names"):
        pairs.append(("Class names", ", ".join(map(str, d["class_names"]))))
    cc = d.get("class_counts")
    if isinstance(cc, dict) and cc:
        pairs.append(("Class counts", ", ".join(f"{k}: {fmt('count', v)}"
                                                for k, v in cc.items())))
    for k, v in d.items():
        if k in ("name", "source", "n_total", "n_train", "n_val", "n_test", "n_features",
                 "n_classes", "class_names", "class_counts", "description"):
            continue
        if v is None or isinstance(v, (list, dict)) and len(str(v)) > 300:
            continue
        pairs.append((label(k), fmt(k, v)))
    out.append(kv_table(pairs, (1, 3)))
    return out


SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


def sample_section(m):
    """Sample dataset rows (or images) written by report/make_samples.py."""
    p = SAMPLES_DIR / f"exp{m.get('experiment')}.json"
    if not p.exists():
        print(f"  warning: missing sample file {p}", file=sys.stderr)
        return []
    with open(p) as f:
        s = json.load(f)
    head = [Paragraph("Sample dataset", H3), P(s["intro"])]
    if s.get("image"):
        blk = image_block(SAMPLES_DIR / s["image"], s.get("caption", ""))
        return [KeepTogether(head + blk._content)]
    t = table([s["columns"]] + s["rows"], s["fracs"], font=7.5)
    return [KeepTogether(head + [t, Spacer(1, 4)])]


def model_section(m):
    md = m.get("model") or {}
    out = [Paragraph("Model architecture", H2)]
    layers = md.get("layers") or []
    has_notes = any(l.get("notes") for l in layers)
    head = ["#", "Layer", "Type", "Units", "Activation", "Parameters"]
    fr = [0.35, 1.6, 1.4, 0.9, 1.0, 1.0]
    if has_notes:
        head.append("Notes")
        fr.append(1.6)
    rows = [head]
    for i, l in enumerate(layers, 1):
        units = l.get("units")
        units = "-" if units is None else (fmt("units", units) if isinstance(units, (int,
                                                                                    float))
                                           else str(units))
        row = [str(i), str(l.get("name", "")), str(l.get("type", "")), units,
               str(l.get("activation") or "-"),
               fmt("params", l.get("params")) if l.get("params") is not None else "-"]
        if has_notes:
            row.append(fmt("notes", l.get("notes")) if l.get("notes") else "")
        rows.append(row)
    tot = ["", "Total parameters", "", "", "", fmt("params", md.get("total_params"))]
    if has_notes:
        tot.append("")
    rows.append(tot)
    out.append(table(rows, fr, bold_last=True))
    extra = []
    if md.get("trainable_params") is not None:
        extra.append(f"Trainable parameters: {fmt('params', md['trainable_params'])}.")
    if md.get("non_trainable_params") is not None:
        extra.append(f"Non-trainable parameters: "
                     f"{fmt('params', md['non_trainable_params'])}.")
    if extra:
        out.append(Spacer(1, 4))
        out.append(P(" ".join(extra)))
    return out


def hyper_section(m):
    hp = m.get("hyperparameters") or {}
    out = [Paragraph("Hyperparameters", H2)]
    pairs = []
    for k, v in hp.items():
        if isinstance(v, dict):
            v = ", ".join(f"{kk} = {hp_fmt(kk, vv)}" for kk, vv in v.items())
        elif v is None:
            v = "not used"
        else:
            v = hp_fmt(k, v)
        pairs.append((label(k), v))
    out.append(kv_table(pairs, (1, 3)))
    return out


def code_section(root, exp_dir, m):
    nb_name = m.get("notebook")
    nb_path = exp_dir / nb_name if nb_name else None
    if not nb_path or not nb_path.exists():
        cands = sorted(exp_dir.glob("*.ipynb"))
        nb_path = cands[0] if cands else None
    out = [Paragraph("Full code", H2)]
    if nb_path is None:
        out.append(P("The notebook file was not found."))
        return out
    flows, n = code_flowables(nb_path)
    out.append(P(f"All {n} code cells of {nb_path.name}, in run order. Lines longer than "
                 f"the page are wrapped and the continued part starts with \u00bb."))
    out.extend(flows)
    return out


def screenshot_section(exp_dir, m):
    out = [Paragraph("Output screenshots", H2)]
    shots = m.get("screenshots") or []
    k = 0
    for s in shots:
        p = exp_dir / s["file"]
        if not p.exists():
            print(f"  warning: missing screenshot {p}", file=sys.stderr)
            continue
        k += 1
        blk = image_block(p, f"Figure {m['experiment']}.{k}: {s.get('caption', '')}")
        if k == 1:  # keep the heading on the same page as the first picture
            blk = KeepTogether([out.pop()] + blk._content)
        out.append(blk)
    if k == 0:
        out.append(P("No screenshots were found."))
    return out


def is_table_list(v):
    return isinstance(v, list) and v and all(isinstance(x, dict) for x in v)


def is_scalar_dict(v):
    return isinstance(v, dict) and v and all(
        isinstance(x, (int, float, str, bool)) or x is None for x in v.values())


def dict_rows_table(items, skip=()):
    cols = []
    for it in items:
        for c in it:
            if c in skip or c in cols:
                continue
            if isinstance(it[c], (list, dict)) and not isinstance(it[c], bool):
                if isinstance(it[c], list) and len(it[c]) > 6:
                    continue
                if isinstance(it[c], dict):
                    continue
            cols.append(c)
    rows = [[label(c) for c in cols]]
    for it in items:
        rows.append([fmt(c, it.get(c)) for c in cols])
    fr = []
    for j, c in enumerate(cols):
        longest = max(len(r[j]) for r in rows[1:]) if len(rows) > 1 else 4
        head_word = max(len(w) for w in rows[0][j].split()) + 1
        fr.append(max(min(longest, 40) + 1, head_word + 2, 5))
    font = 8 if len(cols) <= 7 else (7 if len(cols) <= 10 else 6.3)
    return table(rows, fr, font=font)


def nested_metric_table(name, d):
    """dict of dicts (e.g. per-class report) -> one row per inner dict."""
    scal = {k: v for k, v in d.items() if not isinstance(v, dict)}
    d = {k: v for k, v in d.items() if isinstance(v, dict)}
    cols = []
    for v in d.values():
        for c in v:
            if c not in cols and not isinstance(v[c], (list, dict)):
                cols.append(c)
    rows = [[label(name)] + [label(c) for c in cols]]
    for k, v in d.items():
        rows.append([str(k)] + [fmt(c, v.get(c)) for c in cols])
    for k, v in scal.items():
        if isinstance(v, (int, float)):
            rows.append([str(k)] + [fmt(k, v)] + [""] * (len(cols) - 1))
    return table(rows, [1.6] + [1] * len(cols))


def performance_section(m):
    out = [Paragraph("Performance parameters", H2)]
    tm = m.get("test_metrics") or {}
    rows = [["Test metric", "Value"]]
    nested = []
    for k, v in tm.items():
        if isinstance(v, dict):
            nested.append((k, v))
            continue
        if isinstance(v, list):
            continue
        rows.append([label(k), fmt(k, v)])
    out.append(P("All values below are on the held-out test set, measured once after "
                 "training."))
    out.append(table(rows, [2, 1.3]))
    for k, v in nested:
        out.append(Paragraph(label(k), H3))
        if any(isinstance(x, dict) for x in v.values()):
            out.append(nested_metric_table(k, v))
        else:
            out.append(kv_table([(label(a), fmt(a, b)) for a, b in v.items()], (2, 1.3)))
    b = m.get("baseline")
    if b:
        out.append(Paragraph("Baseline", H3))
        if isinstance(b, dict):
            desc = b.get("description") or b.get("name") or b.get("note")
            if desc:
                out.append(P(desc))
            pairs = [(label(k), fmt(k, v)) for k, v in b.items()
                     if k not in ("description", "name", "note")
                     and not isinstance(v, (dict, list))]
            out.append(kv_table(pairs, (2, 1.3)))
            for k, v in b.items():
                if isinstance(v, dict) and is_scalar_dict(v):
                    out.append(Paragraph(label(k), H3))
                    out.append(kv_table([(label(a), fmt(a, x)) for a, x in v.items()],
                                        (2, 1.3)))
        else:
            out.append(P(str(b)))
    s = m.get("sanity_target")
    if s:
        tk = target_kind(s)
        out.append(Paragraph("Target check", H3))
        pairs = [("Metric", str(s.get("metric"))),
                 ("Target", fmt(tk, s.get("target"))),
                 ("Hard floor", fmt(tk, s.get("hard_floor"))),
                 ("Our value", fmt(tk, s.get("value"))),
                 ("Target met", fmt("x", s.get("met_target"))),
                 ("Floor met", fmt("x", s.get("met_floor")))]
        std = {"metric", "target", "hard_floor", "value", "met_target", "met_floor"}
        for k, v in s.items():
            if k not in std:
                pairs.append((label(k), fmt(k, v)))
        out.append(kv_table(pairs, (2, 1.3)))
    out.extend(extra_tables(m))
    return out


SKIP_EXTRA = {"configs"}  # rendered in the Exp 5 comparison section


def extra_tables(m):
    """Render small tables found in metrics['extra'] generically."""
    ex = m.get("extra") or {}
    out = []
    for k, v in ex.items():
        if k in SKIP_EXTRA and m.get("experiment") == 5:
            continue
        if is_table_list(v) and len(v) <= 40:
            out.append(Paragraph(label(k), H3))
            out.append(dict_rows_table(v, skip=("history",)))
        elif is_matrix(v):
            out.append(Paragraph(label(k), H3))
            out.append(matrix_table(v, (m.get("dataset") or {}).get("class_names")))
        elif isinstance(v, dict) and v and any(isinstance(x, dict) for x in v.values()) \
                and all(is_scalar_dict(x) or not isinstance(x, (dict, list))
                        for x in v.values()) and len(v) <= 30:
            out.append(Paragraph(label(k), H3))
            out.append(nested_metric_table(k, v))
        elif is_scalar_dict(v) and len(v) <= 30:
            out.append(Paragraph(label(k), H3))
            out.append(kv_table([(label(a), fmt(a, x)) for a, x in v.items()], (2, 1.3)))
    scalars = [(label(k), fmt(k, v)) for k, v in ex.items()
               if isinstance(v, (int, float, str)) and not isinstance(v, bool)
               and not ("rule" in k.lower() and m.get("experiment") == 5)
               and len(str(v)) < 200]
    if scalars:
        out.append(Paragraph("Other recorded values", H3))
        out.append(kv_table(scalars, (2, 1.3)))
    return out


def is_matrix(v):
    return (isinstance(v, list) and v and all(isinstance(r, list) for r in v)
            and all(isinstance(x, (int, float)) for r in v for x in r))


def matrix_table(v, names):
    n = len(v)
    names = names if names and len(names) == n else [str(i) for i in range(n)]
    rows = [["True \\ Predicted"] + [str(x) for x in names]]
    for name, r in zip(names, v):
        rows.append([str(name)] + [fmt("count", x) for x in r])
    return table(rows, [1.6] + [1] * len(r))


def how_section(m):
    tr, h, metric = history_facts(m)
    hp = m.get("hyperparameters") or {}
    items = []
    max_ep = hp.get("max_epochs")
    if tr.get("epochs_run") is not None:
        s = f"The model trained for {tr['epochs_run']} epochs"
        if max_ep:
            s += f" out of a maximum of {max_ep}"
        if hp.get("batch_size"):
            s += f", with a batch size of {hp['batch_size']}"
        items.append(s + ".")
    if tr.get("best_epoch") is not None:
        s = f"The best epoch by validation loss was epoch {tr['best_epoch']}"
        if tr.get("best_val_loss") is not None:
            s += f", with a validation loss of {f4(tr['best_val_loss'])}"
        if tr.get("best_val_metric") is not None and metric:
            s += (f" and a validation {lname(metric)} of "
                  f"{fmt(metric, tr['best_val_metric'])}")
        items.append(s + ".")
    es = hp.get("early_stopping")
    if es is None:
        items.append("Early stopping was not used, so training went for the full number "
                     "of epochs and the weights after the last epoch were kept.")
    elif tr.get("early_stopped"):
        pat = es.get("patience") if isinstance(es, dict) else None
        s = "Early stopping fired"
        if pat is not None:
            s += f" after {pat} epochs without improvement in {es.get('monitor', 'val_loss')}"
        items.append(s + ", and the weights from the best epoch were restored.")
    else:
        items.append("Early stopping did not fire, so training ran for all epochs. The "
                     "weights from the best epoch were restored.")
    ls = lr_sentence(tr, hp)
    if ls:
        items.append(ls)
    if tr.get("time_seconds") is not None:
        items.append(f"Training (the fit call only) took {secs(tr['time_seconds'])}.")
    s = m.get("sanity_target")
    if s and s.get("value") is not None:
        tk = target_kind(s)
        items.append(f"The trained model was tested once on the test set and got a "
                     f"{metric_name(s)} of {fmt(tk, s['value'])}.")
    return [Paragraph("How the result came", H2), numbered(items)]


def chosen_config(m):
    """The Exp 5 style run matching hyperparameters.config, if there is one."""
    name = (m.get("hyperparameters") or {}).get("config")
    for c in ((m.get("extra") or {}).get("configs") or []):
        if name is not None and c.get("config") == name:
            return c
    return None


def observations(m):
    tr, h, metric = history_facts(m)
    obs = []
    loss, vloss = h.get("loss") or [], h.get("val_loss") or []
    if loss and vloss:
        obs.append(f"Training loss went from {f4(loss[0])} in epoch 1 to {f4(loss[-1])} in "
                   f"the last epoch. Validation loss went from {f4(vloss[0])} to "
                   f"{f4(vloss[-1])}.")
        use_es = (m.get("hyperparameters") or {}).get("early_stopping") is not None
        be = tr.get("best_epoch") or (vloss.index(min(vloss)) + 1)
        bi = min(max(be - 1, 0), len(vloss) - 1)
        # without early stopping the final weights are kept, so judge the last epoch
        gi = bi if use_es else len(vloss) - 1
        where = f"the best epoch ({be})" if use_es else f"the last epoch ({gi + 1})"
        gap_loss = vloss[gi] - loss[gi]
        fit_gap = 0.0
        if metric and h.get(metric) and h.get("val_" + metric):
            tv, vv = h[metric][gi], h["val_" + metric][gi]
            evaluated = False
            if not use_es and metric == "accuracy":
                cfg = chosen_config(m)
                if cfg and cfg.get("train_acc") is not None and cfg.get("val_acc") is not None:
                    tv, vv, evaluated = cfg["train_acc"], cfg["val_acc"], True
            if higher_is_better(metric):
                gap = (tv - vv) * 100
                size = ("small" if abs(gap) < 2 else "moderate" if abs(gap) < 5
                        else "large")
                s = (f"At {where}, training {lname(metric)} was "
                     f"{pct(tv)} and validation {lname(metric)} was {pct(vv)}"
                     + (" (both measured with the final weights and dropout off)"
                        if evaluated else "") + ". ")
                if abs(gap) < 0.005:
                    s += "The two are equal, so there is no gap."
                elif gap < 0:
                    s += (f"Validation was {abs(gap):.2f} percentage points higher than "
                          f"training, so the gap is {size} and in the model's favour. This "
                          f"often happens when dropout or other noise is active only "
                          f"during training.")
                else:
                    s += f"The gap is {gap:.2f} percentage points, which is {size}."
                obs.append(s)
                fit_gap = gap
            else:
                rel = (vv - tv) / abs(tv) if tv else 0.0
                size = ("small" if abs(rel) < 0.1 else "moderate" if abs(rel) < 0.25
                        else "large")
                obs.append(f"At {where}, training {label(metric)} was "
                           f"{f4(tv)} and validation {label(metric)} was {f4(vv)}. The "
                           f"relative gap is {abs(rel) * 100:.2f}%, which is {size}.")
                fit_gap = rel * 100 / 5  # put on a scale comparable to accuracy points
        else:
            rel = gap_loss / abs(loss[bi]) if loss[bi] else 0.0
            fit_gap = rel * 100 / 5
            obs.append(f"At {where} the training loss was {f4(loss[gi])} and "
                       f"the validation loss was {f4(vloss[gi])}.")
        after = vloss[bi + 1:]
        rose = bool(after) and max(after) > vloss[bi] * 1.05 and len(after) >= 2
        if rose:
            obs.append(f"After epoch {be} the validation loss rose to as high as "
                       f"{f4(max(after))} while the training loss kept falling to "
                       f"{f4(loss[-1])}. This is the start of overfitting. "
                       + ("Restoring the best weights removed its effect." if use_es else
                          f"Early stopping was not used, so the final weights include it "
                          f"(final validation loss {f4(vloss[-1])})."))
        elif after:
            obs.append(f"After epoch {be} the validation loss stayed close to its best "
                       f"value (highest later value {f4(max(after))}), so there is no "
                       f"clear sign of overfitting in the curves.")
        if metric and higher_is_better(metric) and h.get(metric):
            tv = h[metric][gi]
            if fit_gap >= 5:
                verdict = "The model overfits: it fits the training data clearly better " \
                          "than new data."
            elif rose and fit_gap >= 2:
                verdict = ("The model overfits slightly: the gap is moderate and the "
                           "validation loss rose late in training"
                           + (", but the restored best weights keep the effect small."
                              if use_es else "."))
            elif tv < 0.85:
                verdict = (f"Training {lname(metric)} is only {pct(tv)}, so the "
                           f"model underfits a little: it has not fully learned the "
                           f"training data.")
            else:
                verdict = ("Training and validation results are close and both are high, "
                           "so the model is a good fit.")
                if rose:
                    verdict = ("Apart from the late rise in validation loss"
                               + (", which early stopping handled" if use_es else "")
                               + ", training and validation results are close and both "
                               "are high, so the model is a good fit.")
            obs.append(verdict)
        elif metric or loss:
            if fit_gap >= 5 or rose:
                obs.append("Validation error is clearly above training error, so the "
                           "model overfits somewhat.")
            else:
                obs.append("Validation error is close to training error, so the model "
                           "is not overfitting much.")
    chosen = (m.get("hyperparameters") or {}).get("config")
    for c in (m.get("extra") or {}).get("configs") or []:
        if isinstance(c, dict) and chosen and c.get("config", c.get("name")) == chosen:
            _, v = config_verdict(c)
            if v:
                obs.append(f"By the verdict rule of this experiment, the chosen run "
                           f"{chosen} is labelled {v}.")
    b = m.get("baseline")
    tm = m.get("test_metrics") or {}
    if isinstance(b, dict):
        pairs = []
        for k in ("mae_dollars", "rmse_dollars", "mae", "rmse", "accuracy", "f1"):
            for bk in b:
                if (bk == k or bk.endswith("_" + k)) and k in tm \
                        and isinstance(b[bk], (int, float)):
                    pairs.append((k, bk))
        for k, bk in pairs[:1]:  # one comparison is enough
            if isinstance(tm.get(k), (int, float)):
                bv, mv = float(b[bk]), float(tm[k])
                if key_kind(k) == "pct":
                    better = mv > bv
                    bd = b.get("description") or b.get("name") or b.get("config")
                    who = f"The baseline ({bd})" if isinstance(bd, str) and \
                        len(bd) < 60 else "The baseline"
                    obs.append(f"{who} got a {lname(bk)} of {fmt(k, bv)} and "
                               f"the network got {fmt(k, mv)}, so the network is "
                               f"{'better' if better else 'not better'} than the baseline.")
                else:
                    better = mv < bv
                    red = (bv - mv) / bv * 100 if bv else 0
                    s = (f"The baseline {label(k)} is {fmt(k, bv)} and the network's "
                         f"{label(k)} is {fmt(k, mv)}")
                    if better:
                        s += f", so the network cuts the error by {red:.2f}%."
                    else:
                        s += ", so the network does not beat the baseline."
                    obs.append(s)
    for n in m.get("notes") or []:
        obs.append(n)
    return obs


def observations_section(m):
    obs = observations(m)
    if not obs:
        return []
    return [Paragraph("Our observations", H2), bullets(obs)]


def conclusion(m):
    s = m.get("sanity_target") or {}
    tk = target_kind(s) if s else None
    parts = []
    if s and s.get("value") is not None:
        parts.append(f"On the held-out test set the trained network reached a "
                     f"{metric_name(s)} of {fmt(tk, s['value'])}.")
        if s.get("target") is not None:
            if s.get("met_target"):
                parts.append(f"This meets the target of {fmt(tk, s['target'])}, so the "
                             f"aim of the experiment was achieved.")
            else:
                parts.append(f"This does not meet the target of {fmt(tk, s['target'])}.")
                if s.get("hard_floor") is not None:
                    parts.append(f"It {'is' if s.get('met_floor') else 'is not'} above the "
                                 f"hard floor of {fmt(tk, s['hard_floor'])}.")
    else:
        parts.append("The experiment ran to the end and the results are shown above.")
    md = m.get("model") or {}
    tr = m.get("training") or {}
    if md.get("total_params") is not None and tr.get("time_seconds") is not None:
        parts.append(f"The model has {integer(md['total_params'])} parameters and trained "
                     f"in {secs(tr['time_seconds'])}.")
    return [Paragraph("Conclusion", H2), P(" ".join(parts))]


# ---------------------------------------------------------------- Exp 5 comparison

def config_verdict(c):
    for k in ("verdict", "fit", "diagnosis", "status", "label"):
        if isinstance(c.get(k), str):
            return k, c[k]
    return None, None


def config_name(c):
    for k in ("name", "config", "id", "label", "key"):
        if isinstance(c.get(k), str):
            d = c.get("description")
            return f"{c[k]} ({d})" if isinstance(d, str) and d != c[k] else c[k]
    return "?"


def comparison_section(m):
    ex = m.get("extra") or {}
    configs = ex.get("configs")
    if not configs:
        return []
    out = [Paragraph("Comparison of all configurations", H2)]
    if isinstance(configs, dict):
        configs = [dict(name=k, **v) if isinstance(v, dict) else {"name": k, "value": v}
                   for k, v in configs.items()]
    cols = []
    for c in configs:
        for k, v in c.items():
            if k not in cols and not k.startswith("history") and not isinstance(v, dict):
                cols.append(k)
    id_col = next((k for k in ("config", "name", "id") if k in cols), cols[0])
    split = next((i for i, k in enumerate(cols)
                  if key_kind(k) in ("pct", "f4") and k != id_col), len(cols))
    first, second = cols[:split], [id_col] + cols[split:]
    if len(cols) <= 11:
        first, second = cols, []
    out.append(P(f"All {len(configs)} configurations that were trained. The first table "
                 f"shows the settings of each run and the second shows its results."
                 if second else
                 f"All {len(configs)} configurations that were trained."))
    out.append(Paragraph("Settings of each run", H3) if second else Spacer(1, 2))
    out.append(dict_rows_table([{k: c.get(k) for k in first} for c in configs]))
    if second:
        out.append(Paragraph("Results of each run", H3))
        out.append(dict_rows_table([{k: c.get(k) for k in second} for c in configs]))
    vk = None
    groups = {}
    for c in configs:
        k, v = config_verdict(c)
        if k:
            vk = k
            groups.setdefault(v, []).append(config_name(c))
    if groups:
        out.append(CondPageBreak(90))
        out.append(Paragraph("Fit verdicts", H3))
        items = []
        for v, names in groups.items():
            items.append(f"{v[:1].upper() + v[1:]}: " + ", ".join(names) + ".")
        out.append(bullets(items))
    for k, v in ex.items():
        if "rule" in k.lower() and isinstance(v, (str, list, dict)):
            out.append(CondPageBreak(60))
            out.append(Paragraph(prose(label(k)), H3))
            if isinstance(v, str):
                out.append(P(v[:1].upper() + v[1:]))
            elif isinstance(v, list):
                out.append(bullets([str(x) for x in v]))
            else:
                out.append(bullets([f"{label(a)}: {fmt(a, b)}" for a, b in v.items()]))
    return out


# ---------------------------------------------------------------- assembly

def experiment_story(root, exp_dir, m):
    n = m.get("experiment")
    story = [Paragraph(prose(f"Experiment {n}: {m.get('title', exp_dir.name)}"), H1),
             Paragraph("Aim", H2), P(m.get("aim", ""))]
    story += dataset_section(m)
    story += sample_section(m)
    story += model_section(m)
    story += hyper_section(m)
    story += code_section(root, exp_dir, m)
    story += screenshot_section(exp_dir, m)
    story.append(CondPageBreak(120))
    story += performance_section(m)
    if n == 5:
        story += comparison_section(m)
    story.append(CondPageBreak(100))
    story += how_section(m)
    story += observations_section(m)
    story += conclusion(m)
    return story


def find_experiments(root):
    found = []
    for p in sorted(root.glob("exp*_*/metrics.json")):
        with open(p) as f:
            m = json.load(f)
        found.append((m.get("experiment", 99), p.parent, m))
    found.sort(key=lambda x: x[0])
    return found


def check_prose():
    bad = []
    for t in PROSE_LOG:
        if "\u2014" in t or "\u2013" in t:
            bad.append(("dash", t[:80]))
        low = t.lower()
        for w in BANNED:
            if re.search(r"\b" + re.escape(w), low):
                bad.append((w, t[:80]))
    for kind, t in bad:
        print(f"  prose warning ({kind}): {t}", file=sys.stderr)
    return bad


def build(root, repo_url, out_path):
    exps = find_experiments(root)
    if not exps:
        sys.exit(f"No expN_*/metrics.json found under {root}")
    link = (f'<link href="{escape(repo_url)}" color="black"><u>{escape(repo_url)}</u>'
            f'</link>')
    story = [Paragraph(f"<b>{STUDENT}</b> &nbsp;|&nbsp; {REG_NO} &nbsp;|&nbsp; {COURSE} "
                       f"&nbsp;|&nbsp; Lab Record &nbsp;|&nbsp; {UNIVERSITY}", HEADER_LINE),
             Paragraph(f"GitHub repository: {link}", HEADER_LINE),
             Spacer(1, 4)]
    idx = [["Exp", "Title", "Test result"]]
    for n, d, m in exps:
        s = m.get("sanity_target") or {}
        res = f"{metric_name(s)}: {fmt(target_kind(s), s.get('value'))}" if s else "-"
        idx.append([str(n), m.get("title", d.name), res])
    story.append(table(idx, [0.4, 3, 2]))
    story.append(Spacer(1, 10))
    for i, (n, d, m) in enumerate(exps):
        if i > 0:
            story.append(PageBreak())
        story += experiment_story(root, d, m)
    story += [Spacer(1, 14), Paragraph("Repository", H2),
              P("The notebooks, saved outputs, metrics files and this report's build "
                "script are in the GitHub repository:"),
              Paragraph(link, BODY)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=MARGIN_L,
                            rightMargin=MARGIN_R, topMargin=MARGIN_T, bottomMargin=MARGIN_B,
                            title=f"{COURSE} Lab Record - {REG_NO}", author=STUDENT)
    on_page = make_on_page(repo_url)
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    check_prose()
    return doc.page


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("LAB_ROOT", str(here.parent)))
    ap.add_argument("--repo-url", default=DEFAULT_REPO)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    out = Path(a.out) if a.out else root / "report" / "CSA3007_Lab_Record.pdf"
    pages = build(root, a.repo_url, out)
    print(f"Wrote {out}")
    print(f"Page count: {pages}")


if __name__ == "__main__":
    main()
