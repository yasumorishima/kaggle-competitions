"""The agent loop: survey, plan, compute in the task container, write, audit, finish.

What is deliberate here:
- A *ledger* (requirements, facts with sources, open items) is the agent's memory. It
  survives context compaction, so a small context window can still work for hours.
- Long tool output is saved inside the task container and only its head and tail enter
  the conversation; old outputs shrink to a pointer to that file.
- `finish` is a gate, not an exit: each named deliverable is opened and parsed in the
  container, then the model must re-check it against the instruction before it may end.
"""

import asyncio
import contextlib
import dataclasses
import json
import os
import random
import re
import shlex
import time

import httpx

SCRATCH = "/tmp/ledger"  # in the task container, outside every deliverable path
DRAFT = f"{SCRATCH}/draft"  # placeholder parts the safety net builds


def env_int(name, default):
    return int(os.environ.get(name) or default)


MAX_TURNS = env_int("PLE_MAX_TURNS", 400)
AUDIT_ROUNDS = env_int("PLE_AUDIT_ROUNDS", 2)
MAX_TOKENS = env_int("PLE_MAX_TOKENS", 16000)
# longest silence allowed inside one streamed reply; a reply that keeps streaming is never cut,
# only bounded by max_tokens and the task's time left
CALL_TIMEOUT = env_int("PLE_CALL_TIMEOUT_SEC", 1500)
WRAP_UP_SEC = env_int("PLE_WRAP_UP_SEC", 900)
EARLY_SHARE = 0.3  # share of the time by which every deliverable should exist in a first version
# time kept free at the end so that the harness itself can leave every deliverable on disk
RESERVE_SEC = env_int("PLE_RESERVE_SEC", 120)
NUDGE_CALLS = 2  # model calls after the push before it is repeated more firmly
# replies without a newly filled sheet or section after which the model is sent back to the next empty one
STALL_CALLS = env_int("PLE_STALL_CALLS", 10)
# smallest gap between the starts of two model calls (0 = none); for providers with a requests-per-minute limit
MIN_CALL_GAP = float(os.environ.get("PLE_MIN_CALL_INTERVAL_SEC") or 0)

# Working context per model, kept under each window so that quality and cost hold up.
CONTEXTS = (("gemini", 250_000), ("claude", 180_000), ("gemma", 120_000), ("gpt-oss", 100_000))

SYSTEM = """You are a senior engineer completing one project assignment alone, with tools that act \
inside the project's container (no internet). Nobody answers questions: decide, and state assumptions.

How to work:
1. Read the whole instruction. Record in the ledger every deliverable (exact path, format, units, \
required fields or sections) and every constraint.
2. Inspect the source files before computing. Open every file that could matter; for PDF use \
pdftotext/pymupdf, for xlsx openpyxl, for DXF ezdxf, for IFC ifcopenshell when they are installed. \
Record key values in the ledger with their source (file, sheet, page). When sources disagree, follow \
the governing one the documents name, and report the conflict.
3. Compute with scripts, never in your head. Carry units in variable names. Check magnitudes and test \
each limit against its code clause as quoted in the project files.
4. Write a first complete version of every deliverable early, then improve it. Every sheet, table and \
section the instruction or the templates name must hold content: a sheet with only its header row or an \
empty section earns nothing. Work through the deliverable checklist one sheet or section at a time.
5. Do not re-read a file you have already read: take the facts you need into the ledger the first time.
6. Before finishing, re-open the deliverables and compare them with the ledger line by line.

Never invent source data. Modify only what the assignment asks for. Do not write scratch files next to \
deliverables; use /tmp/ledger. Call one or more tools in every reply until you call finish."""


def tool(name, description, required, /, **properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


TEXT = {"type": "string"}
TOOLS = [
    tool(
        "bash",
        "Run a shell command in the task container. Each call is a fresh shell in the work directory. "
        "Use it to list, read and search files and to run Python.",
        ["command"],
        command=TEXT,
        timeout_sec={"type": "integer", "description": "default 120, at most 600"},
    ),
    tool(
        "write_file",
        "Create or overwrite a text file (scripts, reports, CSV, JSON).",
        ["path", "content"],
        path=TEXT,
        content=TEXT,
    ),
    tool(
        "ledger",
        "Replace your persistent notes: requirements and deliverables, facts with sources, decisions, "
        "open items. When old messages are summarised to save space, the latest version is kept.",
        ["notes"],
        notes=TEXT,
    ),
    tool(
        "finish",
        "Submit the work. Deliverables are checked first; you may get problems back to fix.",
        ["deliverables", "summary"],
        deliverables={"type": "array", "items": TEXT, "description": "absolute paths you produced"},
        summary={
            "type": "string",
            "description": "for the reviewer: results with units, basis, assumptions, conflicts, file paths",
        },
    ),
]
MCP_TOOLS = [
    tool(
        "apps_search",
        "Find tools of the project's applications (mail, documents, sheets, CAD ...) by keyword; "
        "returns names, descriptions and input schemas. An empty query lists all names.",
        ["query"],
        query=TEXT,
    ),
    tool(
        "apps_call",
        "Call one project application tool by the name apps_search returned.",
        ["name", "arguments"],
        name=TEXT,
        arguments={"type": "object"},
    ),
]

# Runs in the task container. Reports whether each path exists, is fresh and parses.
INSPECT = r'''
import csv, json, os, sys, zipfile
start = float(sys.argv[1])
def look(p):
    if not os.path.lexists(p): return "MISSING"
    if os.path.islink(p): return "PROBLEM: symbolic link, graders ignore it"
    if os.path.isdir(p):
        n = sum(len(f) for _, _, f in os.walk(p))
        return f"folder with {n} files" if n else "PROBLEM: empty folder"
    size, ext = os.path.getsize(p), os.path.splitext(p)[1].lower()
    if not size: return "PROBLEM: empty file"
    note = "" if os.path.getmtime(p) >= start else " (NOT changed since the task began)"
    try:
        if ext == ".json": json.load(open(p, encoding="utf-8"))
        elif ext == ".csv":
            rows = [r for r in csv.reader(open(p, encoding="utf-8-sig", newline="")) if r]
            widths = sorted({len(r) for r in rows})
            note += f", {len(rows)} rows, columns {widths}"
        elif ext == ".py": compile(open(p, encoding="utf-8").read(), p, "exec")
        elif ext in (".xlsx", ".docx", ".pptx", ".zip"):
            z = zipfile.ZipFile(p)
            if z.testzip(): return "PROBLEM: corrupt archive"
            if ext == ".zip": note += ", holds " + ", ".join(z.namelist()[:30])
        elif ext == ".pdf" and open(p, "rb").read(5) != b"%PDF-": return "PROBLEM: not a PDF"
    except Exception as e:
        return f"PROBLEM: does not parse as {ext}: {type(e).__name__}: {e}"
    return f"ok, {size} bytes{note}"
for p in sys.argv[2:]: print(p, "->", look(p))
'''

# Runs in the task container, standard library only. Describes the structure of files: the sheets of a
# workbook (header row, number of data rows), the headings of a document and how much text each holds,
# the rows of a csv. A zip is described member by member. `--templates DIR` describes the files in the
# project's template folders instead. Prints one JSON list.
STRUCT = r'''
import csv, io, json, os, re, sys, zipfile
from xml.etree import ElementTree as ET
M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
KINDS = (".xlsx", ".xlsm", ".docx", ".md", ".txt", ".csv")

def xlsx(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    names = set(z.namelist())
    shared = []
    if "xl/sharedStrings.xml" in names:
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(M + "si"):
            shared.append("".join(t.text or "" for t in si.iter(M + "t")))
    rels = {}
    if "xl/_rels/workbook.xml.rels" in names:
        for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels")):
            rels[r.get("Id")] = r.get("Target") or ""
    sheets = []
    for s in ET.fromstring(z.read("xl/workbook.xml")).iter(M + "sheet"):
        target = rels.get(s.get(R + "id"), "")
        path = target.lstrip("/") if target.startswith("/") else "xl/" + target
        path = os.path.normpath(path).replace(os.sep, "/")
        rows = []
        if path in names:
            for row in ET.fromstring(z.read(path)).iter(M + "row"):
                values = []
                for c in row.iter(M + "c"):
                    v, f = c.find(M + "v"), c.find(M + "f")
                    if c.get("t") == "s" and v is not None and (v.text or "").isdigit() and int(v.text) < len(shared):
                        text = shared[int(v.text)]
                    elif c.get("t") == "inlineStr":
                        text = "".join(t.text or "" for t in c.iter(M + "t"))
                    else:
                        text = (v.text if v is not None else "") or ("=" if f is not None else "")
                    values.append(text.strip())
                while values and not values[-1]:
                    values.pop()
                if any(values):
                    rows.append(values)
        sheets.append({"name": s.get("name") or "", "header": [h for h in (rows[0] if rows else [])][:60],
                       "rows": max(len(rows) - 1, 0), "cells": sum(sum(1 for v in r if v) for r in rows)})
    return {"sheets": sheets}

def sections(pairs):
    """(heading level or 0, text) pairs -> headings with their level and the characters of text under each."""
    out, current = [], None
    for level, text in pairs:
        if level:
            current = {"title": text[:80], "level": level, "chars": 0}
            out.append(current)
        elif current is not None:
            current["chars"] += len(text)
    return out

def docx(data):
    root = ET.fromstring(zipfile.ZipFile(io.BytesIO(data)).read("word/document.xml"))
    pairs, chars = [], 0
    for p in root.iter(W + "p"):
        text = "".join(t.text or "" for t in p.iter(W + "t")).strip()
        style = p.find(f"{W}pPr/{W}pStyle")
        name = (style.get(W + "val") if style is not None else "") or ""
        level = 0
        if text and re.match(r"(?i)(heading|title|berschrift)", name):
            digits = re.search(r"\d", name)
            level = int(digits.group(0)) if digits else 1
        chars += len(text)
        if text:
            pairs.append((level, text))
    tables = sum(1 for _ in root.iter(W + "tbl"))
    return {"sections": sections(pairs), "chars": chars, "tables": tables}

def markdown(data):
    text = data.decode("utf-8", "replace")
    pairs = [(len(re.match(r"(#{1,6})\s", line).group(1)) if re.match(r"#{1,6}\s", line) else 0,
              re.sub(r"^#{1,6}\s+", "", line).strip()) for line in text.splitlines() if line.strip()]
    return {"sections": sections(pairs), "chars": len(text.strip())}

def table(data):
    rows = [r for r in csv.reader(io.StringIO(data.decode("utf-8-sig", "replace"))) if any(c.strip() for c in r)]
    return {"header": rows[0][:60] if rows else [], "rows": max(len(rows) - 1, 0)}

def describe(name, data):
    ext = os.path.splitext(name)[1].lower()
    item = {"file": name, "bytes": len(data)}
    try:
        if ext in (".xlsx", ".xlsm"): item.update(xlsx(data))
        elif ext == ".docx": item.update(docx(data))
        elif ext in (".md", ".txt"): item.update(markdown(data))
        elif ext == ".csv": item.update(table(data))
    except Exception as e:
        item["error"] = f"{type(e).__name__}: {e}"[:200]
    return item

def templates(workdir):
    found = []
    for top, dirs, files in os.walk(workdir):
        for d in dirs:
            if d.lower() in ("template", "templates"):
                for t, _, fs in os.walk(os.path.join(top, d)):
                    found += [os.path.join(t, f) for f in fs if os.path.splitext(f)[1].lower() in KINDS]
        if top.count(os.sep) - workdir.rstrip(os.sep).count(os.sep) >= 2:
            dirs[:] = []
    return sorted(found)[:40]

out = []
paths = templates(sys.argv[2]) if sys.argv[1:2] == ["--templates"] else sys.argv[1:]
for p in paths:
    try:
        data = open(p, "rb").read()
    except OSError:
        out.append({"file": p, "missing": True})
        continue
    if p.lower().endswith(".zip"):
        try:
            z = zipfile.ZipFile(io.BytesIO(data))
            members = [{**describe(n, z.read(n)), "zip": p} for n in z.namelist() if not n.endswith("/")][:60]
        except Exception as e:
            members = [{"file": p, "error": f"{type(e).__name__}: {e}"[:200]}]
        out += members
    else:
        out.append({**describe(p, data), "path": p})
print(json.dumps(out))
'''

# Runs in the task container (and is imported by the harness as a fallback). The safety net:
# a deliverable the model has not written itself is built from the newest files the model wrote
# under the member names, else from the project's templates, else from a minimal file of the
# right format. Standard library only. A file the model wrote at the deliverable path is kept.
PACK = r'''
import io, json, os, re, shutil, sys, zipfile

SKIP_DIRS = {".git", "node_modules", "__pycache__"}


def norm(name):
    stem = os.path.splitext(os.path.basename(name))[0].lower()
    return re.sub(r"(template|blank|empty)|[^a-z0-9]", "", stem)


def esc(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def xlsx_bytes(sheets, notes, table=False):
    """A minimal workbook: one sheet per name, its column names in row 1 (table=True: a list of rows)."""
    sheets = dict(sheets or {}) or {"Notes": ["note"]}
    names, used = [], set()
    for name in sheets:
        clean = re.sub(r"[\[\]:*?/\\]", "_", str(name))[:31] or "Sheet"
        while clean.lower() in used:
            clean = clean[:28] + str(len(used))
        used.add(clean.lower())
        names.append((clean, list(sheets[name] or [])))
    out = io.BytesIO()
    z = zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED)
    z.writestr("[Content_Types].xml",
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        + "".join(f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(len(names)))
        + "</Types>")
    z.writestr("_rels/.rels",
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
    z.writestr("xl/workbook.xml",
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
        + "".join(f'<sheet name="{esc(n)}" sheetId="{i + 1}" r:id="rId{i + 1}"/>' for i, (n, _) in enumerate(names))
        + "</sheets></workbook>")
    z.writestr("xl/_rels/workbook.xml.rels",
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i + 1}.xml"/>' for i in range(len(names)))
        + "</Relationships>")
    for i, (_, columns) in enumerate(names):
        rows = columns if table else ([columns] if columns else [])
        xml = "".join(f'<row r="{r + 1}">' + "".join(cell(v) for v in row) + "</row>" for r, row in enumerate(rows))
        z.writestr(f"xl/worksheets/sheet{i + 1}.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetData>{xml}</sheetData></worksheet>")
    z.close()
    return out.getvalue()


def cell(value):
    text = str(value).strip()
    if re.fullmatch(r"-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", text) and len(text) < 16:
        return f"<c><v>{text}</v></c>"
    return f'<c t="inlineStr"><is><t>{esc(text)}</t></is></c>'


def csv_blocks(text):
    """Tables in text the model wrote as csv: blocks split by blank lines, each a list of rows."""
    import csv as _csv
    blocks = [b for b in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if b.strip()]
    return [list(_csv.reader(io.StringIO(b.strip()))) for b in blocks]


def fix_format(name, data, shape):
    """A file of an office/PDF format that is not one (e.g. csv text saved as .xlsx) becomes a real one.

    12-25: mv-conveyance-study scored 0 because conveyance_study.xlsx held csv text (BadZipFile)."""
    ext = os.path.splitext(name)[1].lower()
    try:
        if ext in (".xlsx", ".xlsm", ".docx", ".pptx", ".zip"):
            if zipfile.is_zipfile(io.BytesIO(data)):
                return data, False
            text = data.decode("utf-8-sig", "replace")
            if ext in (".xlsx", ".xlsm"):
                tables = csv_blocks(text) or [[["note"]]]
                wanted = list(((shape or {}).get("sheets") or {}).keys())
                sheets = {}
                for k, rows in enumerate(tables):
                    title = wanted[k] if k < len(wanted) else f"Sheet{k + 1}"
                    sheets[title] = rows
                return xlsx_bytes(sheets, "", table=True), True
            if ext == ".docx":
                return docx_bytes(text), True
            return data, False
        if ext == ".pdf" and not data.startswith(b"%PDF-"):
            return pdf_bytes(data.decode("utf-8", "replace")), True
    except Exception as e:
        print(f"FIXFAIL\t{name}\t{type(e).__name__}: {e}")
    return data, False


def pdf_bytes(text):
    """A minimal PDF with the text in Helvetica, 60 lines per page."""
    lines = []
    for raw in (text or "Draft.").splitlines() or ["Draft."]:
        raw = raw.encode("latin-1", "replace").decode("latin-1")
        lines += [raw[i:i + 95] for i in range(0, max(len(raw), 1), 95)]
    pages = [lines[i:i + 60] for i in range(0, min(len(lines), 3000), 60)] or [["Draft."]]
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for page in pages:
        body = "BT /F1 9 Tf 40 800 Td 12 TL " + " ".join(
            "(" + l.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ") '" for l in page) + " ET"
        objects.append(f"<< /Length {len(body.encode('latin-1'))} >>\nstream\n{body}\nendstream")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents {len(objects)} 0 R >>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for i, obj in enumerate(objects):
        offsets.append(out.tell())
        out.write(f"{i + 1} 0 obj\n{obj}\nendobj\n".encode("latin-1"))
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def dxf_bytes(layers):
    """A minimal DXF R12 drawing with the named layers and one note."""
    layers = [l for l in dict.fromkeys(["0"] + list(layers or [])) if l]
    pairs = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009", "0", "ENDSEC",
             "0", "SECTION", "2", "TABLES", "0", "TABLE", "2", "LAYER", "70", str(len(layers))]
    for layer in layers:
        pairs += ["0", "LAYER", "2", layer, "70", "0", "62", "7", "6", "CONTINUOUS"]
    pairs += ["0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES",
              "0", "TEXT", "8", layers[-1], "10", "0.0", "20", "0.0", "30", "0.0", "40", "1.0", "1", "DRAFT",
              "0", "ENDSEC", "0", "EOF"]
    return ("\n".join(pairs) + "\n").encode("ascii", "replace")


def docx_bytes(text):
    out = io.BytesIO()
    z = zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED)
    z.writestr("[Content_Types].xml",
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
    z.writestr("_rels/.rels",
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
    paras = "".join(f'<w:p><w:r><w:t xml:space="preserve">{esc(l)}</w:t></w:r></w:p>' for l in (text or "Draft.").splitlines())
    z.writestr("word/document.xml",
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{paras}</w:body></w:document>")
    z.close()
    return out.getvalue()


def minimal(name, shape, notes):
    """A placeholder of the right format; `shape` holds the sheets, columns or layers named."""
    ext = os.path.splitext(name)[1].lower()
    shape = shape or {}
    if ext in (".xlsx", ".xlsm"):
        return xlsx_bytes(shape.get("sheets"), notes)
    if ext == ".pdf":
        return pdf_bytes(notes)
    if ext == ".dxf":
        return dxf_bytes(shape.get("layers"))
    if ext == ".docx":
        return docx_bytes(notes)
    if ext == ".json":
        return b"{}\n"
    if ext == ".csv":
        return (",".join(shape.get("columns") or ["note"]) + "\n").encode()
    if ext == ".py":
        return b"# draft\n"
    return (notes or "Draft.\n").encode("utf-8", "replace")


def zip_bytes(parts):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts:
            z.writestr(name, data)
    return out.getvalue()


def stamp(path):
    st = os.stat(path)
    return f"{st.st_size}:{st.st_mtime_ns}"


def index(roots, limit=60000):
    """basename -> [(mtime, path)] under the roots; folders of drafts and tools are skipped."""
    found, seen = {}, 0
    for root in roots:
        for top, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for f in files:
                seen += 1
                if seen > limit:
                    return found
                p = os.path.join(top, f)
                try:
                    if os.path.islink(p) or not os.path.isfile(p):
                        continue
                    found.setdefault(f, []).append((os.path.getmtime(p), p))
                except OSError:
                    pass
    return found


def main(spec_path):
    spec = json.load(open(spec_path, encoding="utf-8"))
    start, workdir, owned = spec["start"], spec["workdir"], spec.get("owned") or {}
    scratch, DRAFT = spec.get("scratch", "/tmp/ledger"), spec.get("draft", "/tmp/ledger/draft")
    notes = open(spec["notes"], encoding="utf-8", errors="replace").read() if os.path.exists(spec.get("notes", "")) else ""
    templates = []
    for top, dirs, _ in os.walk(workdir):
        templates += [os.path.join(top, d) for d in dirs if d.lower() in ("template", "templates")]
        if top.count(os.sep) - workdir.rstrip(os.sep).count(os.sep) >= 2:
            dirs[:] = []
    template_files = [os.path.join(t, f) for d in templates for t, _, fs in os.walk(d) for f in fs]
    files = index([workdir, scratch] + [os.path.dirname(t["path"]) for t in spec["targets"]])
    in_templates = lambda p: any(p.startswith(d + os.sep) for d in templates)

    def written(name, exclude):
        """Newest file of this name the model wrote during the task (not a template or a source)."""
        rows = [(m, p) for m, p in files.get(name, []) if m >= start and p != exclude
                and not p.startswith(DRAFT + os.sep) and not in_templates(p)]
        return max(rows)[1] if rows else None

    made_path = os.path.join(DRAFT, ".made.json")
    made = json.load(open(made_path)) if os.path.exists(made_path) else {}

    def draft(name, shape):
        """The placeholder part, and whether the model has since edited it."""
        os.makedirs(DRAFT, exist_ok=True)
        path = os.path.join(DRAFT, name)
        ext = os.path.splitext(name)[1].lower()
        fresh = not os.path.exists(path)
        if not fresh and name in made and made[name][0] != stamp(path):
            return path, True  # the model edited the placeholder
        if fresh:
            match = [t for t in template_files if os.path.splitext(t)[1].lower() == ext and norm(t) == norm(name)]
            if match:
                shutil.copyfile(sorted(match, key=len)[0], path)
            made[name] = [None, bool(match)]
        if not made.get(name, [None, True])[1] and (fresh or ext in (".md", ".txt", ".pdf", ".docx")):
            open(path, "wb").write(minimal(name, shape, notes))  # notes-based parts follow the ledger
        made[name] = [stamp(path), made.get(name, [None, False])[1]]
        json.dump(made, open(made_path, "w"))
        return path, False

    def part(name, exclude, shape):
        source = written(name, exclude)
        return (source, True) if source else draft(name, shape)

    for target in spec["targets"]:
        path, members, shapes = target["path"], list(target.get("members") or []), spec.get("shapes") or {}
        mine = os.path.lexists(path) and owned.get(path) == (stamp(path) if os.path.isfile(path) else None)
        seeded = (spec.get("seeded") or {}).get(path)
        if seeded and os.path.isfile(path) and not os.path.islink(path) and stamp(path) == seeded:
            # the project's own starting file: better than a minimal file, but not the model's work
            print(f"NET\t{path}\tseed\t{stamp(path)}\t0\t1")
            continue
        if os.path.lexists(path) and not mine:
            print(f"NET\t{path}\tkept\t-\t-\t-")
            continue
        # a member name that is one of the project's own source files is an input, not a deliverable
        members = [m for m in members if not any(p0 < start and not in_templates(p) and not p.startswith(os.path.dirname(path) + os.sep)
                                                 for p0, p in files.get(m, []))]
        print("MEMBERS\t" + path + "\t" + json.dumps(members))
        chosen = []
        if path.lower().endswith(".zip"):
            if not members:  # no member list: the model's files in the output folder
                folder = os.path.dirname(path)
                members = sorted({f for f, rows in files.items() for m, p in rows
                                  if m >= start and p.startswith(folder + os.sep) and p != path})[:200]
            if not members:
                members = ["notes.md"]
            for m in members:
                chosen.append((m, *part(m, path, shapes.get(m))))
            newest = max([os.path.getmtime(s) for _, s, own in chosen if own] or [0])
            if mine and newest <= os.path.getmtime(path) and not spec.get("final"):
                print(f"NET\t{path}\tunchanged\t{stamp(path)}\t{sum(o for *_, o in chosen)}\t{len(chosen)}")
                continue
            parts = []
            for m, s, _ in chosen:
                blob, fixed = fix_format(m, open(s, "rb").read(), shapes.get(m))
                if fixed:
                    print(f"FIXED\t{m}\t(converted to a real {os.path.splitext(m)[1]})")
                parts.append((m, blob))
            data = zip_bytes(parts)
        else:
            name = os.path.basename(path)
            chosen = [(name, *part(name, path, shapes.get(name)))]
            if mine and not spec.get("final") and not (chosen[0][2] and os.path.getmtime(chosen[0][1]) > os.path.getmtime(path)):
                print(f"NET\t{path}\tunchanged\t{stamp(path)}\t{int(chosen[0][2])}\t1")
                continue
            data, fixed = fix_format(name, open(chosen[0][1], "rb").read(), shapes.get(name))
            if fixed:
                print(f"FIXED\t{name}\t(converted to a real {os.path.splitext(name)[1]})")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".net-tmp"
        open(tmp, "wb").write(data)
        os.replace(tmp, path)
        print(f"NET\t{path}\twritten\t{stamp(path)}\t{sum(o for *_, o in chosen)}\t{len(chosen)}\t"
              + ", ".join(f"{m}<-{'yours' if own else 'draft'}" for m, _, own in chosen))


if __name__ == "__main__":
    main(sys.argv[1])
'''

SURVEY = r"""
echo "== work directory"; pwd; ls -la
echo "== project files (size, path)"
find . /filesystem -xdev -type f -not -path '*/.git/*' -not -path '*/node_modules/*' -printf '%s %p\n' 2>/dev/null | head -300
echo "== tools"; for t in python3 pdftotext pdftoppm libreoffice soffice node; do command -v $t; done
python3 - <<'P' 2>/dev/null
import importlib.util as u
print("python modules:", *[m for m in "numpy scipy pandas openpyxl docx pptx fitz pypdf pdfplumber ezdxf ifcopenshell shapely matplotlib reportlab PIL cv2 yaml".split() if u.find_spec(m)])
P
"""


def retry_delay(header, text):
    """Seconds a rate-limited provider asks to wait: Retry-After, or Gemini's RetryInfo retryDelay."""
    with contextlib.suppress(TypeError, ValueError):
        return min(float(header), 300.0)
    found = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', text or "")
    return min(float(found.group(1)), 300.0) if found else 0.0


class ModelUnavailable(Exception):
    """The model gave no usable answer after every retry."""


class ContextOverflow(Exception):
    """The provider said the prompt is too long."""


@dataclasses.dataclass
class State:
    """What must survive if the task is cut off."""

    summary: str = ""
    ledger: str = ""
    model_calls: int = 0

    def final_message(self, failure=None):
        if self.summary:
            return self.summary
        reason = f" ({type(failure).__name__})" if failure else ""
        return (
            f"The work stopped before the final check{reason}. Files already written are the "
            "latest versions. Working notes:\n\n" + (self.ledger or "none")
        )


class Model:
    """Streaming Chat Completions client with retries; keeps provider-specific fields."""

    def __init__(self, link, state):
        self.link, self.state = link, state
        self.durations = []  # wall seconds of each successful model call
        self.last_start = 0.0
        self.reserve = 30  # seconds before the deadline at which no call may still run
        self.name = os.environ["MODEL_NAME"]
        self.url = os.environ["MODEL_BASE_URL"].rstrip("/") + "/chat/completions"
        key = os.environ.get("MODEL_API_KEY") or "none"
        # the environment's proxy settings are honoured (the only route out)
        self.http = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(30, read=CALL_TIMEOUT, write=120, pool=30),
        )
        self.context = env_int("PLE_CONTEXT_TOKENS", 0) or next(
            (size for word, size in CONTEXTS if word in self.name.lower()), 100_000
        )

    async def probe_context(self):
        """Fits the working context to a self-hosted server's window (llama.cpp's /props).

        A gateway without /props answers 404 and the defaults stay.
        """
        if os.environ.get("PLE_CONTEXT_TOKENS"):
            return
        root = self.url.rsplit("/chat/completions", 1)[0].removesuffix("/v1")
        try:
            reply = await self.http.get(root + "/props", timeout=20)
            window = int(reply.json()["default_generation_settings"]["n_ctx"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return
        if window > 4000:
            self.context = min(self.context, int(window * 0.85))

    def body(self, messages, tools):
        if "claude" in self.name.lower():  # Claude caches only where marked
            messages = list(messages)
            for i in {0, len(messages) - 1}:
                if isinstance(messages[i].get("content"), str) and messages[i]["content"]:
                    mark = {"type": "ephemeral"}
                    part = {"type": "text", "text": messages[i]["content"], "cache_control": mark}
                    messages[i] = {**messages[i], "content": [part]}
        body = {
            "model": self.name,
            "messages": messages,
            "max_tokens": min(MAX_TOKENS, self.context // 4),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            body["tools"] = tools
        if os.environ.get("PLE_REASONING_EFFORT"):
            body["reasoning_effort"] = os.environ["PLE_REASONING_EFFORT"]
        return body

    def call_seconds(self):
        """Typical wall time of one model call so far (upper median of the last 8)."""
        recent = sorted(self.durations[-8:])
        return recent[len(recent) // 2] if recent else 0.0

    async def chat(self, messages, tools=None):
        error, wait = None, 0.0
        for attempt in range(12):
            left = self.link.seconds_left() - self.reserve
            if left <= 0:
                break
            if attempt:
                await asyncio.sleep(min(max(wait, 2 ** min(attempt, 6) + random.random()), 120, left))
            elif MIN_CALL_GAP:  # a provider's requests-per-minute limit, kept on our side
                await asyncio.sleep(min(max(0.0, self.last_start + MIN_CALL_GAP - time.monotonic()), left))
            wait = 0.0
            try:
                began = self.last_start = time.monotonic()
                async with asyncio.timeout(max(left, 1)):
                    reply = await self._stream(self.body(messages, tools))
                self.durations.append(time.monotonic() - began)
                return reply
            except httpx.HTTPStatusError as exc:
                text = exc.response.text[:600]
                code = exc.response.status_code
                error = f"HTTP {code}: {text}"
                if code in (400, 413) and re.search(r"context|too long|too many tokens|exceed", text, re.I):
                    raise ContextOverflow(text) from exc
                if code not in (408, 409, 425, 429) and code < 500:
                    break  # the same request would fail again
                wait = retry_delay(exc.response.headers.get("retry-after"), text)
                if code != 429 and attempt >= 7:
                    break
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                if attempt >= 7:
                    break
            await self.link.tell(type="log", text=f"model call failed: {error}"[:300])
        raise ModelUnavailable(error or "no time left")

    async def _stream(self, body):
        text, calls, usage, ended = [], {}, {}, None
        async with self.http.stream("POST", self.url, json=body) as response:
            if response.status_code >= 400:
                await response.aread()
                response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise ValueError(f"error in stream: {event['error']}")
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    ended = choice.get("finish_reason") or ended
                    delta = choice.get("delta") or {}
                    text.append(delta.get("content") or "")
                    for part in delta.get("tool_calls") or []:
                        self._merge(calls, part)
        if ended is None:
            raise ValueError("the stream ended without a finish reason")
        self.state.model_calls += 1
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        await self.link.tell(
            type="usage",
            model=self.name,
            input_tokens=usage.get("prompt_tokens") or 0,
            output_tokens=usage.get("completion_tokens") or 0,
            cache_read_tokens=cached,
        )
        message = {"role": "assistant", "content": "".join(text)}
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        return message, ended

    @staticmethod
    def _merge(calls, part):
        index = part.get("index")
        if index is None:  # some providers send each call whole and without an index
            index = max(calls, default=-1) + 1 if part.get("id") or (part.get("function") or {}).get("name") else max(calls, default=0)
            if part.get("id") and calls and calls.get(index - 1, {}).get("id") == part["id"]:
                index -= 1
        call = calls.setdefault(
            index, {"id": f"call_{index}", "type": "function", "function": {"name": "", "arguments": ""}}
        )
        function = part.get("function") or {}
        call["id"] = part.get("id") or call["id"]
        call["function"]["name"] += function.get("name") or ""
        call["function"]["arguments"] += function.get("arguments") or ""
        # e.g. Gemini's thought signatures, which must be sent back unchanged
        call.update({k: v for k, v in part.items() if k not in ("index", "id", "type", "function") and v})
        call["function"].update({k: v for k, v in function.items() if k not in ("name", "arguments") and v})


class Apps:
    """Minimal MCP client over the evaluator's http request."""

    def __init__(self, link):
        self.link, self.tools, self.sessions = link, {}, {}
        self.ids = 0

    async def rpc(self, server, method, params=None, notify=False):
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.sessions.get(server["url"], {}),
        }
        body = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notify:
            self.ids += 1
            body["id"] = self.ids
        status, reply_headers, text = await self.link.http(server["url"], body, headers)
        if status >= 400:
            raise ValueError(f"MCP HTTP {status}: {text[:500]}")
        session_id = {k.lower(): v for k, v in reply_headers.items()}.get("mcp-session-id")
        if session_id:
            self.sessions.setdefault(server["url"], {})["Mcp-Session-Id"] = session_id
        if notify:
            return None
        for reply in self.replies(text):
            if reply.get("id") == body["id"]:
                if reply.get("error"):
                    raise ValueError(f"MCP error: {reply['error']}")
                return reply.get("result") or {}
        raise ValueError("MCP server sent no reply")

    @staticmethod
    def replies(text):
        if text.lstrip().startswith(("{", "[")):
            chunks = [text]
        else:  # server-sent events: one event per blank-line block
            chunks = []
            for block in re.split(r"\r?\n\r?\n", text):
                data = [line[5:].lstrip() for line in block.splitlines() if line.startswith("data:")]
                if data:
                    chunks.append("\n".join(data))
        for chunk in chunks:
            value = json.loads(chunk)
            yield from (value if isinstance(value, list) else [value])

    async def load(self):
        for server in self.link.mcp_servers:
            hello = await self.rpc(
                server,
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "ledger-harness", "version": "1"},
                },
            )
            version = hello.get("protocolVersion") or "2025-06-18"
            self.sessions.setdefault(server["url"], {})["MCP-Protocol-Version"] = version
            await self.rpc(server, "notifications/initialized", notify=True)
            cursor = None
            for _ in range(100):
                page = await self.rpc(server, "tools/list", {"cursor": cursor} if cursor else {})
                for item in page.get("tools") or []:
                    name = item["name"]
                    if name in self.tools:
                        name = f"{server.get('name')}.{name}"
                    self.tools[name] = (server, item)
                cursor = page.get("nextCursor")
                if not cursor:
                    break

    def search(self, query):
        words = re.findall(r"[a-z0-9]+", query.lower())
        if not words:
            return "\n".join(self.tools)
        scored = []
        for name, (_, item) in self.tools.items():
            description = (item.get("description") or "").lower()
            score = sum(3 * (w in name.lower()) + (w in description) for w in words)
            if score:
                scored.append((-score, name, item))
        scored.sort(key=lambda row: row[:2])
        return "\n\n".join(
            f"{name}: {(item.get('description') or '')[:600]}\ninput: {json.dumps(item.get('inputSchema'))[:2500]}"
            for _, name, item in scored[:8]
        ) or "no match; an empty query lists every name"

    async def call(self, name, arguments):
        if name not in self.tools:
            return f"no tool named {name!r}; use apps_search"
        server, item = self.tools[name]
        result = await self.rpc(server, "tools/call", {"name": item["name"], "arguments": arguments})
        parts = [
            block.get("text") if block.get("type") == "text" else f"[{block.get('type')} content not shown]"
            for block in result.get("content") or []
        ]
        body = "\n".join(p or "" for p in parts) or json.dumps(result.get("structuredContent") or {})
        return ("TOOL ERROR: " if result.get("isError") else "") + body


def task_folder(instruction, workdir):
    """The folder the instruction says the work happens in, else the evaluator's work directory."""
    found = re.search(r"working in `(/[^`\s]+)`", instruction)
    return (found.group(1) if found else workdir or "/app").rstrip("/") or "/"


def deliverable_paths(instruction, workdir):
    """File paths the instruction asks to write (in backticks, under an output folder).

    Relative paths such as `output/submission.zip` are taken from the task folder."""
    found, base = [], task_folder(instruction, workdir)
    quoted = re.findall(r"`((?:/|output|outputs|submission|deliverables?)[^`\s]*\.[A-Za-z0-9]{1,5})`", instruction)
    # also plain text such as "a script at output/solution.py" (12-26: one dev task names its file only so)
    plain = re.findall(r"(?<![\w`/.\-])((?:/[\w.\-]+)*/?(?:output|outputs|submission|deliverables?)/[\w.\-/]*?\.[A-Za-z0-9]{1,5})(?![\w/`])", instruction)
    for path in quoted + plain:
        if not path.startswith("/"):
            path = f"{base}/{path}"
        path = os.path.normpath(path)
        if re.search(r"/(output|outputs|submission|deliverables?)/", path) and path not in found:
            found.append(path)
    return found[:20]


MEMBER_EXT = "xlsx|xlsm|csv|json|md|pdf|dxf|docx|txt|ifc|py|yaml|yml|xml|html|svg|png|geojson"


def package_members(instruction, targets):
    """Bare file names in backticks that the zip deliverable probably holds.

    Names that are the project's own source files are dropped later, in the container."""
    names = []
    skip = {os.path.basename(t) for t in targets} | {"task.md", "readme.md", "instruction.md"}
    for name in re.findall(rf"`([A-Za-z0-9][\w.\-]*\.(?:{MEMBER_EXT}))`", instruction):
        if name.lower() not in skip and name not in names:
            names.append(name)
    return names[:30]


def member_shapes(instruction, members):
    """Sheets with their columns, csv columns and DXF layers named near each member's mentions.

    Used only for a placeholder when the project has no template for that member."""
    shapes = {}
    places = sorted((m.start(), name) for name in members for m in re.finditer(re.escape(f"`{name}`"), instruction))
    for i, (begin, name) in enumerate(places):
        end = places[i + 1][0] if i + 1 < len(places) else min(len(instruction), begin + 6000)
        part = instruction[begin:end]
        shape = shapes.setdefault(name, {})
        ext = os.path.splitext(name)[1].lower()
        if ext in (".xlsx", ".xlsm"):
            sheets = shape.setdefault("sheets", {})
            # bullets: "* `Name`: ... `a, b, c`" or "* **Name**: `a`, `b`, `c`"
            for bullet in re.finditer(r"(?m)^\s*[*-]\s+(?:\*\*|`)([A-Za-z][\w ]{0,30}?)(?:\*\*|`)\s*:(.*?)(?=^\s*[*-]\s|\n\s*\n|\Z)", part, re.S):
                sheets.setdefault(bullet.group(1).strip(), first_columns(bullet.group(2)))
            # table rows: "| `Name` | `a`, `b`, `c` ... |"
            for row in re.finditer(r"(?m)^\|\s*(?:\*\*|`)([A-Za-z][\w ]{0,30}?)(?:\*\*|`)\s*\|(.*)$", part):
                cell = row.group(2).split("|")[0]  # every backticked name in the columns cell
                names = [c.strip() for c in re.findall(r"`([^`\n]{1,40})`", cell)]
                sheets.setdefault(row.group(1).strip(), [c for c in names if re.fullmatch(r"[\w./%() -]{1,40}", c)][:40])
            for listed in re.finditer(r"[Ss]heets?[.:]?\s+((?:`[^`\n]{1,40}`(?:,\s*|\s+and\s+)?)+)", part):
                for sheet in re.findall(r"`([^`\n]{1,40})`", listed.group(1)):
                    rest = part[listed.end() : listed.end() + 300]
                    columns = re.match(r"\s*,?\s*columns?\s+", rest)
                    sheets.setdefault(sheet.strip(), first_columns(rest[columns.end() :]) if columns else [])
        elif ext == ".dxf":
            layers = shape.setdefault("layers", [])
            for listed in re.finditer(r"[Ll]ayers?:?\s+((?:`[^`\n]{1,40}`(?:,\s*|\s+and\s+)?)+)", part):
                layers += [l for l in re.findall(r"`([^`\n]{1,40})`", listed.group(1)) if l not in layers]
        elif ext == ".csv":
            columns = re.search(r"[Cc]olumns?:?\s+(.*)", part, re.S)
            if columns and not shape.get("columns"):
                shape["columns"] = first_columns(columns.group(1))
    return {k: v for k, v in shapes.items() if any(v.values())}


def expand_members(instruction, members, shapes):
    """Member names with a placeholder letter the instruction ranges over ("for each plant P in {A, B}")
    become one name per value; their sheets and columns are copied. 12-26: one dev task names its files
    `X_P.xlsx` for three plants, and a zip holding `X_P.xlsx` itself has none of the files the grader reads."""
    ranges = {}
    for var, values in re.findall(r"\b([A-Z][A-Za-z]?)\s+(?:in|\u2208)\s+\{([^{}\n]{1,300})\}", instruction):
        vals = [v.strip().strip("`*'\"") for v in values.split(",")]
        if vals and all(re.fullmatch(r"[\w\-]{1,30}", v) for v in vals):
            ranges.setdefault(var, vals)
    out, new_shapes = [], dict(shapes)
    for name in members:
        stem, ext = os.path.splitext(name)
        names = [stem]
        for var, vals in ranges.items():
            pattern = rf"(?<![A-Za-z0-9]){re.escape(var)}(?![A-Za-z0-9])"
            names = [re.sub(pattern, v, n) for n in names for v in vals] if any(re.search(pattern, n) for n in names) else names
        for n in names:
            if n + ext not in out:
                out.append(n + ext)
                if n != stem and name in shapes:
                    new_shapes[n + ext] = shapes[name]
        if names != [stem]:
            new_shapes.pop(name, None)
    return out[:40], new_shapes


def first_columns(text):
    """Column names from the first run of backticks: `a, b, c` or `a`, `b`, `c`."""
    run = re.search(r"((?:`[^`]{1,400}`(?:\s*,\s*|\s+and\s+|\s*)?)+)", text)
    if not run:
        return []
    columns = []
    for token in re.findall(r"`([^`]{1,400})`", run.group(1)):
        columns += [c.strip() for c in token.replace("\n", " ").split(",")]
    return [c for c in columns if re.fullmatch(r"[\w./%() -]{1,40}", c)][:40]


def tokens(value):
    """A cautious estimate: engineering text is full of digits, about 3 characters per token."""
    return len(json.dumps(value, ensure_ascii=False)) // 3


def stem_key(name):
    """A file name as the safety net matches it with a template (same rule as PACK's norm)."""
    stem = os.path.splitext(os.path.basename(name))[0].lower()
    return re.sub(r"(template|blank|empty)|[^a-z0-9]", "", stem)


READS = re.compile(
    r"^\s*(cd\s+[^;&|]+(&&|;)\s*)?(cat|head|tail|sed\s+-n|less|more|ls|pdftotext|pdfinfo|grep|rg|find|strings|"
    r"unzip\s+-l|wc|file|tree|python3?\s+-c)\b"
)
WRITES = re.compile(r"(?<![0-9&])>(?!&)|\.save\(|write|to_excel|to_csv|savefig|\brm\b|\bmv\b|\bcp\b|zip\s")


def reads_only(command):
    """A command that only reads (listing, printing, searching): running it twice gives nothing new."""
    return bool(READS.match(command)) and not WRITES.search(command)


def same(a, b):
    """Sheet and heading names compared without case, spacing, numbering or punctuation."""
    key = lambda t: re.sub(r"[^a-z0-9]", "", re.sub(r"^[\d.\s]+", "", str(t).lower()))
    return key(a) == key(b)


def leaf(sections, item):
    """A heading with no deeper heading right after it: one that should have its own text."""
    i = sections.index(item)
    return i + 1 >= len(sections) or sections[i + 1].get("level", 1) <= item.get("level", 1)


class Agent:
    def __init__(self, link, state):
        self.link, self.state = link, state
        self.model = Model(link, state)
        self.apps = Apps(link)
        self.tools = TOOLS + (MCP_TOOLS if link.mcp_servers else [])
        self.output_chars = min(24_000, int(self.model.context * 0.25))
        self.saved = 0
        self.finishes = 0
        self.wrapping_up = False
        self.done = False
        self.task_start = 0
        self.head = []
        self.turns = []
        self.targets = []  # deliverable paths named in the instruction
        self.pushed = False
        self.budget = link.seconds_left()
        # the end of the budget stays free for the safety net (at most a tenth of a short budget)
        self.reserve = max(20, min(RESERVE_SEC, self.budget * 0.1))
        self.model.reserve = self.reserve
        self.members, self.shapes = [], {}  # files the zip deliverable holds, and their tables
        self.owned = {}  # deliverable path -> stamp of the version the harness wrote
        self.net = {}  # deliverable path -> (parts the model wrote, parts in all)
        self.replies = 0  # model replies in the agent loop
        self.pushed_at = 0  # replies when the push was given
        self.escalated = False
        self.checklist = {}  # file name -> {"sheets": {sheet: header}, "sections": [titles]} it must fill
        self.gaps = []  # empty or missing sheets and sections of the latest check
        self.filled = -1  # sheets and sections with content at the latest check
        self.filled_at = 0  # replies when that number last went up
        self.ran = {}  # shell command -> reply at which it first ran
        self.templates = {}  # normalised template name -> its structure
        self.seeded = {}  # deliverable path -> stamp of a starting file the project put there
        self.stubs = []  # deliverable paths still holding that starting file

    # ---- context -------------------------------------------------------------

    def messages(self):
        # Append-only: nothing after the newest message changes from turn to turn, so the
        # provider's prompt cache (or llama.cpp's KV cache) covers everything already sent.
        return self.head + self.turns

    async def status(self, turn):
        """One line appended to the turn's last tool result: time left and deliverables on disk."""
        left = self.link.seconds_left()
        calls_left = int((left - self.reserve) / max(self.model.call_seconds(), 1))
        line = f"[{int(left // 60)} minutes left"
        if self.model.call_seconds() >= 30:  # worth saying only when calls are slow
            line += f", room for about {max(calls_left, 0)} more model calls"
        missing, drafts = [], []
        if self.targets and (self.pushed or self.owned):
            # after the push the harness keeps a version of every deliverable on disk
            await self.safety_net()
            stubs = await self.unchanged_stubs()
            missing = [t for t in self.targets if t not in self.net or t in stubs]
            drafts = [t for t, (yours, parts) in self.net.items() if t in self.owned and yours < parts]
        elif self.targets:
            probe = "for p in " + " ".join(map(shlex.quote, self.targets)) + '; do [ -s "$p" ] || echo "$p"; done'
            try:
                missing = (await self.link.exec(probe, 30))["output"].split()
                missing += [t for t in await self.unchanged_stubs() if t not in missing]
            except Exception as exc:  # `ok: false`: the status line is optional
                if type(exc).__name__ != "RequestFailed":
                    raise
        if self.targets:
            line += "; deliverables missing: " + (", ".join(missing) if missing else "none")
            if self.stubs:
                line += " (still the project's starting file, which is not graded as your work: " + ", ".join(self.stubs) + ")"
            if drafts:
                line += "; still placeholders from the harness: " + ", ".join(
                    f"{t} ({self.net[t][0]} of {self.net[t][1]} parts yours)" for t in drafts
                )
        line += "]"
        if missing and not self.pushed and (left < self.budget * (1 - EARLY_SHARE) or calls_left < 15):
            self.pushed, self.pushed_at = True, self.replies
            await self.safety_net()
            placed = [t for t in missing if t in self.owned]
            line += "\nA deliverable still does not exist. " + (
                (
                    "The harness has put a placeholder at " + ", ".join(placed) + ", built from the project's "
                    f"templates or as empty files of the right format; each part is also in {DRAFT}/"
                    + (f" ({', '.join(self.members)})" if self.members else "")
                    + ". Write a complete first version of every deliverable now with your best current values: "
                    "write each part under its exact name, for example in the output folder, and zip them to the "
                    "exact path. Until you write the deliverable yourself, the harness packs the newest files you "
                    "wrote under those names into it after every step. Refine afterwards."
                )
                if placed
                else "Write a complete first version of every missing deliverable now, at its exact path, with "
                "your best current values; refine it afterwards."
            )
        elif (
            drafts
            and not self.escalated
            and self.replies - self.pushed_at >= NUDGE_CALLS
            and not self.wrapping_up
        ):
            self.escalated = True
            line += (
                "\nThe deliverable is still the harness placeholder. Stop reading sources now. In your next reply, "
                f"call bash once with a Python script that writes every part with your best values from the ledger "
                f"(start from the files in {DRAFT}/, keep their sheet, key and layer names) and zips them to "
                + ", ".join(drafts)
                + ". State unknown values as assumptions in the design notes; improve them afterwards."
            )
        if self.targets and len(missing) < len(self.targets):
            line += await self.fill_line()
        return line

    async def stamps(self, paths):
        """size:mtime_ns of each path that is a file (the same stamp PACK uses)."""
        if not paths:
            return {}
        code = ("import json, os, sys; print(json.dumps({p: f'{os.stat(p).st_size}:{os.stat(p).st_mtime_ns}' "
                "for p in sys.argv[1:] if os.path.isfile(p) and not os.path.islink(p)}))")
        try:
            output = (await self.link.exec(f"python3 -c {shlex.quote(code)} " + " ".join(map(shlex.quote, paths)), 30))["output"]
            return json.loads(output.strip().splitlines()[-1])
        except (ValueError, IndexError, KeyError):
            return {}
        except Exception as exc:
            if type(exc).__name__ != "RequestFailed":
                raise
            return {}

    async def unchanged_stubs(self):
        """Deliverable paths that still hold the project's starting file (a stub is not a deliverable).

        12-26: two dev tasks ship `output/solution.py` as a stub; the grader refuses an unreplaced stub,
        but the harness counted the file as written and never pushed the model to replace it."""
        if not self.seeded:
            return []
        now = await self.stamps(list(self.seeded))
        self.stubs = [p for p, st in self.seeded.items() if now.get(p) == st]
        return self.stubs

    async def safety_net(self, final=False):
        """Leaves a version of every deliverable on disk that the model has not written itself.

        Runs PACK in the task container: the newest files the model wrote under the member names,
        else the project's templates, else minimal files of the right format. A deliverable the
        model wrote is never touched. Without Python in the container, the harness writes minimal
        files itself."""
        if not self.targets:
            return
        notes = (self.state.ledger or "") + ("\n\n## Summary\n\n" + self.state.summary if self.state.summary else "")
        spec = {
            "start": self.task_start,
            "workdir": task_folder(self.link.instruction, getattr(self.link, "workdir", "/app")),
            "notes": f"{SCRATCH}/notes.md",
            "scratch": SCRATCH,
            "draft": DRAFT,
            "owned": self.owned,
            "seeded": self.seeded,
            "final": final,
            "shapes": self.shapes,
            "targets": [{"path": t, "members": self.members if t.lower().endswith(".zip") else []} for t in self.targets],
        }
        output = ""
        try:
            await self.link.write(f"{SCRATCH}/notes.md", ("# Working notes\n\n" + (notes or "none")).encode())
            await self.link.write(f"{SCRATCH}/net.json", json.dumps(spec).encode())
            output = (await self.link.exec(f"python3 {SCRATCH}/pack.py {SCRATCH}/net.json", 120))["output"]
        except Exception as exc:
            if type(exc).__name__ not in ("RequestFailed", "Cancelled"):
                raise
            if type(exc).__name__ == "Cancelled":
                return
        rows = [line.split("\t") for line in output.splitlines() if line.startswith("NET\t")]
        for line in output.splitlines():
            if line.startswith("MEMBERS\t") and self.members:  # the source files among them are dropped
                with contextlib.suppress(ValueError):
                    self.members = [m for m in json.loads(line.split("\t", 2)[2]) if m in self.members] or self.members
        for row in rows:
            path, action, stamp = row[1], row[2], row[3]
            if action == "kept":
                self.owned.pop(path, None)
                self.net[path] = (1, 1)
            elif action == "seed":  # the project's starting file, left in place but not counted as written
                self.owned.pop(path, None)
                self.net[path] = (0, 1)
            else:
                self.owned[path] = stamp
                self.net[path] = (int(row[4]), int(row[5]))
        if not rows:  # e.g. no Python in the container
            await self.link.tell(type="log", text="safety net: packer gave no result; writing minimal files")
            await self.minimal_files(notes)
        elif final:
            await self.link.tell(type="log", text="safety net: " + "; ".join(f"{r[2]} {len(r) > 6 and r[6] or ''}"[:300] for r in rows))

    async def minimal_files(self, notes):
        """Writes a minimal file of the right format at each deliverable path that does not exist."""
        lib = {"__name__": "pack"}
        exec(compile(PACK, "pack", "exec"), lib)
        probe = "for p in " + " ".join(map(shlex.quote, self.targets)) + '; do [ -e "$p" ] || echo "$p"; done'
        try:
            absent = [p for p in (await self.link.exec(probe, 30))["output"].split() if p in self.targets]
        except Exception as exc:
            if type(exc).__name__ not in ("RequestFailed", "Cancelled"):
                raise
            return
        for path in absent:
            if path.lower().endswith(".zip"):
                names = self.members or ["notes.md"]
                data = lib["zip_bytes"]([(m, lib["minimal"](m, self.shapes.get(m), notes)) for m in names])
            else:
                data = lib["minimal"](path, self.shapes.get(os.path.basename(path)), notes)
            try:
                await self.link.exec(f"mkdir -p {shlex.quote(os.path.dirname(path))}", 30)
                await self.link.write(path, data)
                self.net[path] = (0, 1)
            except Exception as exc:
                if type(exc).__name__ not in ("RequestFailed", "Cancelled"):
                    raise

    # ---- deliverable checklist ---------------------------------------------------

    async def struct(self, args, timeout=60):
        """Runs STRUCT in the task container; [] when it cannot run (e.g. no Python there)."""
        try:
            output = (await self.link.exec(f"python3 {SCRATCH}/ledger_struct.py {args}", timeout))["output"]
            return json.loads(output.strip().splitlines()[-1])
        except (ValueError, IndexError, KeyError):
            return []
        except Exception as exc:
            if type(exc).__name__ != "RequestFailed":
                raise
            return []

    async def build_checklist(self):
        """What every deliverable file must hold: the sheets (with header rows) and sections of its
        template in the project, and the sheets the instruction names next to the file."""
        if not self.targets:
            return
        found = await self.struct("--templates " + shlex.quote(task_folder(self.link.instruction, getattr(self.link, "workdir", "/app"))))
        for t in found:
            if not t.get("error") and (t.get("sheets") or t.get("sections")):
                self.templates[stem_key(t["file"]) + os.path.splitext(t["file"])[1].lower()] = t
        names = []
        for target in self.targets:
            names += self.members if target.lower().endswith(".zip") else [os.path.basename(target)]
        for name in names:
            want = self.expected(name)
            if want:
                self.checklist[name] = want

    def expected(self, name):
        """The structure the file of this name must have, from its template and the instruction."""
        ext = os.path.splitext(name)[1].lower()
        template = self.templates.get(stem_key(name) + ext) or {}
        want = {}
        if template.get("sheets"):
            want["sheets"] = {sh["name"]: sh["header"] for sh in template["sheets"]}
            want["base"] = {sh["name"]: (sh["rows"], sh["cells"]) for sh in template["sheets"]}
        if template.get("sections"):
            want["sections"] = [x["title"] for x in template["sections"] if leaf(template["sections"], x)]
        for sheet, columns in ((self.shapes.get(name) or {}).get("sheets") or {}).items():
            if not any(same(sheet, known) for known in want.get("sheets") or {}):
                want.setdefault("sheets", {})[sheet] = columns
        return want

    def checklist_text(self):
        lines = []
        for name, want in self.checklist.items():
            lines.append(f"- `{name}`")
            for sheet, header in (want.get("sheets") or {}).items():
                columns = ", ".join(header[:25]) + (", ..." if len(header) > 25 else "")
                lines.append(f"  - sheet `{sheet}`" + (f": {columns}" if columns else ""))
            for title in want.get("sections") or []:
                lines.append(f"  - section `{title}`")
        return (
            "Every item below must hold content in the final files (from the instruction and the project's "
            "templates; keep the names exactly):\n" + "\n".join(lines)
        )[:6000]

    async def check_fill(self):
        """Sheets and sections of the deliverables still empty, compared with the checklist.

        Returns (gaps, filled, total), or None when the deliverables cannot be read."""
        found = [f for f in await self.struct(" ".join(map(shlex.quote, self.targets))) if not f.get("missing")]
        if not found:
            return None
        by_name = {}
        for f in found:
            by_name.setdefault(os.path.basename(f["file"]), f)
        keep = set(self.members) | {os.path.basename(t) for t in self.targets}
        names = [n for n in self.checklist if n in keep or not self.members]
        names += [n for n in by_name if n not in names and not n.lower().endswith(".zip")]
        gaps, filled, total = [], 0, 0
        for name in names:
            f, want = by_name.get(name), self.checklist.get(name) or self.expected(name)
            if f is None:
                total += 1
                gaps.append(f"`{name}` is not in the deliverable")
                continue
            if f.get("error"):
                total += 1
                gaps.append(f"`{name}` cannot be read ({f['error'][:80]})")
                continue
            got = {sh["name"]: sh for sh in f.get("sheets") or []}
            for sheet in want.get("sheets") or got:
                total += 1
                have = next((v for k, v in got.items() if same(k, sheet)), None)
                rows, cells = (want.get("base") or {}).get(sheet, (0, 0))
                if have is None:
                    gaps.append(f"`{name}` sheet `{sheet}` is missing")
                elif have["rows"] > rows or (rows and have["cells"] > cells):
                    filled += 1
                else:
                    gaps.append(f"`{name}` sheet `{sheet}` has no data rows")
            sections = f.get("sections") or []
            wanted = want.get("sections") or [x["title"] for x in sections if leaf(sections, x)]
            for title in wanted:
                total += 1
                have = next((x for x in sections if same(x["title"], title)), None)
                if have is None:
                    gaps.append(f"`{name}` section `{title}` is missing")
                elif have["chars"] < 40 and leaf(sections, have):
                    gaps.append(f"`{name}` section `{title}` is empty")
                else:
                    filled += 1
            if "header" in f and "sheets" not in f:  # csv
                total += 1
                if f["rows"]:
                    filled += 1
                else:
                    gaps.append(f"`{name}` has no data rows")
            if not wanted and "sections" in f and f.get("chars", 0) < 200:
                total += 1
                gaps.append(f"`{name}` is nearly empty")
        return gaps, filled, total

    def next_item(self, gap):
        """The columns to fill for a gap that names a sheet of the checklist."""
        found = re.match(r"`([^`]+)` sheet `([^`]+)`", gap)
        if not found:
            return ""
        header = ((self.checklist.get(found.group(1)) or {}).get("sheets") or {}).get(found.group(2)) or []
        return f" (columns: {', '.join(header[:20])})" if header else ""

    async def fill_line(self):
        """Status of the checklist, and a push back to the next empty item when the model stalls."""
        result = await self.check_fill()
        if result is None:
            return ""
        self.gaps, filled, total = result
        if filled > self.filled:
            self.filled, self.filled_at = filled, self.replies
        if not total:
            return ""
        line = f"\n[checklist: {filled} of {total} sheets/sections hold content"
        if self.gaps:
            shown = "; ".join(self.gaps[:8]) + (f"; and {len(self.gaps) - 8} more" if len(self.gaps) > 8 else "")
            line += f"; still empty: {shown}"
        line += "]"
        if self.gaps and not self.wrapping_up and self.replies - self.filled_at >= STALL_CALLS:
            self.filled_at = self.replies  # at most one push per stall period
            line += (
                f"\nNo sheet or section has been filled in the last {STALL_CALLS} steps. Stop reading sources now. "
                f"Next: {self.gaps[0]}{self.next_item(self.gaps[0])}. Fill it in your next step with your best values "
                "from the ledger (one record per row; state assumptions in the notes or findings), rewrite the "
                "deliverable, then go on to the next empty item."
            )
        return line

    async def fit(self, target=0.7):
        """Shrinks old tool output, then replaces old turns by a summary."""
        limit = int(self.model.context * target)
        for message in self.turns[:-8]:
            if tokens(self.messages()) <= limit:
                return
            for call in message.get("tool_calls") or []:  # superseded ledger copies
                if call["function"]["name"] == "ledger" and len(call["function"]["arguments"]) > 200:
                    call["function"]["arguments"] = json.dumps({"notes": "(superseded by a later version)"})
            content = message.get("content") or ""
            if message["role"] == "tool" and len(content) > 700:
                where = re.search(r"\[full output: \S+", content)
                pointer = f"\n{where.group(0)}" if where else ""
                message["content"] = content[:400] + f"\n[older output dropped]{pointer}"
        if tokens(self.messages()) > limit:
            await self.compact()

    async def compact(self):
        """Keeps the last turns that fit in a quarter of the context; summarises the rest."""
        cut, size = len(self.turns), 0
        while cut and size + tokens(self.turns[cut - 1]) < self.model.context * 0.25:
            cut -= 1
            size += tokens(self.turns[cut])
        # a tool result must follow the assistant message that asked for it
        while cut < len(self.turns) and self.turns[cut]["role"] == "tool":
            cut += 1
        old, self.turns = self.turns[:cut], self.turns[cut:]
        if not old:
            return
        transcript = "\n".join(
            f"{m['role']}: {(m.get('content') or '')[:1200]}"
            + "".join(f"\n  -> {c['function']['name']} {c['function']['arguments'][:600]}" for c in m.get("tool_calls") or [])
            for m in old
        )
        transcript = transcript[-int(self.model.context * 1.2) :]
        prompt = (
            "Summarise this work log for the engineer who continues it: findings with numbers, units and "
            "sources; the files already read and what each gave (so that they need not be read again); files "
            "written and the state of each sheet or section; what failed; what remains, as the next items to "
            "fill. No preamble.\n\n" + transcript
        )
        try:
            reply, _ = await self.model.chat([{"role": "user", "content": prompt}])
            summary = reply["content"]
        except (ModelUnavailable, ContextOverflow) as exc:
            summary = f"(summary unavailable: {exc}) The ledger and the files on disk are the record."
        ledger = self.state.ledger or "(empty)"
        gaps = "\n\n[Still empty in the deliverables]\n" + "\n".join(self.gaps[:20]) if self.gaps else ""
        self.turns.insert(
            0,
            {"role": "user", "content": f"[Summary of earlier work]\n{summary}\n\n[Your current ledger]\n{ledger}{gaps}"},
        )
        await self.link.tell(type="log", text=f"compacted {len(old)} messages")

    # ---- tools ---------------------------------------------------------------

    async def clip(self, text):
        if len(text) <= self.output_chars:
            return text
        self.saved += 1
        path = f"{SCRATCH}/out{self.saved}.txt"
        await self.link.write(path, text.encode())
        half = self.output_chars // 2
        return (
            f"{text[:half]}\n\n[... {len(text) - 2 * half} characters cut ...]\n\n{text[-half:]}\n"
            f"[full output: {path} ; read parts of it with sed -n]"
        )

    async def run_tool(self, name, raw):
        try:
            args = json.loads(raw or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as exc:
            return f"ERROR: the arguments are not valid JSON ({exc}). Send the call again."
        try:
            if name == "bash":
                # a command may not run into the time kept for the safety net
                room = int(self.link.seconds_left() - self.reserve)
                if room < 5:
                    return "ERROR: no time is left for commands; call finish."
                command = str(args["command"])
                reply = await self.link.exec(command, min(int(args.get("timeout_sec") or 120), room))
                note = " (timed out)" if reply.get("timed_out") else ""
                key = " ".join(command.split())
                seen = self.ran.setdefault(key, self.replies) if reads_only(command) else self.replies
                again = (
                    f"[You ran this same command at step {seen}. Take what you need into the ledger instead of "
                    "reading it again, and move on to the next empty item.]\n"
                    if seen != self.replies
                    else ""
                )
                return again + await self.clip(f"exit code {reply['exit_code']}{note}\n{reply['output']}")
            if name == "write_file":
                data = str(args["content"]).encode()
                await self.link.write(str(args["path"]), data)
                return f"wrote {len(data)} bytes to {args['path']}"
            if name == "ledger":
                self.state.ledger = str(args["notes"])[: self.model.context // 2]
                return "ledger saved"
            if name == "apps_search" and self.link.mcp_servers:
                return await self.clip(self.apps.search(str(args.get("query") or "")))
            if name == "apps_call" and self.link.mcp_servers:
                return await self.clip(await self.apps.call(str(args["name"]), args.get("arguments") or {}))
            if name == "finish":
                return await self.finish(args)
            return f"ERROR: there is no tool named {name!r}"
        except KeyError as exc:
            return f"ERROR: missing argument {exc}"
        except (ValueError, TypeError) as exc:
            return f"ERROR: {exc}"
        except Exception as exc:  # `ok: false` from the evaluator; the task goes on
            if type(exc).__name__ != "RequestFailed":
                raise
            return f"ERROR: {exc}"

    async def finish(self, args):
        paths = args.get("deliverables") or []
        if isinstance(paths, str):
            paths = [paths]
        paths = [str(p) for p in paths]
        self.state.summary = str(args.get("summary") or "")
        self.finishes += 1
        command = f"python3 {SCRATCH}/ledger_inspect.py {self.task_start} " + " ".join(map(shlex.quote, paths))
        reply = await self.link.exec(command, 120)
        report = reply["output"].strip() if paths else "no deliverable named"
        for path in paths:
            if path in self.owned and self.net.get(path, (1, 1))[0] < self.net.get(path, (1, 1))[1]:
                report += f"\n{path} -> PROBLEM: still the harness placeholder (parts from templates, not your work)"
        for path in await self.unchanged_stubs():
            report += f"\n{path} -> PROBLEM: still the project's starting file; replace it with your own work"
        result = await self.check_fill() if self.targets else None
        if result and result[0]:
            self.gaps = result[0]
            report += "\n" + "\n".join(f"PROBLEM: {gap}" for gap in result[0][:20])
        broken = bool(re.search(r"-> (MISSING|PROBLEM)|^PROBLEM:", report, re.M))
        rounds = AUDIT_ROUNDS + (2 if broken else 0)
        if self.wrapping_up or self.finishes > rounds:
            self.done = True
            return "accepted"
        return (
            f"NOT SUBMITTED YET. File check:\n{report}\n\n"
            + ("First fill every empty sheet and section listed above, one per step. " if result and result[0] else "")
            + "Now audit as a strict reviewer who did not do the "
            "work. Re-read the instruction above. For each requirement: open the deliverable, quote the value "
            "or section that answers it, and confirm the path, file format, field names, units, sign and "
            "rounding. Recompute the two or three results that matter most by an independent method, against "
            "the source files. Fix what is wrong, then call finish again with a corrected summary."
        )

    # ---- loop ----------------------------------------------------------------

    async def begin(self):
        await self.model.probe_context()
        self.output_chars = min(24_000, int(self.model.context * 0.25))
        await self.link.exec(f"mkdir -p {SCRATCH}")
        await self.link.write(f"{SCRATCH}/ledger_inspect.py", INSPECT.encode())
        await self.link.write(f"{SCRATCH}/pack.py", PACK.encode())
        await self.link.write(f"{SCRATCH}/ledger_struct.py", STRUCT.encode())
        clock = await self.link.exec("date +%s")
        found = re.search(r"\d{9,}", clock["output"])
        self.task_start = int(found.group(0)) if found else 0
        self.targets = deliverable_paths(self.link.instruction, getattr(self.link, "workdir", "/app"))
        if len(self.targets) == 1 and self.targets[0].lower().endswith(".zip"):
            self.members = package_members(self.link.instruction, self.targets)
            self.shapes = member_shapes(self.link.instruction, self.members)
            self.members, self.shapes = expand_members(self.link.instruction, self.members, self.shapes)
        self.seeded = await self.stamps(self.targets)  # starting files at a deliverable path
        await self.build_checklist()
        survey = await self.link.exec(SURVEY, 120)
        apps = ""
        if self.link.mcp_servers:
            try:
                await self.apps.load()
                names = ", ".join(self.apps.tools)
                apps = f"\n\n== project applications: {len(self.apps.tools)} tools (apps_search, apps_call)\n{names[:4000]}"
            except Exception as exc:  # the files may still be enough to work with
                apps = f"\n\n== project applications could not be listed: {exc}"
        opening = (
            f"# Assignment\n\n{self.link.instruction}\n\n# Container survey\n\n"
            f"{await self.clip(survey['output'])}{apps}\n\n"
            + (f"# Deliverable checklist\n\n{self.checklist_text()}\n\n" if self.checklist else "")
            + "Start by writing the ledger: deliverables with exact paths and formats, constraints, and a short plan"
            + (
                " with one line per checklist item (sheet or section): the source files that supply it and how "
                "you will compute it. Then fill the items one at a time and mark each done in the ledger."
                if self.checklist
                else "."
            )
        )
        self.head = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": opening}]

    async def run(self):
        await self.begin()
        budget = self.link.seconds_left()
        wrap_up = min(WRAP_UP_SEC, budget * 0.25)
        idle = 0
        for turn in range(MAX_TURNS):
            left = self.link.seconds_left()
            if left < self.reserve + 15:
                break
            # a slow model gets the closing request early enough for several more calls
            closing = max(wrap_up, min(4 * self.model.call_seconds(), budget * 0.5))
            if not self.wrapping_up and (left < closing or turn >= MAX_TURNS - 12):
                self.wrapping_up = True
                await self.safety_net()  # from here on a version of every deliverable is on disk
                drafts = [t for t, (yours, parts) in self.net.items() if t in self.owned and yours < parts]
                self.turns.append(
                    {
                        "role": "user",
                        "content": "Time is nearly up. Make sure every deliverable exists at its exact path "
                        "with your best values now, then call finish."
                        + (
                            " These are still placeholders from the harness, with parts from the templates: "
                            + ", ".join(drafts)
                            + f". Overwrite the parts in {DRAFT}/ or write them under their names with your "
                            "values first; the harness packs the newest of them into the deliverable."
                            if drafts
                            else ""
                        )
                        + (
                            " Still empty at the last check: " + "; ".join(self.gaps[:10])
                            + ". Fill as many of them as you can with your best values first."
                            if self.gaps
                            else ""
                        ),
                    }
                )
            await self.fit()
            try:
                reply, ended = await self.model.chat(self.messages(), self.tools)
            except ContextOverflow:
                self.model.context = int(self.model.context * 0.7)
                if self.model.context < 6000:
                    raise ModelUnavailable("the assignment does not fit the model's context") from None
                await self.compact()
                continue
            self.replies += 1
            calls = reply.get("tool_calls") or []
            for call in calls:  # ids must be unique over the conversation
                if call["id"].startswith("call_") and len(call["id"]) < 9:
                    call["id"] = f"call_{turn}_{call['id'][5:]}"
            if not calls:
                idle += 1
                if idle >= 4:
                    self.state.summary = self.state.summary or reply["content"]
                    break
                if reply["content"].strip():
                    self.turns.append(reply)
                hint = "Your reply was cut off; use smaller steps. " if ended == "length" else ""
                self.turns.append(
                    {"role": "user", "content": hint + "Use a tool to continue, or call finish if the work is complete."}
                )
                continue
            idle = 0
            self.turns.append(reply)
            for call in calls:
                function = call["function"]
                began = time.monotonic()
                result = await self.run_tool(function["name"], function["arguments"])
                await self.link.tell(
                    type="log",
                    # sizes only: task content must not be logged
                    text=f"[{turn}] {function['name']} ({len(function['arguments'])} chars) -> "
                    f"{len(result)} chars in {time.monotonic() - began:.1f}s",
                )
                if result.startswith("ERROR: the arguments are not valid JSON"):
                    function["arguments"] = "{}"  # some providers refuse a history with broken JSON
                self.turns.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            if self.done:
                return
            self.turns[-1]["content"] += "\n\n" + await self.status(turn)


async def solve(link, state):
    agent = Agent(link, state)
    try:
        await agent.run()
    finally:
        # whatever ended the loop (finish, time, a model failure), no deliverable is left missing
        cancelled = getattr(link, "cancelled", None)
        if agent.task_start and not (cancelled and cancelled.is_set()):
            try:
                await asyncio.wait_for(agent.safety_net(final=True), max(5, link.seconds_left() - 5))
            except Exception as exc:  # the run's own outcome matters more than the net's
                with contextlib.suppress(Exception):
                    await link.tell(type="log", text=f"safety net failed: {type(exc).__name__}: {exc}"[:500])
        await agent.model.http.aclose()
