"""Render docs/MATH.md to docs/MATH.pdf with the formulas actually typeset.

``docs/MATH.md`` is the formula reference: every equation the pipeline computes,
each carrying the ``file:line`` that implements it. On GitHub the LaTeX renders;
in a printed paper draft it has to render too, which is what this script is for.

Layout is HTML printed by headless Chrome or Edge — the same route
``make_pipeline_pdf.py`` takes, for the same reason: real page breaks and
Vietnamese typography without a LaTeX toolchain.

Math is typeset by **MathJax tex-svg**, which emits inline SVG and therefore
needs no web-font files at print time. ``mtextInheritFont`` is on so that
``\\text{ngược lại}`` inside a formula is drawn with the page's own font —
MathJax's TeX fonts carry no Vietnamese diacritics and would otherwise print
tofu. The 2 MB bundle is fetched once to ``docs/_assets`` (gitignored) and
reused.

    python scripts/make_math_pdf.py
    python scripts/make_math_pdf.py --keep-html      # leave the intermediate
    python scripts/make_math_pdf.py --screenshot     # also write a PNG of page 1
"""

from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MATHJAX_URL = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js"
MATHJAX_LOCAL = os.path.join(REPO, "docs", "_assets", "tex-svg.js")

BROWSERS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium", "chromium-browser", "microsoft-edge",
)


def find_browser() -> str:
    for b in BROWSERS:
        if os.path.isfile(b) or shutil.which(b):
            return b
    raise SystemExit("[pdf] no Chrome/Edge found; install one or print the HTML by hand")


def fetch_mathjax(path: str = MATHJAX_LOCAL) -> str:
    """The tex-svg bundle, downloaded once. Kept out of git: it is 2 MB of vendor."""
    if os.path.isfile(path) and os.path.getsize(path) > 500_000:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"[pdf] fetching MathJax -> {os.path.relpath(path, REPO)}")
    with urllib.request.urlopen(MATHJAX_URL, timeout=120) as r:
        data = r.read()
    if len(data) < 500_000:
        raise SystemExit(f"[pdf] MathJax download looks truncated ({len(data)} bytes)")
    with open(path, "wb") as f:
        f.write(data)
    return path


# ---------------------------------------------------------------------------
# Markdown -> HTML, for the subset docs/MATH.md uses.
#
# Math is pulled out FIRST and replaced by placeholders, so neither the inline
# formatter nor the table splitter can touch a formula. It goes back in at the
# very end, HTML-escaped: MathJax reads textContent, so `&lt;` arrives at the
# typesetter as `<` while the HTML parser never sees a stray tag.
# ---------------------------------------------------------------------------
SENTINEL = "\x00"
_DISPLAY_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_RE = re.compile(r"(?<!\$)\$(?!\s)([^$\n]*?)(?<!\s)\$(?!\$)")


class Math:
    def __init__(self) -> None:
        self.spans: list[tuple[str, str]] = []   # (kind, tex)

    def stash(self, text: str) -> str:
        def take(kind):
            def sub(m):
                self.spans.append((kind, m.group(1)))
                return f"{SENTINEL}M{len(self.spans) - 1}{SENTINEL}"
            return sub
        text = _DISPLAY_RE.sub(take("display"), text)
        return _INLINE_RE.sub(take("inline"), text)

    def restore(self, text: str) -> str:
        def sub(m):
            kind, tex = self.spans[int(m.group(1))]
            body = html.escape(tex, quote=False)
            return f"\\[{body}\\]" if kind == "display" else f"\\({body}\\)"
        return re.sub(rf"{SENTINEL}M(\d+){SENTINEL}", sub, text)


_CODE_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_EM_RE = re.compile(r"(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def inline(text: str) -> str:
    """Escape, then re-introduce the few inline marks MATH.md uses.

    Bold before italic: `**x**` must not be read as an empty `*` emphasis
    wrapping `*x*`.
    """
    out = html.escape(text, quote=False)
    out = _CODE_RE.sub(lambda m: f"<code>{m.group(1)}</code>", out)
    out = _BOLD_RE.sub(lambda m: f"<strong>{m.group(1)}</strong>", out)
    out = _EM_RE.sub(lambda m: f"<em>{m.group(1)}</em>", out)
    out = _LINK_RE.sub(lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', out)
    return out


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def _is_rule(row: str) -> bool:
    return bool(re.fullmatch(r"[\s|:\-]+", row)) and "-" in row


def render_table(rows: list[str]) -> str:
    head, body = _cells(rows[0]), [_cells(r) for r in rows[2:]]
    out = ["<table><thead><tr>"]
    out += [f"<th>{inline(c)}</th>" for c in head]
    out.append("</tr></thead><tbody>")
    for r in body:
        out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def markdown(src: str) -> tuple[str, list[tuple[int, str]]]:
    """Returns (html body, table of contents as [(level, title)])."""
    lines = src.split("\n")
    out: list[str] = []
    toc: list[tuple[int, str]] = []
    i, n = 0, len(lines)
    para: list[str] = []
    quote: list[str] = []
    bullets: list[str] = []

    def flush_para():
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
            para.clear()

    def flush_quote():
        if quote:
            out.append(f"<blockquote>{inline(' '.join(quote))}</blockquote>")
            quote.clear()

    def flush_bullets():
        if bullets:
            items = "".join(f"<li>{inline(b)}</li>" for b in bullets)
            out.append(f"<ul>{items}</ul>")
            bullets.clear()

    def flush_all():
        flush_para(); flush_quote(); flush_bullets()

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            flush_all(); i += 1; continue

        # a stashed display formula sits alone on its line
        if re.fullmatch(rf"{SENTINEL}M\d+{SENTINEL}", stripped):
            flush_all()
            out.append(f'<div class="eq">{stripped}</div>')
            i += 1
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            flush_all()
            lvl, title = len(m.group(1)), m.group(2)
            slug = f"s{len(toc)}"
            if lvl <= 2:
                toc.append((lvl, title))
            cls = ' class="sec"' if lvl == 2 else ""
            out.append(f'<h{lvl} id="{slug}"{cls}>{inline(title)}</h{lvl}>')
            i += 1
            continue

        if re.fullmatch(r"-{3,}", stripped):
            flush_all(); i += 1; continue          # the `##` already breaks the page

        if stripped.startswith(">"):
            flush_para(); flush_bullets()
            quote.append(stripped.lstrip("> ").rstrip())
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and _is_rule(lines[i + 1]):
            flush_all()
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            out.append(render_table(rows))
            continue

        if re.match(r"^[-*]\s+", stripped):
            flush_para(); flush_quote()
            bullets.append(re.sub(r"^[-*]\s+", "", stripped))
            i += 1
            continue

        flush_quote(); flush_bullets()
        para.append(stripped)
        i += 1

    flush_all()
    return "\n".join(out), toc


# ---------------------------------------------------------------------------
CSS = """
@page { size: A4; margin: 15mm 14mm 16mm 14mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
       font-size: 9.6pt; line-height: 1.55; color: #0f172a; margin: 0;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }
h1 { font-size: 20pt; line-height: 1.2; margin: 0 0 4px; letter-spacing: -0.4px; }
h2 { font-size: 13pt; margin: 0 0 12px; padding-bottom: 6px; letter-spacing: -0.2px;
     border-bottom: 2px solid #0b6bcb; color: #0b4a8f; }
h2.sec { break-before: page; margin-top: 0; }
h3 { font-size: 10.6pt; margin: 16px 0 6px; color: #1e293b; }
h4 { font-size: 9.8pt; margin: 12px 0 4px; color: #334155; }
p { margin: 6px 0; text-align: justify; hyphens: auto; }
a { color: #0b6bcb; text-decoration: none; }
code { font-family: ui-monospace, Consolas, "Cascadia Mono", monospace;
       font-size: 8.5pt; background: #f1f5f9; padding: 1px 4px; border-radius: 3px;
       color: #0f3c6e; word-break: break-word; }
strong { color: #0b4a8f; }
ul { margin: 6px 0; padding-left: 20px; }
li { margin: 3px 0; }
blockquote { margin: 10px 0; padding: 8px 12px; background: #fff8e6;
             border-left: 3px solid #f0a92b; border-radius: 0 4px 4px 0;
             font-size: 9.2pt; break-inside: avoid; }
blockquote code { background: #f6ecd6; }
div.eq { margin: 10px 0; text-align: center; break-inside: avoid; overflow-x: hidden; }
table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 8.6pt;
        break-inside: avoid; }
th { background: #eef4fb; text-align: left; font-weight: 700; color: #0b4a8f;
     border-bottom: 1.5px solid #c3d7ef; }
th, td { padding: 4px 7px; vertical-align: top; border-bottom: 1px solid #e6edf5; }
tbody tr:nth-child(even) { background: #fafcfe; }
td code { font-size: 7.9pt; padding: 0 3px; }

/* cover + contents */
.cover { break-after: page; padding-top: 28mm; }
.cover .sub { font-size: 11pt; color: #475569; margin: 10px 0 0; }
.cover .meta { margin-top: 26mm; font-size: 8.8pt; color: #64748b; line-height: 1.9; }
.cover .meta b { color: #0f172a; font-weight: 600; }
.rule { height: 3px; background: #0b6bcb; width: 64px; margin: 18px 0 0; }
.toc { break-after: page; }
.toc h2 { break-before: auto; }
.toc ol { list-style: none; padding: 0; margin: 0; counter-reset: s; }
.toc li { display: flex; align-items: baseline; gap: 6px; padding: 3.5px 0;
          border-bottom: 1px dotted #dbe4ee; font-size: 9.4pt; }
.toc li .n { font-variant-numeric: tabular-nums; color: #0b6bcb; font-weight: 600;
             min-width: 18px; }

mjx-container { font-size: 96% !important; }
mjx-container[display="true"] { margin: 0 !important; }
"""

MATHJAX_CFG = """
window.MathJax = {
  tex: { inlineMath: [['\\\\(', '\\\\)']], displayMath: [['\\\\[', '\\\\]']],
         packages: {'[+]': ['ams', 'boldsymbol']} },
  svg:  { fontCache: 'global', mtextInheritFont: true, scale: 1.0 },
  options: { enableMenu: false },
  startup: { typeset: true }
};
"""


def build_html(md_path: str, mathjax_js: str) -> str:
    src = open(md_path, encoding="utf-8").read()
    math = Math()
    body_md = math.stash(src)

    # the first heading becomes the cover, not a section
    first = re.match(r"^#\s+(.*?)\n", body_md)
    title = first.group(1) if first else "MATH"
    body_md = body_md[first.end():] if first else body_md

    body, toc = markdown(body_md)
    body = math.restore(body)

    items = "".join(
        f'<li><span class="n">{i + 1}</span><span>{inline(t.split(maxsplit=1)[-1] if t[0].isdigit() else t)}</span></li>'
        for i, (lvl, t) in enumerate(toc) if lvl == 2)

    n_eq = sum(1 for k, _ in math.spans if k == "display")
    n_inline = len(math.spans) - n_eq
    cover = f"""
<section class="cover">
  <h1>{inline(title)}</h1>
  <div class="rule"></div>
  <p class="sub">Mọi công thức được trích từ mã nguồn thật trong <code>src/evidencekd/</code>,
     kèm <code>file:line</code> để đối chiếu.</p>
  <div class="meta">
    <b>Kho mã</b> &nbsp; EvidenceKD-MedVQA<br>
    <b>Nguồn</b> &nbsp; docs/MATH.md<br>
    <b>Dựng lại</b> &nbsp; python scripts/make_math_pdf.py<br>
    <b>Nội dung</b> &nbsp; {len(toc)} phần · {n_eq} công thức hiển thị · {n_inline} biểu thức nội dòng
  </div>
</section>
<section class="toc"><h2>Mục lục</h2><ol>{items}</ol></section>"""

    with open(mathjax_js, encoding="utf-8") as f:
        mj = f.read()
    return ("<!doctype html><html lang=\"vi\"><head><meta charset=\"utf-8\">"
            f"<title>{html.escape(title)}</title><style>{CSS}</style>"
            f"<script>{MATHJAX_CFG}</script><script>{mj}</script></head>"
            f"<body>{cover}{body}</body></html>")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--md", default=os.path.join(REPO, "docs", "MATH.md"))
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "MATH.pdf"))
    ap.add_argument("--keep-html", action="store_true")
    ap.add_argument("--screenshot", action="store_true",
                    help="also render a PNG of the first screenful, to eyeball the glyphs")
    args = ap.parse_args()

    doc = build_html(args.md, fetch_mathjax())
    html_path = os.path.splitext(args.out)[0] + ".html"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(html_path, "w", encoding="utf-8").write(doc)
    print(f"[pdf] html {len(doc) / 1024 / 1024:.1f} MB (MathJax nhúng sẵn)")

    browser = find_browser()
    url = "file:///" + html_path.replace("\\", "/")
    common = [browser, "--headless=new", "--disable-gpu",
              "--run-all-compositor-stages-before-draw", "--virtual-time-budget=60000"]
    subprocess.run(common + ["--no-pdf-header-footer", f"--print-to-pdf={args.out}", url],
                   check=False, capture_output=True)
    if args.screenshot:
        png = os.path.splitext(args.out)[0] + "_preview.png"
        subprocess.run(common + ["--window-size=1240,1754", f"--screenshot={png}", url],
                       check=False, capture_output=True)
        print(f"[pdf] preview -> {png}")

    if not args.keep_html and os.path.exists(html_path):
        os.remove(html_path)
    if not os.path.exists(args.out):
        raise SystemExit(f"[pdf] {browser} produced no file")
    print(f"[pdf] wrote {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
