"""마크다운 여러 개를 표지 포함 PDF 하나로 묶는다.

python3 tools/build_pdf.py --out OUT.pdf --title "제목" --subtitle "부제" [--lang ko|en] a.md b.md ...
필요: pip install markdown, node playwright (Chromium), 한글은 나눔고딕 글꼴.
"""
import argparse, html, pathlib, subprocess, tempfile, markdown

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: %s; font-size: 11pt; line-height: 1.65; color:#222; }
h1 { font-size: 20pt; border-bottom: 3px solid #f2994a; padding-bottom: 6px; page-break-before: always; }
h1.cover { page-break-before: avoid; font-size: 30pt; border: none; margin-top: 40mm; }
h2 { font-size: 14pt; color:#c0561b; margin-top: 18pt; }
pre { background:#fff7ef; border-left: 4px solid #f2994a; padding: 10px 12px; white-space: pre-wrap; font-family: inherit; font-size: 10.5pt; page-break-inside: avoid; }
code { font-family: inherit; }
blockquote { background:#f5f5f5; margin:0; padding:8px 14px; border-left:4px solid #bbb; }
table { border-collapse: collapse; width:100%%; font-size:10pt; } td,th { border:1px solid #ddd; padding:5px 7px; } th { background:#fbe3cf; }
"""
FONTS = {"ko": "'NanumGothic','Nanum Gothic','Malgun Gothic',sans-serif", "en": "'Liberation Sans',Arial,'Helvetica Neue',sans-serif"}

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--title", required=True)
ap.add_argument("--subtitle", default=""); ap.add_argument("--lang", default="ko"); ap.add_argument("files", nargs="+")
a = ap.parse_args()
cover = f"<h1 class='cover'>{html.escape(a.title)}</h1><p style='font-size:14pt'>{html.escape(a.subtitle)}</p>"
body = cover + "".join(markdown.markdown(pathlib.Path(f).read_text(encoding="utf-8"), extensions=["tables", "fenced_code"]) for f in a.files)
doc = f"<!DOCTYPE html><html lang='{a.lang}'><meta charset='utf-8'><style>{CSS % FONTS[a.lang]}</style><body>{body}</body></html>"
out = pathlib.Path(a.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as t:
    t.write(doc)
js = f"const {{chromium}}=require('playwright');(async()=>{{const b=await chromium.launch();const p=await b.newPage();await p.goto('file://{t.name}');await p.pdf({{path:{str(out)!r},format:'A4',printBackground:true}});await b.close();}})();"
subprocess.run(["node", "-e", js], check=True)
pathlib.Path(t.name).unlink()
print("PDF:", out)
