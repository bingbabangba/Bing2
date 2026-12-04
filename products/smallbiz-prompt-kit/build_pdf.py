"""키트 마크다운을 하나의 PDF로 묶는다.  python3 build_pdf.py  (필요: pip install markdown, node playwright)"""
import pathlib, subprocess, markdown

HERE = pathlib.Path(__file__).parent
PARTS = ["01-review-replies.md", "02-instagram-posts.md", "03-naver-place.md",
         "04-negative-reviews.md", "05-season-calendar.md", "examples/cafe.md", "examples/restaurant.md", "examples/salon.md", "examples/workshop.md"]
CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: 'NanumGothic','Nanum Gothic','Malgun Gothic',sans-serif; font-size: 11pt; line-height: 1.65; color:#222; }
h1 { font-size: 20pt; border-bottom: 3px solid #f2994a; padding-bottom: 6px; page-break-before: always; }
h1.cover { page-break-before: avoid; font-size: 30pt; border: none; margin-top: 40mm; }
h2 { font-size: 14pt; color:#c0561b; margin-top: 18pt; }
pre { background:#fff7ef; border-left: 4px solid #f2994a; padding: 10px 12px; white-space: pre-wrap; font-family: inherit; font-size: 10.5pt; page-break-inside: avoid; }
code { font-family: inherit; }
blockquote { background:#f5f5f5; margin:0; padding:8px 14px; border-left:4px solid #bbb; }
table { border-collapse: collapse; width:100%; font-size:10pt; } td,th { border:1px solid #ddd; padding:5px 7px; } th { background:#fbe3cf; }
.toc li { margin: 4px 0; }
"""
cover = """<h1 class="cover">사장님 AI 문구 키트</h1>
<p style="font-size:14pt">리뷰 답글 · 인스타그램 · 네이버 플레이스 · 악성 리뷰 대응 · 시즌 캘린더</p>
<p>ChatGPT, Claude, 제미나이 등 아무 AI 채팅창에 복사하고 <b>{ }</b> 부분만 바꿔 쓰세요.</p>
<h2>목차</h2><ol class="toc"><li>리뷰 답글</li><li>인스타그램 게시물</li><li>네이버 플레이스</li><li>악성·허위 리뷰 대응</li><li>12개월 시즌 캘린더</li><li>업종별 완성 예시</li></ol>"""
body = cover + "".join(markdown.markdown((HERE / p).read_text(encoding="utf-8"), extensions=["tables", "fenced_code"]) for p in PARTS)
html = f"<!DOCTYPE html><html lang='ko'><meta charset='utf-8'><style>{CSS}</style><body>{body}</body></html>"
(HERE / "dist").mkdir(exist_ok=True)
src = HERE / "dist" / "kit.html"; src.write_text(html, encoding="utf-8")
out = HERE / "dist" / "사장님-AI-문구-키트.pdf"
js = f"""const {{chromium}}=require('playwright');(async()=>{{const b=await chromium.launch();const p=await b.newPage();
await p.goto('file://{src.resolve()}');await p.pdf({{path:{str(out.resolve())!r},format:'A4',printBackground:true}});await b.close();}})();"""
subprocess.run(["node", "-e", js], check=True)
print("PDF:", out)
