// 판매처용 커버 이미지 (1280×720, 정사각 600×600): node tools/make_covers.js
const { chromium } = require('playwright');
const path = require('path');
const R = path.join(__dirname, '..', 'products');
const covers = [
  { out: 'smallbiz-prompt-kit/dist/cover', lang: 'ko', big: '리뷰 답글,<br>1분이면 끝', small: '사장님 AI 문구 키트', chips: ['리뷰 답글', '악성 리뷰 대응', '인스타', '네이버 플레이스', '업종별 예시'] },
  { out: 'review-reply-kit-en/dist/cover', lang: 'en', big: 'Reply to every review<br>in 60 seconds', small: 'AI Prompt Kit for Small Business Owners', chips: ['Google', 'Yelp', 'TripAdvisor', 'Fake reviews', 'Social posts'] },
  { out: 'job-prep-kit/dist/cover', lang: 'ko', big: '자소서·면접,<br>내 경험으로 쓰기', small: '취업 준비 AI 프롬프트 키트', chips: ['자기소개서', '모의 면접', '이력서', '기업 분석', '지어내지 않는 AI'] },
];
const html = (c, w, h) => `<!DOCTYPE html><html><meta charset="utf-8"><style>
body{margin:0;width:${w}px;height:${h}px;box-sizing:border-box;padding:${w > h ? '70px 90px' : '50px'};background:linear-gradient(135deg,#fff7ef,#fde2c8);
font-family:${c.lang === 'ko' ? "'NanumSquareRound','NanumGothic'" : "'Liberation Sans',Arial"},sans-serif;color:#2b2b2b;display:flex;flex-direction:column;justify-content:center}
.small{font-size:${w > h ? 34 : 26}px;font-weight:700;color:#c0561b;margin-bottom:22px}
.big{font-size:${w > h ? 84 : 56}px;font-weight:800;line-height:1.2;letter-spacing:-1px}
.chips{margin-top:40px;display:flex;flex-wrap:wrap;gap:12px}
.chip{background:#f2994a;color:#fff;font-size:${w > h ? 26 : 20}px;font-weight:700;padding:8px 20px;border-radius:30px}
</style><body><div class="small">${c.small}</div><div class="big">${c.big}</div><div class="chips">${c.chips.map(x => `<span class="chip">${x}</span>`).join('')}</div></body></html>`;
(async () => {
  const b = await chromium.launch();
  for (const c of covers) for (const [w, h, sfx] of [[1280, 720, ''], [600, 600, '-square']]) {
    const p = await b.newPage({ viewport: { width: w, height: h } });
    await p.setContent(html(c, w, h));
    await p.screenshot({ path: path.join(R, `${c.out}${sfx}.png`) });
    await p.close();
  }
  await b.close();
  console.log('ok');
})();
