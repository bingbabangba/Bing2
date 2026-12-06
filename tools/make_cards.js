// 인스타 카드뉴스 이미지 생성: node tools/make_cards.js
const { chromium } = require('playwright');
const path = require('path');
const OUT = path.join(__dirname, '..', 'products/smallbiz-prompt-kit/marketing/cards');
const cards = [
  { big: '리뷰 답글,<br>아직도 직접 쓰세요?', small: 'AI한테 이렇게 시키면 1분', tag: '사장님 AI 문구 팁' },
  { big: '❌ "답글 써 줘"', small: '이렇게만 하면 어색한 답글이 나와요.<br>AI는 우리 가게를 모르니까요.', tag: '흔한 실수' },
  { big: '✅ ① 가게와<br>말투 알려 주기', small: '"너는 망원동 카페 사장이야.<br>친근한 존댓말로 써 줘"', tag: '방법 1' },
  { big: '✅ ② 리뷰 속 메뉴<br>언급시키기', small: '"리뷰에 나온 메뉴나 경험을<br>한 번 언급해 줘"', tag: '방법 2' },
  { big: '✅ ③ 금지어<br>정해 주기', small: '"이모지 남용, \'고객님\' 호칭,<br>과장된 표현은 쓰지 마"', tag: '방법 3' },
  { big: '전체 프롬프트는<br>캡션에 👇', small: '불만·허위 리뷰 대응, 인스타·플레이스 문구는<br>프로필 링크의 사장님 AI 문구 키트에', tag: '저장해 두세요' },
];
const html = (c, i) => `<!DOCTYPE html><html><meta charset="utf-8"><style>
body{margin:0;width:1080px;height:1350px;font-family:'NanumSquareRound','NanumGothic',sans-serif;background:#fff7ef;display:flex;flex-direction:column;justify-content:center;padding:0 100px;box-sizing:border-box;color:#2b2b2b}
.tag{display:inline-block;background:#f2994a;color:#fff;font-size:34px;font-weight:700;padding:12px 28px;border-radius:40px;margin-bottom:60px;align-self:flex-start}
.big{font-size:92px;font-weight:800;line-height:1.25;letter-spacing:-2px}
.small{font-size:42px;line-height:1.6;margin-top:60px;color:#555}
.page{position:absolute;bottom:70px;right:100px;font-size:30px;color:#c0561b;font-weight:700}
</style><body><div class="tag">${c.tag}</div><div class="big">${c.big}</div><div class="small">${c.small}</div><div class="page">${i + 1} / ${cards.length}</div></body></html>`;
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1080, height: 1350 } });
  for (const [i, c] of cards.entries()) {
    await p.setContent(html(c, i));
    await p.screenshot({ path: path.join(OUT, `card-${i + 1}.png`) });
  }
  await b.close();
  console.log('done', cards.length);
})();
