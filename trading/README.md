# 자동매매 봇 설치 안내 (운영자 PC에서 실행)

이 클라우드 환경에서는 증권사 서버에 접속할 수 없고 API 비밀키를 안전하게 둘 곳도 없습니다. 그래서 **봇은 운영자 PC에서 돌리고**, AI는 3시간마다 코드·전략·매매 기록을 점검·개선합니다.

## 전략 요약
- 대상: 유동성 큰 ETF 3종 (KODEX 200, KODEX 코스닥150, TIGER 미국S&P500)
- 진입: 종가 > 20일 평균 > 60일 평균 (상승 추세)
- 청산: 손절가(진입가 − 2×ATR, 이후 위로만 따라 올라감) 이탈, 또는 20일 평균 < 60일 평균
- 리스크: 1회 손실 2%, 하루 손실 5%, 누적 손실 30%면 봇 영구 정지(kill.flag)
- **수익 보장 없음.** 추세추종은 횡보장에서 작은 손실이 반복되고, 갭 하락 때는 손절가보다 크게 잃을 수 있음

## 설치 순서
1. 한국투자증권 계좌 개설 → [KIS Developers](https://apiportal.koreainvestment.com)에서 Open API 신청 (실전용·모의투자용 앱키 각각 발급)
2. 파이썬 3.11 이상 설치
3. 이 저장소의 `trading/` 폴더를 PC에 받기
4. `config.example.toml` → `config.toml`, `.env.example` → `.env` 로 복사 후 값 입력
   - `.env`의 키는 **AI 채팅창에 절대 붙여 넣지 마세요**
5. 점검: `python bot.py --selftest`
   - 과거 데이터 백테스트: 일봉 CSV(date,open,high,low,close)를 받아 `python backtest.py 069500.csv 229200.csv 360750.csv` — 수수료 반영, 거래당 평균 손익이 +일 때만 다음 단계로
6. 단계별 진행 (각 단계 전환은 AI가 기록을 검토한 뒤 권고)
   1. `run = "dry"` (모의투자 키로 시세만 조회, 주문 없음): 3일
   2. `run = "mock"` (모의투자 주문): 최소 4주 또는 30회 거래
   3. `run = "live"` + `risk_capital_krw` 설정: 소액으로 시작
7. 매일 15:00(장 마감 전)에 한 번 자동 실행
   - Windows: 작업 스케줄러 → 기본 작업 만들기 → 매일 15:00 → 프로그램 `python`, 인수 `bot.py`, 시작 위치 `trading` 폴더
   - Mac/Linux: `crontab -e` 에 `0 15 * * 1-5 cd /경로/trading && python3 bot.py >> run.log 2>&1`
8. `journal.csv` 와 `run.log` 를 주기적으로 AI에게 공유하면 (내용 붙여 넣기 또는 저장소에 올리기) 점검 때 분석합니다.

## 주의
- 주문 TR ID(`config.toml`의 `tr_*`)는 증권사가 변경한 이력이 있으니 KIS Developers 문서에서 현재 값을 확인하세요.
- 이 코드는 실제 증권사 서버로 테스트되지 않았습니다. 반드시 dry → mock 단계를 거치세요.
