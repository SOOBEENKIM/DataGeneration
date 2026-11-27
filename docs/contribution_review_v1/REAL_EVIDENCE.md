# contribution_review_v1 — "드문 상태가 구간으로 이어진다"의 실제 자료 근거 (2026-11-27)

사용자 지시(2026-11-27): [재검토](REVIEW.md)의 남은 일 가운데 "성질의 실제 근거가 되는 문헌 원문 확인 바로 시작해". 부품 S가 내세우는 성질은 두 공개 자료(모두 시뮬레이터)에서만 쟀으므로, **실제 카드 자료**에서 같은 성질이 보고됐는지를 원문으로 확인한다. 문헌 작업만이며 모델 변경·학습·생성·평가 없음. 원문 11편을 받으려 했고 6편을 받아 해당 절을 직접 읽었다(전문 통독 아님; 그 가운데 "Adversarial Learning in Real-World Fraud Detection: Challenges and Perspectives"에서는 쓸 근거를 찾지 못했다). 5편은 받지 못했다(아래 "읽지 못한 것"). 이전에 읽어 둔 1편(arXiv 2604.13125)을 함께 쓴다.

성질을 셋으로 나눈다: (ㄱ) 사기는 드물다, (ㄴ) 한 카드의 사기는 짧은 시간에 연달아 온다(구간), (ㄷ) 사기 상태의 거래는 다른 분포를 따른다.

## 근거표

| 성질 | 논문 (정확한 제목) | 자료 | 원문에서 확인한 것 | 수준 |
|---|---|---|---|---|
| (ㄴ) 구간 | "The Importance of Future Information in Credit Card Fraud Detection" (AISTATS 2022) | Worldline 실제 거래 3천만 건(2017년 1–4월)과 실제 탐지 시스템의 기록 | **직접 잰 수치.** 한 카드에서 첫 사기가 난 뒤 하루 안에 90% 넘는 계정에 거래가 한 건 이상 더 있고, 약 78% / 70% / 66%는 같은 날에 두 건 / 세 건 / 네 건이 더 있다. 곡선이 0에서 바로 뛰어오른다 — 첫 사기 직후 아주 짧은 간격으로 거래가 이어진다. 본문은 "사기가 연달아 오는 경우가 흔하다"고 적고, 사기꾼이 손에 넣은 카드를 제한된 시간 안에 반복해 쓴다는 전문가 직관과 맞는다고 적는다. 카드가 막히는 시점: 첫 사기 뒤 한 시간 안 1%, 하루 안 30%, 대부분은 일주일–열흘 안 | 서론·2절 직접 |
| (ㄴ) 구간 | "Credit card fraud detection using machine learning: A survey" (Lucas, Jurgovsky; arXiv 2010.06479) | (Worldline 자료를 다뤄 온 저자들의 개관) | "사기는 짧은 시간 창 안에 여러 건이 몰려 나오는 경향이 있다"고 적고, 그래서 연속 거래 사이의 시간 차이가 유망한 사기 표지라고 한다(수치 없음, 서술) | 해당 문장 직접 |
| (ㄴ) 구간 + 생성기의 실패 | "Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: A Benchmark on Temporal, Velocity, and Multi-Account Signals" (arXiv 2604.13125) | IEEE-CIS(실제 전자상거래 결제) | 실제 사기 열의 사건 간 시간이 눌려 있고(몰림), **TabularARGN을 포함한 생성기 넷이 모두 그 구조를 잃는다**(종합 악화 24–39배). 단 여기서 TabularARGN은 행을 서로 독립으로 만드는 방식으로 쓰였다 | 결과·결론 절 직접(6차) |
| (ㄱ) 드묾 | 위 AISTATS 2022 논문 | Worldline | 사기 0.0263% | 직접 |
| (ㄱ) 드묾 | "Feature engineering strategies for credit card fraud detection" (Expert Systems with Applications 2016) | 유럽 카드 처리 회사의 실제 자료 | 사기 4만 건, 사기 비율 0.025% | 자료 문단 직접 |
| (ㄱ)(ㄷ) | "Towards automated feature engineering for credit card fraud detection using multi-perspective HMMs" (arXiv 1909.01185) | 벨기에 전체 신용카드 거래(2015년 3–5월) | test 구간: 전자상거래 540만 건 중 사기 18,472건, 대면 680만 건 중 사기 2,764건. **거래의 44%인 전자상거래에 사기의 87%가 몰려 있다**(비율은 내가 표의 수에서 계산). 본문은 대면 거래가 전자상거래와 성질이 매우 다르다고 적는다 | 자료 절·표 8 직접 |
| (ㄱ) | "Adaptive Machine Learning for Credit Card Fraud Detection" (Dal Pozzolo, ULB 박사논문 2015) | 실제(Worldline) | 이틀치 온라인 거래에서 사기 0.172%; 전자상거래 사기 자료에서 0.4% 미만. 구간에 대한 수치는 찾지 못했다 | 검색으로 해당 대목만 직접 |

## 우리 자료의 수치와 나란히

| | 실제 자료의 보고 | IBM/TabFormer(이 저장소의 측정) |
|---|---|---|
| 사기 비율 | 0.025–0.4% | 0.1–0.18% |
| 구간 | 첫 사기 뒤 같은 날 2–4건이 더 이어지는 카드가 66–78%; 카드는 대부분 일주일–열흘 안에 막힌다 | 구간 내 간격 36분(정상 221분); 사기 구간의 길이 중앙값 3.1일; 고객당 한 번, 끝나면 재진입 없음 |
| 사기 상태의 분포 | 사기의 87%가 전자상거래(거래의 44%) | 사기의 88%가 온라인 |

- 세 줄 모두 **방향이 같다.** IBM 시뮬레이터의 사기는 임의의 규칙이 아니라 실제 자료에서 보고된 모습을 따라 만들어졌다고 볼 근거가 된다.
- 수치를 같은 정의로 맞춘 것은 아니다(예: AISTATS 2022의 "더 이어진 거래"는 첫 사기 뒤의 거래이며, 그 전부가 사기라고 본문이 적지는 않는다).

## 받치지 못하는 것

- **실제 자료에서 구간이 끝나는 것은 탐지 시스템이 카드를 막기 때문이다.** 사기 상태 과정은 자료만의 성질이 아니라 그 은행의 탐지 체계에 달려 있다. IBM 시뮬레이터 논문도 같은 점을 적는다. "상태 과정을 학습 자료에서 센 표로 둔다"는 지금 형태는 이 의존을 그대로 물려받는다.
- 침입자가 카드 주인을 흉내 내는 정도, 사기 금액의 분포를 실제 자료에서 잰 수치는 이번에 읽은 범위에 없다.
- 실제 근거는 유럽(Worldline·벨기에)과 IEEE-CIS에 한정된다.
- "순차 생성기가 드문 상태를 쓰지 않는다"(이 연구의 진단)는 실제 자료에서 잰 적이 없다. 실제 자료에서 확인된 것은 행 단위 생성기의 실패(2604.13125)까지다.

## 읽지 못한 것

- "An Adversary Model of Fraudsters' Behavior to Improve Oversampling in Credit Card Fraud Detection"(IEEE Access 2023): 출판사 사이트가 자동 접근을 막았다. 검색 요약과 저자들의 코드 문서로는 — 같은 카드의 사기 열을 시계열로 보고 앞선 사기에서 뒤 사기를 생성하며, Worldline 실제 자료로 실험했다. **원문 미확인.**
- "Sequence Classification for Credit-Card Fraud Detection"(Jurgovsky et al. 2018)과 Jurgovsky의 박사논문, "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy"(Dal Pozzolo et al.), "APATE: A novel approach for automated credit card transaction fraud detection using network-based extensions": 보관소가 봇 확인 화면을 돌려줘 받지 못했다. 우회하지 않았다. Jurgovsky 2018의 내용은 위 개관 논문이 인용한 범위에서만 안다.

## 판단

- 성질 (ㄱ)(ㄴ)(ㄷ)은 **실제 카드 자료에서 각각 직접 보고돼 있다.** 가장 강한 것은 AISTATS 2022 논문의 측정(첫 사기 뒤 같은 날 이어지는 거래)이고, 이것은 원문으로 확인했다. 재검토 문서의 "(1) 성질 — 실제 근거는 위임 독해·초록 수준" 항목은 (ㄴ)(ㄷ)에 대해 "원문 확인"으로 올릴 수 있다.
- 논문에서 쓸 수 있는 문장: "실제 카드 자료에서 사기는 드물고, 한 카드에서 짧은 시간에 연달아 일어나며, 전자상거래에 치우쳐 있다고 보고돼 있다; 두 공개 시뮬레이터 자료는 같은 모습을 갖는다." 쓸 수 없는 문장: "실제 자료에서 이 부품이 작동한다".
- 남은 원문(특히 IEEE Access 2023 논문)은 사용자가 기관 접속으로 받아 주면 확인할 수 있다.

## 출처 (직접 읽은 원문)

- Nguyen, Ghosh Dastidar, Granitzer, Siblini, The Importance of Future Information in Credit Card Fraud Detection — arXiv 2204.05265 (AISTATS 2022)
- Lucas, Jurgovsky, Credit card fraud detection using machine learning: A survey — arXiv 2010.06479
- Lucas et al., Towards automated feature engineering for credit card fraud detection using multi-perspective HMMs — arXiv 1909.01185
- Bahnsen et al., Feature engineering strategies for credit card fraud detection — Expert Systems with Applications 51 (2016), 저자 공개본
- Dal Pozzolo, Adaptive Machine Learning for Credit Card Fraud Detection — ULB 박사논문(2015), 저자 공개본
- Sajja, Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: … — arXiv 2604.13125
