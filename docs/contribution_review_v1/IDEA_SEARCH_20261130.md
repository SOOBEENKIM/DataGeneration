# 새 후보 찾기 — 문헌에서 찾아오는 방식 (2026-11-30)

사용자 지시(2026-11-30): "그럼 새 아이디어를 찾아". **문헌 작업과 기록 확인만이다. 모델 변경·학습·생성·평가·새 측정 없음. 새로움 주장 없음.**

## 0. 왜 방식을 바꿨나

2026-11-26부터 내가 세운 후보 열 개는 모두 "기제가 이미 있음" 또는 "이 자료에서 효과 여지 없음"으로 끝났다(탐색/복귀 게이트, 기준선 대비 출력, 상대방별 기억, 가맹점 쪽 공유 상태, 자유 생성에 맞춘 구간 과정, 위반 패턴, 행위자 분리, 확률표를 망 안으로, 시각 출력, 명시적 지속 시간). 이번에는 후보를 내 머리에서 내지 않고 문헌에서 찾아오게 했다. 세 갈래를 위임했고(사용자의 2026-11-07 허락 범위), 세 보고 모두 위 열 개를 먼저 읽고 제외했다.

- 갈래 1: 최근 거래·순차 표 생성 논문이 "못 푼 문제"로 적은 것 (검색·열람 55회)
- 갈래 2: 같은 모양의 문제를 가진 다른 분야(네트워크 침입, 의료 기록, 이상 합성, 로그)에서 제거 실험으로 효과가 확인된 부품 (51회)
- 갈래 3: 합성으로 학습한 탐지기가 한 규칙에 기우는 이유와 생성기 안의 처방 (29회)

**아래 표의 "읽은 범위"는 위임 보고가 적은 것이며, 내가 원문으로 다시 확인한 것은 §3에 따로 적었다.**

## 1. 결과 요약

세 갈래 모두의 결론: **뚜렷이 새로운 부품으로 서는 것은 없다.** 약하게 남은 것 하나, 그 변형 하나, 한 뼈대에만 해당하는 것 하나.

| 후보 | 출처 | 자료의 성질 | 부품 | 가장 가까운 선행(위임 보고) | 이 저장소의 기록 | 상태 |
|---|---|---|---|---|---|---|
| **P. 위치 상태** | 갈래 1 | 대면 결제는 카드 주인이 있는 곳에서 일어나고, 그 위치는 느리게, 구간으로 바뀐다(집 → 여행 → 집). 그래서 정상 거래의 "처음 가는 가맹점"은 한 구간에 몰려 나온다. 온라인 결제와 사기는 주인의 위치에 묶이지 않는다 | 집/밖 상태를 사기 상태처럼 가맹점보다 먼저 정하고, 여러 줄에 걸쳐 유지하며, 새 가맹점 여부와 가맹점·업종·결제방식·금액 출력층을 가른다. 학습용 정답은 관측된다(가맹점 주(州) 대 고객의 평소 주) | 규칙으로는 있다: "Synthesizing Credit Card Transactions"(집/여행 상태 기계 — 본문 1–3절), Sparkov(여행 확률). 기제: "Data-driven generation of spatio-temporal routines in human mobility"(일과 유지/이탈을 먼저 정함 — 초록만). 찾지 못한 것: 학습형 순차 거래 생성기의 유지되는 위치 상태, 그것의 합성 학습 사기 탐지 평가 | 검토한 적 없음(여행·위치로 검색). 닿는 기록: 2026-11-11 정상 행 진단(오경보 = 새 가맹점·고액·여행사/백화점/택시), 2026-11-28 개봉 전 점검(2018·2019 사기의 .93 / 1.00이 해외 가맹점) | **약하게 남음** |
| O. 사기처럼 보이는 정상 거래를 셋째 상태로 | 갈래 3 | 정상 거래의 일부가 사기가 있는 자리(새 가맹점)에 있고, 그 줄들이 탐지기에게 "새 가맹점"을 다른 열과 함께 읽도록 가르친다 | 먼저 정하는 라벨이 셋째 값을 갖고, 출력층 복사본을 하나 더 둔다 | "Synthetic Tabular Data Generation for Imbalanced Classification: The Surprising Effectiveness of an Overlap Class"(AAAI 2025; 정적 표, 3값 라벨 — 본문). 기제가 거의 같다 | 검토한 적 없음 | 선행이 거의 같음. 상태를 탐지기로 정의하므로 평가 탐지기에 맞춘다는 공정성 문제. P의 "탐지기로 정의한 판" |
| T. 가맹점 열의 긴 꼬리 보정 | 갈래 2 | 가맹점은 긴 꼬리이고 처음 가는 곳은 주로 꼬리에 있다 | 가맹점 출력층에 빈도 기반 편향을 더하고 학습 중 0으로 줄인다 | "AdaPCLA: Adaptive Prior-Calibrated Logit Adjustment for Long-Tailed Longitudinal EHR Generation"(arXiv 2607.12645; 본문) | 검토한 적 없음 | TabularARGN 한 뼈대의 일(희귀 가맹점 15,678개를 한 토큰으로 묶음). REaLTabFormer는 묶지 않는데도 같은 수준에서 멈춘다. 기대 +.02 이하 |

살아남지 못한 것(보고 기준): 승인 결과(거절 → 재시도) 열, 잔액·한도 누적 상태, 판별 손실 항(목적함수이지 부품이 아님), 생성물 판별기 보정(자료 성질 없음), 이상 구간을 문맥에 조건화(우리 측정과 반대), 드문 정상 경로 증폭(탐색/복귀 게이트와 같음), 계층 임베딩, 다중 흐름 상태(행위자 분리와 같음), 규칙 층(속성 일관성과 같음).

## 2. 갈래 3이 알려 준 것 (후보와 별개)

- "합성으로 학습한 분류기가 쉬운 예/어려운 예의 비율을 잃는다"는 정적 표에 대해서만 보고돼 있다("Reimagining Synthetic Tabular Data Generation through Data-Centric AI: A Comprehensive Benchmark", NeurIPS 2023; 균형 클래스).
- **순차 생성기에서 "합성 학습 탐지기가 어느 규칙에 더 기대고 그 원인이 정상 행에 있다"를 잰 것은 읽은 범위에서 찾지 못했다.** [ibm_gap_locate_v1](../ibm_gap_locate_v1/RESULTS.md)의 측정이 그것이다. 부품이 아니라 측정이다.
- 주의할 선행: "Towards High Supervised Learning Utility Training Data Generation: Data Pruning and Column Reordering"는 REaLTabFormer에서 라벨을 **맨 뒤**에 두는 것이 낫다고 보고한다(정적 표). 우리의 "라벨 먼저"와 반대 방향이다 — 비교 서술에 넣어야 한다.

## 3. 내가 직접 확인한 것

- 이 저장소에서 위치·여행 상태를 검토한 기록이 없다(결정 기록 검색: 여행·travel·해외·home_state — 닿는 것은 2026-11-28의 "2018·2019 사기는 해외 가맹점"과 onset_information_v1이 고객 속성으로 쓴 평소 주 하나뿐).
- 원본에 위치 열이 있다(`Merchant City`, `Merchant State`, `Zip`). 지금 생성하는 열에는 없고 등록 탐지기도 보지 않는다.
- 검색 2회: 카드 주인의 집/밖 위치열을 **학습**하는 거래 생성기는 찾지 못했다. 찾은 것은 규칙 기반 모의기뿐이다("Synthesizing Credit Card Transactions" — 여행과 그에 따른 구매를 사기 탐지의 핵심 구분으로 다룬다고 요약됨; Sparkov — 집 위치와 여행 확률로 가맹점 위치를 정함; SynCCFD).
- 실제 자료 근거: "여행 중 정상 거래가 오경보의 흔한 원인"이라는 것은 실무 글과 특허에만 있었고, **그것을 잰 공개 연구는 찾지 못했다**(미해결).
- 직접 확인하지 않은 것: 위임 보고가 읽었다고 적은 논문 본문 전부. 후보를 등록하기 전에 표의 선행 세 편은 내가 원문으로 확인한다.

## 4. 후보 P의 정직한 평가 (작성자의 판단)

- 이것은 **내가 생각한 것이 아니라 문헌 조사에서 나온 것**이고, **기제는 이미 있다**(먼저 정하는 유지 상태 + 갈린 출력층 = 지금의 "상태 먼저"를 둘째 상태에 한 번 더 쓰는 것). 묶음(학습형 순차 거래 생성기 + 위치 상태 + 사기 탐지 평가)은 읽은 범위에서 찾지 못했다.
- 좋은 점: 남은 성능 차이가 있는 바로 그 자리(정상 거래 중 새 가맹점 → 오경보)를 겨냥한다. 성질이 시뮬레이터 한 벌의 통계가 아니라 누구나 수긍하는 것이다. 지금의 부품과 한 문장으로 묶인다("내용보다 상태가 먼저: 누가 쓰는가, 어디에 있는가").
- 약한 점:
  1. 같은 자리를 겨냥한 고침을 이미 세 번 넣었고 +.01–.04였다. 등록된 판정은 "흩어져 있다"이다.
  2. 위치는 지금 열에 없다. "열만 추가해도 되지 않느냐"는 시각 후보와 같은 약점이 있다.
  3. IBM 자료에서 여행은 시뮬레이터의 규칙이다. 실제 자료에서 잰 근거를 찾지 못했다.
  4. 지금 생성물이 실제로 이 구조(새 가맹점의 몰림)를 틀리는지는 재지 않았다.
- **싸게 죽일 수 있다**(CPU, 학습용 고객, 실제 자료만; 등록이 먼저):
  1. 정상 거래의 새 가맹점이 같은 고객 안에서 섞은 것보다 몰려 나오는가, 그리고 그 대부분이 평소 주 밖인가.
  2. 실제 학습 자료에서 정상 거래의 새 가맹점 위치만 고객 안에서 섞어 몰림을 없앤 뒤 등록 탐지기를 학습시키면, 손대지 않은 자료에서의 AUPRC가 .02 이상 내려가는가. 안 내려가면 이 구조는 탐지에 쓰이지 않는 것이고 후보를 내린다.
  3. (서버의 생성물이 필요) 지금 생성물이 그 몰림을 얼마나 틀리는가.

## 출처 (위임 보고가 읽었다고 적은 것 포함)

- Synthesizing Credit Card Transactions — https://arxiv.org/abs/1910.03033
- Data-driven generation of spatio-temporal routines in human mobility — https://arxiv.org/abs/1607.05952
- Synthetic Tabular Data Generation for Imbalanced Classification: The Surprising Effectiveness of an Overlap Class — https://arxiv.org/abs/2412.15657
- Reimagining Synthetic Tabular Data Generation through Data-Centric AI: A Comprehensive Benchmark — https://arxiv.org/abs/2310.16981
- Towards High Supervised Learning Utility Training Data Generation: Data Pruning and Column Reordering — https://arxiv.org/abs/2507.10088
- ReTabSyn: Realistic Tabular Data Synthesis via Reinforcement Learning — https://arxiv.org/abs/2603.10823
- AdaPCLA: Adaptive Prior-Calibrated Logit Adjustment for Long-Tailed Longitudinal EHR Generation — https://arxiv.org/abs/2607.12645
- Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: A Benchmark on Temporal, Velocity, and Multi-Account Signals — https://arxiv.org/abs/2604.13125
- State Machine Guided Multi-Relational Synthetic Data from Logs for Anomaly Detection — https://arxiv.org/abs/2606.00531
- CAST: Context- and Anomaly Structure-Conditioned Time Series Anomaly Generation — https://arxiv.org/abs/2609.27825
- Sparkov Data Generation — https://github.com/namebrandon/Sparkov_Data_Generation
