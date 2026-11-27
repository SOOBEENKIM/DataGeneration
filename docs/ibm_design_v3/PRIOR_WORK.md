# ibm_design_v3 — 설계 후보 "모델 안의 상태 조건부 반복/이탈 게이트"의 선행 연구 대조 (2026-11-26, 모델 변경·등록 전)

사용자 지시(2026-11-26): "선행 연구 대조 시작해". 배경은 교수님 피드백(2026-11-09, 2026-11-24)에 따른 방향 재확립이다 — 뼈대는 기존 것을 쓰고, 데이터 특성에서 나온 부품 하나를 세부 구조에 넣어 명분·작동·비교 우위를 보인다.
이 문서는 AGENTS.md가 요구하는 네 항목(가장 가까운 선행 / 정확한 겹침 / 남은 문제의 증거 / 가르는 실험)을 적는다. **여기서는 아무것도 구현·학습·생성하지 않았고, 새로움 주장도 없다.** 봉인 test 미열람.

## 0. 후보의 정의

거래 한 행을 만들 때:

1. 행의 사기 상태를 먼저 정한다(지금처럼 train 전이표. 학습형 상태 과정은 `ibm_state_first_v1` M1에서 자유 생성 실패).
2. **게이트**(새 출력층): 고객 이력 요약과 상태를 보고 "자기 과거 가맹점의 반복 / 이탈"을 낸다. 정답은 학습 자료에서 계산된다.
3. 가맹점: 반복이면 고객 과거 가맹점 위의 **포인터**, 이탈이면 과거를 가린 전체 어휘 출력층(사기 상태는 사기 전용 출력층).
4. 금액·간격: 게이트와 상태를 조건으로 받고, 반복이면 그 가맹점에서의 자기 과거 금액을 입력으로 받는다.
5. 게이트·포인터·출력층을 뼈대와 **함께 학습**한다.

지금 채택된 것(`ibm_merchant_memory_v1`)과의 차이: 지금은 1–3을 동결 뼈대 **밖에서 생성 시점의 표·커널**로 하고 가맹점 열에만 적용한다. 그 형태의 선행 대조는 [ibm_merchant_memory_v1/PROTOCOL.md §2](../ibm_merchant_memory_v1/PROTOCOL.md)(2026-11-09)에 있고, 이 문서는 (i) 모델 안에서 함께 학습하는 형태, (ii) 금액·간격으로의 확장, (iii) 더 넓은 분야를 추가로 본다.

## 1. 읽은 방법과 확인 수준

- 위임 독해 3건(하위 에이전트, 읽기 전용): 기제 계보 14편, 거래열 생성기·기반 모델·시뮬레이터 16건, 넓은 분야 탐색 약 45회 검색·열람.
- **직접 확인**(본문을 내가 읽음): "Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus"의 서론·4.3절·4.4절·5.5절, 발표처(Crossref: Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1, 201–212쪽).
- 그 밖의 항목은 위임 독해의 보고이며 수식·수치는 원문과 대조하지 않았다. 표에 수준을 적는다(직접 / 위임 / 초록).

## 2. 가장 가까운 선행

| 논문 | 수준 | 무엇을 하는가 | 후보와 겹치는 것 | 후보에만 있는 것 |
|---|---|---|---|---|
| **"Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus"** (MIRAGE; Deng et al., KDD 2025) | 직접 | 사람 이동 경로 생성기. 한 사건을 시간 → 활동 범주 → **탐색/복귀 이진 선택** → 장소 순으로 만든다. 선택은 이력 요약 + 표집된 시간·범주에 조건부인 MLP. 탐색은 가 보지 않은 장소 위 softmax, 복귀는 가 본 장소 위 분포(시간 거리 임베딩). 전체를 NLL로 함께 학습. 평가는 분포 유사도와 **하류 과제 4종**(유사도만으로는 부족하다는 주장을 내세움). 제거 실험: 탐색/복귀 부품을 빼면 과제 기반 평가 17.8% 악화 | 순차 생성기 **안의** 게이트 + 자기 이력 위 선택 + 이력을 가린 탐색, 함께 학습, 앞서 표집한 이산 변수에 조건부, 과제 기반 평가 | 게이트가 **먼저 정한 드문 라벨 상태(사기)**에 조건부, 상태별 이탈 출력층, 자기 과거 금액을 참조하는 금액 생성, 다열 카드 거래, 합성 학습 사기 탐지 효용 |
| "EPR-GAIL: An EPR-Enhanced Hierarchical Imitation Learning Framework to Simulate Complex User Consumption Behaviors" (Feng et al., arXiv 2503.06392, 발표처 미확인) | 위임 | 온라인 소비 행동 모의. 구매 → **탐색(처음 사는 가게)/복귀** → 가게 선택의 계층 정책, GAIL 학습 | 고객 구매열 생성에서의 명시적 반복/이탈 결정 | 라벨 상태 조건, 사기, 금액 생성, 포인터, 우도 학습 |
| "RepeatNet: A Repeat Aware Neural Recommendation Machine for Session-based Recommendation" (Ren et al., AAAI 2019) | 위임 | 세션 추천. 게이트 softmax + 세션 내 항목 위 주의 분포 + 세션 항목을 가린 전체 softmax, 혼합 NLL. **게이트를 지도 손실로 따로 가르치면 성능이 내려감**(Recall@20 69.64 대 70.71) | 게이트·포인터·가림의 구조 그대로 | 생성 목적, 상태 조건, 금액 |
| "Modeling User Consumption Sequences" (Benson, Kumar, Tomkins, WWW 2016) | 위임 | 소비열 생성 모형(비신경, 단계별 적합). 새로움 여부를 지도 로지스틱으로 정한 뒤 최근성·품질 가중 복사 또는 미소비 항목 표집 | 지도 게이트 → 복사/새로움의 생성 절차 | 신경 포인터, 상태 조건, 금액, 함께 학습 |
| "Relative Transitions, Not Absolute Destinations: …" (arXiv 2610.02033, 심사 전) | 위임 | 이동 경로 생성. 복귀/신규 라벨로 학습한 sigmoid 게이트 + 과거 장소 위 주의 포인터 | 지도 게이트 + 포인터 | 이산 상태 조건 등 위와 같음 |

기제의 뿌리는 이동성 연구의 탐색·선호적 복귀(EPR) 모형(Song et al., 2010)이고, 추천의 재소비 모형(Anderson et al. 2014)과 언어 모형의 포인터·캐시(Pointer Sentinel, Continuous Cache, Pointer-Generator)가 같은 계열이다. 예측 쪽에는 "Learning from History: Modeling Temporal Knowledge Graphs with Sequential Copy-Generation Networks"(AAAI 2021), "Conditional Generation Net for Medication Recommendation"(WWW 2022)이 복사/생성 두 방식을 쓴다(초록 수준).

**상태별 복사·생성 매개변수**의 선행은 "Learning Neural Templates for Text Generation"(Wiseman et al.)이다 — 잠재 상태별로 어휘 점수와 복사 점수의 게이트를 따로 둔다(위임). 상태가 잠재 변수이고, 복사 원천이 개체 자신의 이력이 아니다.

### 거래열 생성기·기반 모델 쪽 (위임, 16건)

- 읽은 어느 것도 학습된 반복/이탈 게이트, 고객 자신의 가맹점 위 포인터, 사기 상태를 먼저 정하는 생성 순서와 상태별 출력층을 갖지 않는다.
- "TransactionGPT"(Visa): 가맹점은 약 300만 개 위 softmax(해시 임베딩 공유), 금액·가맹점·이상 여부 출력층이 같은 표현을 **병렬로** 읽어 라벨 조건화가 없다. 한 가맹점이 80%를 넘는 열은 "단순 반복 패턴"으로 걸러 낸다 — 반복을 방해 요소로 취급.
- "A Simple Baseline for Predicting Events with Auto-Regressive Tabular Transformers"(arXiv 2410.10648, IBM 자료): 사기 라벨이 행 안의 토큰이고 열 순서를 섞어 학습하므로 라벨 먼저 조건화가 표현 가능하다. 그 사용·상태별 출력층·합성 자료 평가는 없다. TabularARGN의 임의 순서 학습과 같은 종류의 선행이다.
- "TAPES: Task-Aligned Joint Predictive Pretraining for Transaction Event Sequences"(arXiv 2611.04747): 다음 사건의 "이전에 본 값과의 관계", "자기 과거 평균과의 편차"를 사전학습 **목표**로 예측한다. 생성기가 아니고 가맹점별 참조·사기 상태·포인터가 없다. 금액을 자기 과거에 묶는 쪽으로는 읽은 범위에서 가장 가깝다.
- "Auditing and Generating Synthetic Data with Controllable Trust Trade-offs"(IEEE JETCAS 2024, IBM 자료): 과제와 평가 방식(합성 학습·실제 평가 사기 분류)이 같다. 열별 평범한 softmax 생성, 10행 창.
- "BankGAN: A Generative Model for Synthetic Financial Transactions": 반복 거래(58%)와 비반복 거래를 따로 평가하고, 둘을 다른 모형으로 만드는 것을 향후 과제로 적는다. 복사 기제 없음.
- "An Adversary Model of Fraudsters' Behavior to Improve Oversampling in Credit Card Fraud Detection"(IEEE Access 2023, 초록): 실제 Worldline 자료에서 같은 카드의 **앞선 사기에 조건부로 뒤 사기를 생성**. 사기 묶음 상태(후보의 1번)의 선행으로 적어야 한다. 카드 주인의 정상 습관과의 관계는 다루지 않는다.

## 3. 겹침의 판정

- **기제 자체는 선행된다.** "순차 생성기 안에서 반복/이탈을 먼저 고르고, 반복이면 자기 이력에서, 이탈이면 이력을 가린 어휘에서 뽑으며, 함께 학습하고 과제로 평가한다"는 MIRAGE가 이미 했다. 후보를 새 기제라고 쓸 수 없다. 논문에서는 MIRAGE·EPR-GAIL·RepeatNet·EPR 모형을 기제의 출처로 인용해야 한다.
- **읽은 범위에서 찾지 못한 것**(없다고 단정하지 않는다): (a) 게이트가 **먼저 정한 드문 라벨 상태**에 조건부이고 그 상태가 이탈 출력층을 가르는 것, (b) 수치 값(금액)을 **같은 개체의 과거 값**을 참조해 생성하는 것 — 네 번의 검색에서 한 편도 나오지 않아 "미해결"로 둔다, (c) 이것을 사기 라벨이 붙은 거래열 생성기에 넣고 합성 학습 탐지 효용으로 평가한 것.
- 따라서 쓸 수 있는 서술은 "탐색·선호적 복귀형 생성을 사기 상태에 조건화해 사기 라벨 거래열에 적용한 것"까지다.

## 4. 명분(자료 특성)의 근거 — 새로 드러난 약점

- **가맹점 새로움 대비(.55 대 .08)는 IBM 시뮬레이터의 규칙이다.** "Synthesizing Credit Card Transactions"(Altman 2019)에서 사기꾼은 자기 거주지·품목 선호·활동 기간을 가진 **별도의 개체**이고 사기 가맹점은 카드 주인이 아니라 사기꾼의 선호에서 나온다(위임 2건이 같은 내용을 보고). 후보의 게이트가 IBM에서 되찾는 것은 이 규칙이다.
- **실제 카드 자료에서 사기의 새 가맹점 비율을 잰 문헌은 읽은 범위에 없다.** 실제 자료로 뒷받침되는 것은 다음까지다(위임).
  - 몰림·속도: Jurgovsky의 Worldline 자료에서 연속 사기가 주로 24시간 안에 몰린다(그림). 시간 간격 특징이 AUCPR을 올린다.
  - 자기 이력 대비 특징의 효용: Bahnsen et al.(2016, 실제 1.2억 건)에서 카드별 집계 특징이 비용 절감을 +201–252% 올린다. Lucas et al.(2020)의 정상/사기 이력 HMM 특징도 PR-AUC를 올린다. 둘 다 **탐지 이득**이지 직접 통계가 아니다.
  - 정상 쪽 습관: Krumme et al.(2013, 실제 카드 자료)에서 가맹점 방문이 Zipf 분포이고 최다 방문 가맹점이 13–22%를 차지한다.
  - Bolton & Hand(2002), Whitrow et al.(2009), Van Vlasselaer et al.(2015)는 본문을 읽지 못했다.
- **Sparkov로는 가맹점 게이트를 검증할 수 없다.** 생성기 코드에서 가맹점은 업종 안에서 균등 무작위이고 고객의 과거 가맹점 기억이 없다(위임, 코드 확인). `sparkov_transfer_v1`에서 가맹점 선택 부품이 불필요했던 것과 맞는다. Sparkov는 "상태 먼저 → 상태별 금액·시각 분포"만 규칙으로 갖는다.
- 결론: 후보의 **가맹점 부분**은 지금 가진 두 공개 자료로는 "시뮬레이터 규칙의 복원" 이상을 말할 수 없다. **간격(몰림)과 자기 이력 대비 금액** 부분은 실제 자료의 근거가 간접적으로나마 있다. 가맹점 부분의 일반 주장은 실제 자료가 있어야 한다.

## 5. 남은 문제의 증거 (내부, 이미 기록된 것)

- 원형 뼈대의 결손: 정상 행 새 가맹점 .33(실제 .08), 사기 .34(실제 .55), 고객당 가맹점 수 376(실제 91–95) — [fraud_structure_v1](../fraud_structure_v1/RESULTS.md).
- 생성 시점 형태의 효과: ARGN 효용 .142 → .306(`full`) / .320(`gate_only`); **상태 조건이 없는 변형 `repeat_blind`는 .133**으로 이득이 없다 — [ibm_merchant_memory_v1](../ibm_merchant_memory_v1/RESULTS.md). 효용 상승은 탐지기의 가맹점 반복 특징을 거쳐서만 나온다(그 특징을 빼면 실제 상한도 .610 → .446).
- 생성 시점 형태의 한계: REaLTabFormer에서는 효용이 .448 → .352(전 행 개입) / .385(사기 행만)로 내려갔다. 기록된 해석은 "바꿔 넣은 가맹점에 조건부인 뒤 열이 학습 분포 밖으로 밀림"이며 확인된 원인이 아니라 가설이다.
- 학습형 부품의 실패 기록: 학습 상태 분류기(M1), 교사 강요 출력층 재학습 — 둘 다 자유 생성에서 무너졌다.

## 6. 가르는 실험 (등록 시 프로토콜로 옮길 것)

1. **MIRAGE형 대조군이 직접 비교 대상이다.** 상태 조건이 없는 게이트(이력·위치에만 조건부) 대 상태 조건부 게이트. 생성 시점 형태에서는 이미 .133 대 .306–.320으로 갈렸다. 모델 안 형태에서 같은 대비가 재현되는지가 후보와 선행을 가르는 실험이다.
2. 부품을 하나씩 켠다: 게이트 없음 / 상태 조건 없는 게이트 / 상태 조건부 게이트 / + 포인터 / + 금액 참조 / + 간격. 지금의 생성 시점 형태를 나란히 둔다.
3. 뼈대 둘(TabularARGN, REaLTabFormer)에서 한다. REaLTabFormer에서 모델 안 형태가 `rtf_table`보다 나빠지지 않는지가 "바꿔 넣기 탓" 가설의 검증이다.
4. 학습 전에 CPU 모의로 반복 비율·사기 시 이탈 비율이 자유 생성에서 유지되는지 거른다(과거 실패 두 건의 교훈).
5. 게이트를 지도 손실로 가르칠지 혼합 우도로 둘지는 RepeatNet의 결과(지도 손실이 불리)를 보고 두 방식을 모두 팔로 둔다.
6. 탐지기 의존성: 가맹점 반복 특징이 없는 탐지기와 로지스틱을 함께 보고한다(이미 등록된 탐지기 묶음).

## 7. 판단

- 후보는 진행할 수 있으나 **주장의 크기를 줄여야 한다.** 기제의 새로움은 없다. 남는 것은 드문 상태 조건화, 금액의 자기 이력 참조, 사기 라벨 거래열에서의 효용 평가다.
- **명분의 무게를 가맹점에서 "자기 기준선 대비 이탈" 전반(간격의 몰림, 금액 수준)으로 옮기는 편이 근거에 맞다.** 가맹점 새로움은 IBM 시뮬레이터 규칙이고 실제 자료의 측정이 없다.
- 실제 자료의 확보(예: 논의 중인 UNIST 협업)가 가맹점 부분의 일반 주장에 필요하다. 그 전에는 "IBM 자료에서"로 한정해 쓴다.
- 미해결로 남기는 것: 수치 값의 개체 내 참조 생성에 대한 선행(찾지 못함), 본문을 읽지 못한 논문들(아래), 의료 기록 생성기의 복사 기제(검색 요약 수준에서만 없다고 봄).

## 8. 미해결·미확인

- 본문 미독: Bolton & Hand(2002), Whitrow et al.(2009), Van Vlasselaer et al.(2015), Jurgovsky et al.(2018) 학술지판(학위논문으로 대신 읽음), Lunghi et al.(2023), COGNet, CyGNet, SLRC(코드로 대신 확인), 의료 기록 생성기(HALO 등).
- 발표처 미확인: EPR-GAIL, PANTHER(색인상 NeurIPS 2025), TransactionGPT의 KDD 2026판 본문.
- 위임 독해의 수식·수치는 원문과 대조하지 않았다. 인용 전에 대조한다.
- 검색 도구가 미국·영어권 요약을 돌려준다. 특허와 산업체 내부 시스템은 보지 않았다.

## 9. 같은 날 확인한 관련 사실 (요약; 판단에 쓴 것만)

- IBM 자료를 쓴 심사 통과 논문(약 20편, 위임 독해) 가운데 이 자료에서 잰 특성으로 부품을 설계한 것은 없었고, 고객별 거래열을 생성해 사기 탐지 효용으로 평가한 것도 없었다. 생성은 "Tabular Transformers for Modeling Multivariate Time Series"(고객 2명·10행), 위 JETCAS 논문(10행 창), TimeAutoDiff(TMLR; 고객 100명·200행, 사기 평가 없음)뿐이다.
- "A Standardized Training and Evaluation Protocol for Sequential Fraud Detection"(ICAIF 2026, 초록·표 수준): 이 자료에서 라벨 규칙만 바꿔도 두 방법의 순위가 뒤집히고, 시간순 분할에서 AP가 .828 → .630으로 내려간다고 보고한다.
- "How Much Do Foundation Models Add to Gradient Boosting on Financial Event Sequences? …"(arXiv 2611.18914, 심사 전, 위임): 2017년 4분기부터 사기의 97%가 해외에서 발생하고 2014–2016년에는 없다고 보고한다. 확인 연도 2018·2019의 사기 성격이 2013과 다를 수 있다 — 봉인을 열기 전에 **학습 자료에서** 확인할 점검 항목으로 둔다.
- 원 논문은 "20,000 users"라고 적지만(직접 확인) 공개 파일은 2,000명이다([DATA_PROVENANCE.md](../ibm_tabformer_v1/DATA_PROVENANCE.md), `PROFILE.json`).

## 출처

- Deng et al., Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus (KDD 2025) — https://arxiv.org/abs/2409.13790 , https://doi.org/10.1145/3690624.3709180
- Feng et al., EPR-GAIL — https://arxiv.org/abs/2503.06392
- Ren et al., RepeatNet (AAAI 2019) — https://arxiv.org/abs/1812.02646
- Merity et al., Pointer Sentinel Mixture Models — https://arxiv.org/abs/1609.07843
- Grave et al., Improving Neural Language Models with a Continuous Cache — https://arxiv.org/abs/1612.04426
- See et al., Get To The Point — https://arxiv.org/abs/1704.04368
- Wiseman et al., Learning Neural Templates for Text Generation — https://arxiv.org/abs/1808.10122
- Wang et al., Relative Transitions, Not Absolute Destinations — https://arxiv.org/abs/2610.02033
- TransactionGPT — https://arxiv.org/abs/2511.08939
- Stein et al., A Simple Baseline for Predicting Events with Auto-Regressive Tabular Transformers — https://arxiv.org/abs/2410.10648
- TAPES — https://arxiv.org/abs/2611.04747
- Belgodere et al., Auditing and Generating Synthetic Data with Controllable Trust Trade-offs — https://arxiv.org/abs/2304.10819
- PersonaLedger — https://arxiv.org/abs/2601.03149
- Altman, Synthesizing Credit Card Transactions — https://arxiv.org/abs/1910.03033
- Sparkov 생성기 — https://github.com/namebrandon/Sparkov_Data_Generation
- Lucas et al., multi-perspective HMMs — https://arxiv.org/abs/1909.01185
- Relvas, di Bernardo — https://arxiv.org/abs/2611.18914
- Mašková, Šmídl, A Standardized Training and Evaluation Protocol for Sequential Fraud Detection — https://doi.org/10.1145/3858063.3858860

---

## 추가 (2026-11-26, 2차) — 고친 후보 "개체 기준선 + 상태가 정하는 이탈, 상태 경로 강제"의 대조

사용자 지시(2026-11-26): 1차 대조 뒤 "적용해 봤다로 끝내면 안 된다, 세부 구조에 내 아이디어가 있어야 한다" → 이 연구만의 관찰 두 가지(① 원형 모델이 사기 상태를 쓰지 않는다: 상태만 준 탐침 P(온라인) .15–.23 대 실제 .88, 표준 처방 5종 무효, 전용 출력층 + 문맥 치환으로 .82; ② 효용 격차의 약 70%가 정상 행)에서 출발해 후보를 다시 적었고, "닮은 선행 세 가지랑 대조 시작해". 위 본문은 고치지 않는다. 구현·학습·생성 없음, 새로움 주장 없음.

고친 후보의 세 조각: (가) 고객별 **인과적 이동 기준선**(최근 k건의 금액·간격 수준, 방문 가맹점)을 모델 안에 두고 금액·간격을 그 기준선 대비 이탈로 생성, 상태가 이탈 분포를 고름 / (나) **상태별 출력층**(관측된 상태로 고정 라우팅) / (다) **문맥 치환 학습**: 드문 상태 행의 입력 문맥을 같은 창의 정상 행 값으로 바꿔 출력층이 상태 변수를 읽게 강제([ibm_masked_heads_v1](../ibm_masked_heads_v1/PROTOCOL.md), [ibm_routed_heads_v1](../ibm_routed_heads_v1/PROTOCOL.md)에 이미 구현·측정됨).

읽은 방법: 위임 독해 3건(약 125회 검색·열람). **직접 확인**: MoGlow 3.3절의 해당 문장, Sajja(2604.13125) 7.4–7.6절의 해당 문장, DeepAR의 scale 문단. 나머지는 위임 보고(수식·수치 미대조).

### (가) 기준선 대비 상대 출력

| 선행 | 수준 | 하는 것 | 남는 차이 |
|---|---|---|---|
| "DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks" (Salinas et al.) | 직접 | 자기회귀 입력을 계열별 scale로 나누고 우도 매개변수에 같은 scale을 곱한다. 실수 값이면 **전처리로 대신할 수 있다**고 본문이 적는다 | 계열당 고정 평균, 규칙적 시계열 예측, 상태 없음 |
| "This Time is Different: An Observability Perspective on Time Series Foundation Models" (Toto) | 위임 | **인과적 이동 통계**(온라인 평균·표준편차)로 정규화한 공간에서 확률 출력층. 전체 통계는 미래 정보가 샌다는 것이 동기 | 예측, 누적 평균(최근 k 중앙값 아님), 상태 없음 |
| "Using GANs for Sharing Networked Time Series Data: …" (DoppelGANger, IMC 2020) | 위임 | 표본별 min/max를 "가짜 메타데이터"로 **먼저 생성**하고 정규화된 계열을 생성 | 계열 전체의 정적 scale, 비인과, 상태 없음 |
| "TAPES: Task-Aligned Joint Predictive Pretraining for Transaction Event Sequences" (arXiv 2611.04747) | 위임 | 거래의 수치를 "앞선 관측의 평균 대비 편차"로 만든 이산 **사전학습 목표** | 생성기 아님, 역변환 출력 없음, 상태 없음 |
| Fraud Detection Handbook 시뮬레이터 시나리오 3 | 위임 | 고객 평균 금액 × 5를 사기로 표시(규칙) | 학습 없음, 고정 배수, 정적 평균 |

판정: **조각마다 선행된다.** 심사자는 "DeepAR·RevIN식 scale 처리를 거래 생성기에 적용"이라고 부를 수 있다. 읽은 범위에서 찾지 못한 것은 "학습형 표 사건열 생성기에서 인과적 이동 기준선 대비로 금액·간격을 내고 사기 상태가 이탈 분포를 고르는 것"의 결합뿐이다.
**중요한 한계**: 기준선이 생성된 앞부분의 결정적 함수이므로 이 조각은 "이동 중앙값 대비 로그 비율"이라는 **가역 전처리**를 임의의 생성기 앞에 두는 것과 같다. "모델 안의 부품"이라고 쓰려면 전처리만 한 대조군과의 비교가 필요하다. 이 조각은 구조라기보다 표현 선택에 가깝다.
문제 제기 쪽의 지지: "Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: …"(Sajja, 직접 확인)이 "이 구조적 한계를 벗어나려면 **행을 넘어 개체 수준의 상태를 유지하는 구조**가 필요하다"고 적고 처방은 내지 않는다. 문제 정의의 선행으로 인용한다.

### (다) 문맥 치환으로 상태 경로 강제

| 선행 | 수준 | 하는 것 | 남는 차이 |
|---|---|---|---|
| "MoGlow: Probabilistic and Controllable Motion Synthesis Using Normalising Flows" (ACM TOG 2020) | 직접 | 제어 입력을 따르지 않는 실패를 "자기회귀 이력에 대한 과의존"으로 진단하고, 이력 프레임 전체에 dropout을 건다. 이것을 "확립된 방법"이라 부르며 Bowman et al.(2016) 등을 인용 | 균일한 지우기, 조건이 조밀한 제어 신호, 클래스 표적 아님, 전용 출력층·상태 단독 탐침 없음 |
| "Generating Sentences from a Continuous Space" (Bowman et al., CoNLL 2016) | 위임 | 조건으로 주는 앞 단어를 UNK로 바꿔 잠재 변수에 의존하게 강제(word dropout) | 위와 같음 |
| "Maximizing Mutual Information for Tacotron" (arXiv 1909.01145) | 위임 | 교사 강요 아래 조건이 무시되는 현상을 "local information preference"로 명명, 교사 강요 입력의 dropout으로 설명 | 위와 같음 |
| "FAST: Improving Controllability for Text Generation with Feedback Aware Self-Training" (arXiv 2210.03167) | 위임 | **진단이 같다**: 모델이 제어 부호가 아닌 입력의 다른 부분에 의존. 문맥을 고정하고 부호만 바꿔 평가(사실상 조건 단독 탐침). 처방은 부호를 바꾼 생성물로 재학습 | 조건 쪽을 바꾼다(문맥이 아님), 목표가 모델 생성물, 드문 상태·표 생성기 아님 |
| "The Majority Can Help the Minority: Context-rich Minority Oversampling for Long-tailed Classification" (CVPR 2022) | 초록 | 소수 클래스 전경을 다수 클래스 배경에 붙인다 — **자료 구성이 같다** | 분류기용 증강, 생성기의 조건 경로 목적 아님 |
| 조건 dropout·classifier-free guidance(Ho & Salimans; TabDiT의 부모 행 dropout) | 위임 | **조건**을 지운다 | 문맥을 건드리지 않는다. 조건이 무시되는 문제를 진단하지 않는다 |

판정: **원리는 다른 이름으로 확립돼 있다**("경쟁하는 문맥을 약화해 조건을 쓰게 한다" 2016–2021; "라벨을 다른 클래스의 문맥과 짝지어 지름길을 끊는다"). 읽은 범위에서 찾지 못한 것은 네 가지의 결합이다 — 드문 상태 행의 문맥을 **실제 다수 상태 문맥으로 치환**, 표·거래열 자기회귀 생성기 안에서, 상태별 전용 출력층과 함께, **상태 단독 탐침**으로 검증. 또한 **표·사기 생성기 가운데 "조건(라벨)이 무시된다"를 진단한 것은 읽은 범위에 없다**(CTGAN만이 조건이 지켜지지 않을 수 있음을 언급하고 손실 항으로 막는다). 쓸 수 있는 서술은 "표적 적응 + 진단"이며 새 원리가 아니다. p = 1 설정은 FAST가 명시한 가정(속성이 문맥과 독립)을 그대로 갖는다.

### (나) 상태별 출력층과 전체 분해

- 상태별 방출 신경망: "Recurrent Hidden Semi-Markov Model"(Dai et al., ICLR 2017) — 상태마다 다른 RNN(위임). 관측 라벨로 고정 선택하는 출력 매개변수: 다국어 번역의 언어별 디코더(초록). 공유 신경망 + 상태 임베딩 입력: "Learning Neural Templates for Text Generation"(위임) — **라우팅의 자연스러운 대조군**이다.
- 전체 분해 "개체 효과 + 상태 의존 방출 + 마르코프 상태"는 **혼합 효과 은닉 마르코프 모형**이다: Altman(2007, JASA; 초록), Jackson et al.(2015, AOAS; 위임 — 식에 상태 항과 개체 효과 항이 함께 들어감), "Anchored Variational Inference for Personalized Sequential Latent-State Models"(arXiv 2604.23454; 위임 — 분해가 거의 같고 상태가 잠재, 개체 효과가 정적, 추론 논문). 설계는 "혼합 효과 국면 모형을 신경 표 사건열 생성기로 구현한 것"으로 서술해야 한다.
- 드문 클래스를 "동결한 정상 모형 + 따로 매개변수화한 이탈"로 만드는 학습형 생성: "FaultDiffusion: Few-Shot Fault Time Series Generation with Diffusion Model"(arXiv 2511.15174; 위임) — 개체별이 아니고 자기회귀·상태 과정이 없다.
- "An Adversary Model of Fraudsters' Behavior to Improve Oversampling in Credit Card Fraud Detection"(IEEE Access 2023; 코드로 확인, 위임): 사기 행만 고객별로 묶어 앞 사기의 위치·금액에서 뒤 사기를 회귀로 생성. 정상 거래·고객 기준선·상태 과정이 없다.

### 2차 대조의 판단

- **세 조각 모두 기제로서는 선행된다.** 고친 후보도 새 기제가 아니다. 주장은 결합·적용 + 실증 진단 수준이다.
- **읽은 범위에서 이 연구에만 있는 것**: (i) 표·사기 생성기에서 "드문 상태가 출력에 쓰이지 않는다"는 진단과 상태 단독 탐침, 표준 처방 5종이 이를 못 고친다는 대조, (ii) 드문 상태 행에 한정한 실제 다수 문맥 치환, (iii) 효용 격차를 사기 행 대 정상 행으로 가른 측정, (iv) 이들의 결합을 탐지 효용으로 평가. 1·2차 합 약 170편 범위의 진술이며 없다고 단정하지 않는다.
- **(가)는 구조 주장으로는 약하다**(전처리와 동치). 구조 주장의 중심은 (나)+(다)와 진단에 두는 편이 근거에 맞다.
- 등록 시 반드시 둘 대조군: 균일 문맥 dropout(MoGlow식) 대 표적 치환 / 조건 dropout + guidance / 공유 출력층 + 상태 임베딩 대 라우팅 / 정적 개체 scale(DoppelGANger·임의 효과식) 대 이동 기준선 / **전처리만 한 상대 표현** 대 모델 안 기준선 / 사기 전용 별도 생성기 대 모델 안 라우팅.

### 2차의 미해결

- 본문 미독: Altman(2007), Netzer et al.(2008), Srivastava et al.(2008), Lunghi et al. 본문(코드로 대신), RevIN·후속(기억·검색 요약), Banksformer의 금액 부호화, FraudDiffuse, HALO의 표집 시 라벨 사용, 인과적 탐침 문헌, "Fighting Copycat Agents in Behavioral Cloning from Observation Histories".
- 발표처 미확인: FAST, Tacotron-MMI, Toto(NeurIPS 2025 표기는 슬라이드 페이지 기준).
- 혼합 효과 모형에서 신경 생성기로 이어지는 인용 추적, 의료 기록 생성기는 하지 않았다.

### 출처 (2차)

- Henter et al., MoGlow — https://arxiv.org/abs/1905.06598
- Bowman et al., Generating Sentences from a Continuous Space — https://aclanthology.org/K16-1002/
- Liu et al., Maximizing Mutual Information for Tacotron — https://arxiv.org/abs/1909.01145
- Chai et al., FAST — https://arxiv.org/abs/2210.03167
- Park et al., The Majority Can Help the Minority — https://arxiv.org/abs/2112.00412
- Salinas et al., DeepAR — https://arxiv.org/abs/1704.04110
- Cohen et al., This Time is Different (Toto) — https://arxiv.org/abs/2505.14766
- Lin et al., DoppelGANger — https://arxiv.org/abs/1909.13403
- Dai et al., Recurrent Hidden Semi-Markov Model — https://mlanthology.org/iclr/2017/dai2017iclr-recurrent
- Jackson et al., A two-state mixed hidden Markov model for risky teenage driving behavior — https://arxiv.org/abs/1509.04831
- Guo, Anchored Variational Inference for Personalized Sequential Latent-State Models — https://arxiv.org/abs/2604.23454
- Xu et al., FaultDiffusion — https://arxiv.org/abs/2511.15174
- Lunghi et al., ADV-O 코드 — https://github.com/FaramirHurin/ADV-O
- Sajja, Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns — https://arxiv.org/abs/2604.13125

---

## 추가 (2026-11-26, 3차) — 자료 특성에서 다시 세운 세 후보의 선별 검색

사용자 지시(2026-11-26): 2차 뒤 "새 아이디어, 세부 아키텍처에 들어가는 나만의 아이디어를 찾아", "데이터의 특성 고려해서". 이미 있는 기제에서 고르지 않고, **이 자료에서 잰 특성 가운데 지금의 생성기가 구조상 담지 못하는 것**에서 후보 셋을 세워 "이미 있는지"를 적대적으로 찾았다(위임 3건, 약 150회 검색·열람; 이번에는 내가 원문을 직접 확인한 것이 없다 — 전부 위임 보고). 구현·학습·생성 없음, 새로움 주장 없음.

| 후보 | 출발점(잰 특성) | 선별 결과 |
|---|---|---|
| **A. 상대방별 기억**: 고객마다 가맹점을 열쇠로 하는 기억(그 가맹점에서의 과거 금액·마지막 시각·방문 간격·횟수). 금액은 "그 열쇠의 과거 금액 그대로 / 그 수준 주변 / 새로"의 혼합으로, 다음 (시각, 가맹점)은 기억된 열쇠들의 경쟁 위험 + 새로움으로 생성. 사기 상태가 기억 사용을 바꿈 | 재방문 금액 차이 중앙값 .32(생성 1.16), 직전 가맹점 반복 .175(생성 .042), 간격 자기상관 .19(생성 .05) | **통째로는 찾지 못함.** 조각: 노드별 벡터 기억을 가진 속성 상호작용 생성기(DG-Gen, arXiv 2412.15582 — 상대방 열쇠가 아니고 복사·회상 없음, 라벨 없음), 사용자별 key–value 기억을 가진 **예측용** 점과정(MoMENt, ACM TKDD 2024 — 열쇠가 잠재 성분), **규칙으로 짠** 수취인별 금액·주기 저장소(PersonaLedger), 쌍별 Hawkes·중첩 표집(Du et al. NeurIPS 2015; SimHawNet), 쌍별 주기(Buy It Again, KDD 2018 — 순위용), 토큰의 복사/생성 혼합(Reference-Aware Language Models; COGNet). **찾지 못한 것**: 상대방을 열쇠로 한 **수치 회상**(같은 값 그대로 + 잔차 혼합), 학습형 고객별 거래 생성기 안의 열쇠 기억, 상태에 따른 기억 사용 |
| **B. 가맹점 쪽 공유 상태**: 가맹점 × 달력 시간 상태표(어느 가맹점이 언제 사기 활성인가, 느리게 변하는 인기)를 먼저 만들고, 모든 고객의 열을 자기 문맥 + 이 공유 표에 조건부로 생성(표가 주어지면 고객끼리 조건부 독립 — 병렬 생성 유지) | 사기 가맹점의 .74가 둘 이상 고객의 사기에 등장(정상 .22), 약 190개 가맹점 풀과 특정 달에 집중, ARGN은 공유 통계를 뒤집음(.26) | **부분적으로 됨.** 조각: Fraud Detection Handbook 시뮬레이터 시나리오 2(단말기 × 28일 표로 라벨을 덧씌우는 **규칙**, 단말기 위험 특징으로 평가), DG-Gen(양 끝점에 시변 기억, 그러나 전역 단일 흐름·라벨 없음), 다중 부모 관계형 생성기(Graph-Conditional Flow Matching AAAI 2026, GRDM NeurIPS 2025, RelDiff — 공유 부모를 통한 의존은 있으나 **정적**, 시간 순서·시변 부모 상태 없음). **찾지 못한 것**: 학습·추정된 가맹점 × 시간 상태표가 독립적인 고객별 자기회귀 생성을 조건화하는 것, 사기 라벨·가맹점 위험 탐지 효용과 함께. "고객별 독립 생성이 가맹점 쪽 공유 구조를 잃는다"는 관찰은 행 독립 생성기·기기/IP에 대해서만 선행(Sajja 2604.13125의 P3과 명제 1)되고, 가맹점·달력 시간·고객별 순차 생성기에 대한 측정은 찾지 못함 |
| **C. 자유 생성에 맞춘 사기 구간 과정** (+ 상태 기울임 출력층) | 학습 상태 분류기가 교사 강요 손실은 같으나 자유 생성에서 무너짐; 표도 사기를 1.3–1.6배 과다 생성 | **원리가 선행됨 — 후보에서 내린다.** "Rescuing neural spike train models from bad MLE"(Arribas, Zhao, Park, NeurIPS 2020): 한 걸음 우도로 맞춘 이진 사건 자기회귀 모형이 자유 생성에서 폭주 → 자유 생성 표본과의 MMD를 점수 함수 기울기로 최소화. 진단·처방이 같다. "A Distributional Approach to Controlled Text Generation"(ICLR 2021)은 자유 생성 통계의 모멘트 맞춤. 상태 기울임은 화자별 출력 편향(Michel & Neubig, ACL 2018)·DExperts·logit adjustment와 같은 구성. 대조군 주의: 한 번으로 제한한 구간 단위 갱신 모형을 보통의 우도로 맞추면 같은 통계가 구성상 나올 수 있다 |

### 3차의 판단

- **A와 B는 한 가지 자료 특성에서 나온다: 거래는 고객과 상대방(가맹점)을 잇는 선이다.** 지금의 순차 표 생성기(TabularARGN, REaLTabFormer, TabDiT 등)가 유지하는 상태는 고객 수준 하나뿐이다. 거래 자료에는 고객, 가맹점(여러 고객이 공유), 고객–가맹점 쌍의 세 수준이 있다. A는 쌍 수준, B는 가맹점 수준의 상태를 생성기에 넣는 것이다. 교수님이 2026-11-09에 언급한 "graph 모델링이 제대로 되어 있지 않다"와 닿는다.
- 두 후보 모두 **조각은 선행되고 결합과 일부 요소만 찾지 못했다.** 가장 가까운 것은 DG-Gen(시변 노드 기억을 가진 속성 상호작용 생성기)과 TGN 계열의 기억, Handbook 시뮬레이터의 규칙이다. "새 기제"라고 쓸 수 없고, 쓸 수 있는 최대는 "고객별 순차 생성기에 쌍·상대방 수준 상태를 넣은 것은 읽은 범위에 없다"이다.
- **아직 재지 않은 것이 주장보다 먼저다.** (i) 쌍별 방문 주기가 우연보다 규칙적인가, 같은 금액의 반복이 얼마나 되는가, (ii) 사기의 가맹점 × 시기 집중이 순열 귀무보다 큰가, (iii) **이 구조를 볼 수 있는 탐지기 특징(가맹점 위험, 그 가맹점에서의 자기 금액 대비)을 넣으면 실제 자료의 상한이 오르는가** — 오르지 않으면 과제와 무관한 구조이고 성능으로 보일 수 없다, (iv) 기존 생성물이 이 구조에서 얼마나 틀리는가.
- 실제 자료 근거(위임): 단말기 위험 특징이 실제 Worldline 자료의 얕은 결정 나무에서 주된 사기 분기(Fraud Detection Handbook), 실제 10억 건 규모 자료의 단말기 × 주 단위 침해 지점 탐지(BreachRadar, arXiv 2009.11751 — 카드가 털린 곳이지 사기가 난 곳이 아님), 반복 구매 주기(Buy It Again, 실제 Amazon 자료). IBM 자료의 가맹점 쪽 집중은 시뮬레이터의 사기꾼 개체에서 나오므로 일반 주장에는 실제 자료가 필요하다. Sparkov에는 가맹점 습관도 가맹점 쪽 사기 집중도 없다.
- 주의(위임 보고의 지적, 타당함): "독립 생성으로는 **불가능**하다"는 과하다. 가맹점 ID와 절대 날짜를 열로 가진 고객별 모형은 고정된 가맹점–날짜 사기 패턴을 가중치로 외울 수 있다. 독립 생성이 엄밀히 잃는 것은 **새로 뽑은 공유 잠재 상태**다. 가맹점 × 기간 특징만 더한 대조군이 있어야 둘을 가른다.

### 3차의 미해결

- 전부 위임 보고이며 원문 대조를 하지 않았다. 후보를 등록하기 전에 DG-Gen, MoMENt, Arribas et al., Handbook 시뮬레이터 본문을 직접 확인한다.
- 미독·초록 수준: SLRC, ReCODE, HALO, PromptEHR, JODIE·DyRep·TGN 원문, "Generating Synthetic Financial Real-Time Payment Data Via Graph and Sequence Models"(ICDMW 2025, 비공개), APATE, Deep Factors, Dynamic Poisson Factorization, MOSTLY AI의 비문맥 외래 키 모형(문서 접근 실패).
- 특허·산업체 시스템은 보지 않았다. 계정–가맹점별 다음 날짜·금액 규칙은 특허에 있다고 보고됨.

### 출처 (3차)

- Hosseini et al., A Deep Probabilistic Framework for Continuous Time Dynamic Graph Generation (DG-Gen) — https://arxiv.org/abs/2412.15582
- Sahebi et al., MoMENt (ACM TKDD 2024) — https://doi.org/10.1145/3649504
- Bhagat et al., Buy It Again: Modeling Repeat Purchase Recommendations (KDD 2018) — https://doi.org/10.1145/3219819.3219891
- Du et al., Time-Sensitive Recommendation From Recurrent User Activities (NeurIPS 2015)
- Perez et al., SimHawNet — https://arxiv.org/abs/2203.07260
- Yang et al., Reference-Aware Language Models — https://arxiv.org/abs/1611.01628
- Scassola et al., Graph-Conditional Flow Matching for Relational Data Generation — https://arxiv.org/abs/2505.15668
- Ketata et al., Joint Relational Database Generation via Graph-Conditional Diffusion Models — https://arxiv.org/abs/2505.16527
- Araujo et al., BreachRadar: Automatic Detection of Points-of-Compromise — https://arxiv.org/abs/2009.11751
- Fraud Detection Handbook — https://fraud-detection-handbook.github.io/fraud-detection-handbook/
- Arribas, Zhao, Park, Rescuing neural spike train models from bad MLE (NeurIPS 2020) — https://arxiv.org/abs/2010.12362
- Khalifa et al., A Distributional Approach to Controlled Text Generation — https://arxiv.org/abs/2012.11635
- Michel, Neubig, Extreme Adaptation for Personalized Neural Machine Translation — https://arxiv.org/abs/1805.01817
- Liu et al., DExperts — https://arxiv.org/abs/2105.03023

---

## 추가 (2026-11-26, 4차) — 후보 "위반 패턴 생성"의 대조

사용자: 3차 뒤 "내가 분명 새 아이디어 생각해내라고 하지 않았니" → 후보를 새로 제안했다: 고객·가맹점·쌍의 **규칙(불변식)**을 두고, 행을 만들 때 먼저 "어느 규칙을 지키고 어느 규칙을 깨는가"(위반 패턴)를 상태에 조건부로 뽑은 뒤 지킴/깸 가지로 값을 만든다. 사기 상태는 위반 패턴의 분포를 통해서만 출력에 작용한다. 지시: "이 아이디어로 문헌 대조랑 위반 조합 측정 시작해. 그러고 나서 판단할게." 측정은 [ibm_violation_profile_v1](../ibm_violation_profile_v1/RESULTS.md).
읽은 방법: 위임 선별 2건(약 95회 검색·열람). **직접 확인**: "Reconstructing Fraudulent Strategies in Online Payments via Interpretable Inverse Reinforcement Learning"의 초록·서론·3.1–3.3절.

| 선행 | 수준 | 하는 것 | 후보와 겹치는 것 | 남는 차이 |
|---|---|---|---|---|
| **"Reconstructing Fraudulent Strategies in Online Payments via Interpretable Inverse Reinforcement Learning"** (PaySeqGen; He et al., arXiv 2611.04819, 2026-11-03, 발표처 없음) | 직접 | 사기꾼의 결제열 생성(Ant International 실제 자료). 연속한 두 결제 사이의 **결합 변화** δ = (카드: 유지/예전 것으로 복귀/새것, 기기: 같은 셋, 결제 문맥: 유지/교체, Δlog 금액, Δ간격)를 사기 시연에서 뽑아 후보 행동을 만든다. 본문: 이 성분들은 같은 결제 쌍에서 뽑아 "sampled jointly to preserve co-occurring behavioral changes". 후보 가운데 선택은 역강화학습으로 배운 보상 정책. 평가는 탐지기 증강과 온라인 A/B | 사기 자료에서 배운, 여러 필드에 걸친 유지/전환 **결합 패턴**을 사기 열 생성기 안에서 쓰고 탐지 효용으로 평가 | 기준이 **직전 결제·궤적**(사기꾼 자신의 흐름)이지 피해 고객·가맹점의 규칙이 아니다. 사기 궤적만 생성(정상 상태 없음 → 상태 조건 대비 없음). 패턴은 후보 제안이고 최종 선택은 보상 정책. 비모수 재표집 |
| "Solving the Class Imbalance Problem Using a Counterfactual Method for Data Augmentation" (CFA; Temraz & Keane, Machine Learning with Applications 2022) | 위임 | 다수 표본과 최대 두 특징만 다른 소수 표본의 쌍에서 "달라지는 특징 집합"을 가져와, 다른 다수 표본의 그 특징만 바꿔 소수 표본을 합성 | 드문 클래스 = 정상 표본에서 자료가 정한 소수 특징만 바꾼 것 | "지킴"이 이웃 표본과 같음이지 개체의 규칙이 아니다. 명시적 패턴 분포 없음, 독립 행, 과표집 전용 |
| 기록 연결의 hit–miss 모형(Copas & Hilton 1990; Steorts et al., JASA 2016)과 Fellegi–Sunter의 일치 패턴 모형 | 위임·초록 | 필드마다 "개체의 값 그대로 / 다른 데서 뽑음"의 지시자; 클래스(일치/불일치)별 필드 일치 패턴의 분포 | 필드별 지킴/깸 가지와 클래스 조건부 패턴 분포가 각각 있다 | 둘을 합친 전방 생성기가 아니다. 순차·드문 클래스 합성 없음 |
| "HoloDetect: Few-Shot Learning for Error Detection" (SIGMOD 2019) | 위임 | 깨끗한 값에 가하는 변형의 분포를 소수의 오류 예시에서 배워 오류를 합성, 탐지기 학습에 사용 | "드문 나쁜 사례가 깨끗한 것에서 어떻게 벗어나는지를 배워 생성"과 표본 효율 논리 | 셀 단위 문자열 편집, 필드 간 결합 패턴 없음, 개체·순서 없음 |
| Fraud Detection Handbook 시나리오 3, ADV-O | 위임 | 피해 고객 기준의 이탈을 규칙으로(금액 ×5) / 앞 사기에서 뒤 사기를 회귀 | 피해자 기준 이탈 | 손으로 정한 규칙 하나, 결합 없음 |

판정: **부분적으로 됨.** "여러 필드의 유지/전환을 결합해 사기 자료에서 배우고 사기 열 생성에 쓴다"는 PaySeqGen이 3주 전에 했다. 읽은 범위에서 찾지 못한 것은 (i) 기준을 **피해 고객·가맹점의 규칙**에 두는 것, (ii) 정상과 사기를 한 생성기에서 만들며 상태가 **패턴 분포를 통해서만** 작용하는 것, (iii) 표 생성기에서 **클래스에 따라 깨지는 함수 종속**을 모형화한 것. 새 기제라고 쓸 수 없고, 심사자가 요구할 기준선은 PaySeqGen(코드 공개 여부 미확인, 사기 전용이라 재구현 필요)과 CFA다. 또한 Sajja(2604.13125)의 규칙 평가는 규칙별 주변 발동률만 재고 **결합 발동은 재지 않는다**(위임).

측정이 문헌 판단에 더한 것([결과](../ibm_violation_profile_v1/RESULTS.md)): 이 자료에서 사기 행의 위반은 **규칙별로 거의 독립**이어서(독립 모형과의 TV .10–.11이 바닥 .09 수준) "결합 패턴"이라는 요소가 필요하지 않고, 사기의 표지는 사실상 채널 규칙 하나이며, 채택 스택 `RA`가 패턴 분포를 이미 바닥 범위로 맞춘다. 따라서 이 후보는 **IBM 자료에서 성능을 더 올릴 근거가 없다.** 남는 쓸모는 지금 스택을 한 문장으로 설명하는 틀과 생성물의 척도다.

### 4차의 미해결

- PaySeqGen의 부록(공개 자료 실험), 코드 공개 여부, 인용된 Lunghi et al.(2026)의 강화학습 사기 열 생성은 읽지 않았다.
- 미독·초록 수준: Fellegi–Sunter 원문, BART, Stoian et al.(ICLR 2024), AnomalyDiffusion, Fawcett & Provost(1997), CardSim. 찾지 않은 갈래: 인과의 sparse mechanism shift, 결측 패턴 혼합 모형, 침입 탐지 자료 생성.

### 출처 (4차)

- He et al., Reconstructing Fraudulent Strategies in Online Payments via Interpretable Inverse Reinforcement Learning — https://arxiv.org/abs/2611.04819
- Temraz, Keane, Solving the Class Imbalance Problem Using a Counterfactual Method for Data Augmentation — https://arxiv.org/abs/2111.03516
- Steorts, Hall, Fienberg, A Bayesian Approach to Graphical Record Linkage and De-duplication — https://arxiv.org/abs/1312.4645
- Heidari et al., HoloDetect: Few-Shot Learning for Error Detection — https://arxiv.org/abs/1904.02285
- Adams et al., Individualised Counterfactual Examples Using Conformal Prediction Intervals — https://arxiv.org/abs/2505.22326


## 추가 (2026-11-27, 5차) — 후보 "행위자 분리 기억"의 1차 확인

**후보.** 카드 한 장의 거래열은 한 행위자의 것이 아니다. 사기 구간은 다른 행위자(침입자)의 거래열이 주인의 거래열에 끼어든 것이다. 사기 상태를 "누가 쓰는가"로 보고, 생성기의 기억(과거를 읽고 쓰는 경로)을 행위자별로 가른다: 정상 행은 정상 과거만 읽고 쓰며, 사기 행은 주인의 기억을 읽지 않고 그 카드의 사기 과거와 모집단의 사기 분포만 읽는다. 기존에 찾은 "드문 상태가 무시된다"와 "문맥을 바꿔 넣어야 사기 출력층이 상태를 쓴다"는 이 관점에서는 출력 쪽에 나타난 같은 현상이다(사기 행은 주인의 문맥에 기대면 안 된다).

**자료 근거**: [ibm_actor_split_v1](../ibm_actor_split_v1/RESULTS.md) — 실제에서 사기 행이 주인의 과거에 기대는 정도는 정상 행의 1–2%, 주인은 사기 행이 들여온 가맹점을 받아들이지 않는다(879건 중 4건). 생성물 세 팔은 모두 둘을 섞는다.

**확인 수준: 1차뿐이다.** 웹 검색 7건의 결과 요약만 봤고 **원문은 하나도 새로 읽지 않았다**(PaySeqGen만 4차에서 직접 읽음). 아래 표는 대조가 아니라 대조할 목록이다.

| 축 | 가장 가까운 것 (정확한 제목) | 겹침 | 다른 점 | 확인 |
|---|---|---|---|---|
| 자료를 만든 규칙 | "Synthesizing Credit Card Transactions" (arXiv 1910.03033) | 사기꾼을 소비자와 별도의 개체 집단으로 만든다 — 이 자료에 두 행위자 구조가 있는 이유 | 규칙 기반 시뮬레이터. 학습형 생성기의 구조가 아니다 | 검색 요약 |
| 사기꾼만의 생성 | "Reconstructing Fraudulent Strategies in Online Payments via Interpretable Inverse Reinforcement Learning" (arXiv 2611.04819) | 사기꾼의 결제열을 사기꾼 자신의 직전 결제 기준으로 생성 | 사기만 생성. 주인의 열과 한 생성기에서 끼워 넣지 않고, 주인 쪽 기억의 오염을 다루지 않는다 | 4차에서 직접 |
| 탐지 쪽의 두 사용자 모형 | "An Expectation Maximization Approach to Detecting Compromised Remote Access Accounts" (FLAIRS 2013) | 탈취된 계정을 두 사용자 모형으로 보고 한 사용자 모형과 가능도를 비교 | 탐지. 생성기 아님. 나이브 베이즈, 순차 기억 없음 | 검색 요약 |
| 한 계정 뒤의 여러 사용자 | "π-Net: A Parallel Information-sharing Network for Shared-account Cross-domain Sequential Recommendations" (SIGIR 2019)와 공유 계정 순차 추천 계열 | 한 ID의 열에서 사용자별 표현을 가른다(shared-account filter unit) | 추천(다음 항목 예측). 사용자 표지가 숨어 있다. 라벨 달린 열의 생성이 아니다 | 검색 요약 |
| 생성기가 사기 행동 구조를 잃는다는 측정 | "Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: A Benchmark on Temporal, Velocity, and Multi-Account Signals" (arXiv 2604.13125) | 생성기가 개체 안의 사기 구조를 보존하지 못함을 잰다 | 재는 것이 다르다(몰림·속도·다계정). 두 행위자의 교차 의존은 재지 않는다. 부품 제안 없음 | 2차에서 일부 직접 |
| 화자별 상태 | 대화 모형의 화자별 순환 상태(DialogueRNN 계열) | 표지가 고르는 행위자별 상태 | 다른 분야, 인식 과제. **기억에 의한 항목이며 이번에 검색·확인하지 않았다** | 미확인 |

**1차에서 찾지 못한 것**: (가) 라벨 달린 거래열의 학습형 생성기에서 기억을 행위자별로 가르는 구조, (나) "사기 행이 주인의 과거를 읽는 정도"를 다른 고객의 과거로 바꿔 넣어 재는 측정, (다) 사기 행이 들여온 것을 그 뒤 정상 행이 다시 쓰는 오염의 측정.

**판단**: 대조는 **미결**이다. 기제 수준의 선행(상태가 고르는 여러 줄기의 기억, 전환 모형, 화자별 상태)은 다른 분야에 있을 것으로 본다 — 1–4차에서 매번 그랬다. 이 후보가 걸 수 있는 것은 기제의 새로움이 아니라 "자료의 성질(측정됨) → 지금 생성기들의 실패(측정됨, 세 팔 공통) → 그 자리를 고치는 부품"의 묶음이다. 그 묶음이 선행인지가 닫아야 할 질문이다.

**등록 전에 닫을 것**: 전환·구간별 순차 생성기(regime-switching, segment-wise), 침입·가장(masquerade) 열의 생성, 다중 행위자 궤적 생성, 공유 계정의 생성 모형, 순차 표 생성기에서 조건 열에 따라 문맥을 가리는 구조(masked/gated context). 위 표의 검색 요약 항목은 원문으로 확인한다.

**출처(검색 결과로 확인한 제목·위치)**: arXiv 1910.03033; arXiv 2611.04819; MIT Lincoln Laboratory 간행물 목록의 FLAIRS 2013 논문; SIGIR 2019 π-Net; arXiv 2604.13125.


## 추가 (2026-11-27, 6차) — 후보 "행위자 분리 기억"의 원문 대조

사용자 지시(2026-11-27): "문헌 원문 대조… 새로운 아이디어인지 아닌지 확인… 진행해". 5차에서 미결로 둔 축을 검색(20건)하고, 가까운 논문 14편의 원문을 내려받아 해당 대목을 직접 읽었다. **위임 없이 직접 읽은 것**이며, 읽은 범위는 아래 "확인" 열에 적는다(전문 통독이 아니라 초록·방법·해당 절). 모델 변경·학습·생성·평가 없음, test 미열람.

### 가. 같은 분야 — 거래 자료를 만드는 쪽

| 논문 (정확한 제목) | 원문에서 확인한 것 | 겹침 | 다른 점 | 확인 |
|---|---|---|---|---|
| "Synthesizing Credit Card Transactions" (arXiv 1910.03033) | 사기 기제가 둘이다. (1) 소비자 집단과 비슷한 **사기꾼 집단**을 따로 만든다 — 사기꾼마다 사는 곳, 선호 품목, 활동 요일, 활동 기간이 있다. 사기꾼 신원 표지도 만든다(공개 자료에는 없음). (2) 소비자마다 무작위 시점에 사기 거래를 넣는다 | ibm_actor_split_v1의 J1·J2가 잰 성질의 **출처** — 이 자료에서 두 행위자가 서로의 과거를 읽지 않는 것은 시뮬레이터의 규칙이다 | 규칙 기반 시뮬레이터. 학습형 생성기 아님 | "Synthesizing Fraud" 절 직접 |
| "PersonaLedger: Generating Realistic Financial Transactions with Persona Conditioned LLMs and Rule Grounded Feedback" (arXiv 2601.03149) | 도용 구간 과제(identity theft segmentation)를 **다른 사용자(secondary user)의 하루치 거래를 주 사용자의 n개월 이력에 시간순으로 끼워 넣어** 만든다. 라벨 = 다른 사용자의 거래 | "도난 카드의 거래는 다른 사람의 거래열이다"라는 **같은 관점**을 자료 구성에 쓴다. 두 줄기를 따로 만들어 끼워 넣으면 교차 의존은 구성상 0이다 | 사기 라벨이 있는 자료에서 **학습한** 생성기가 아니다(LLM + 규칙, 사후 끼워 넣기). 하루치 한 덩어리 — 번갈아 나옴 없음. 모형 안의 기억 경로를 다루지 않는다. 학습형 생성기가 둘을 섞는다는 측정 없음 | 과제 구성 문단 직접 |
| "Reconstructing Fraudulent Strategies in Online Payments via Interpretable Inverse Reinforcement Learning" (arXiv 2611.04819) | (4차에서 읽음) 사기꾼의 결제열만 생성 | 침입자 줄기의 생성 | 주인 줄기와 한 모형에서 다루지 않는다 | 4차 직접 |
| "Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: A Benchmark on Temporal, Velocity, and Multi-Account Signals" (arXiv 2604.13125) | 평가한 생성기(GaussianCopula, CTGAN, TVAE, TabularARGN)는 모두 **행을 서로 독립으로** 만든다. 결론: 행 안의 조건화는 행 사이의 시간 구조를 대신하지 못한다. 재는 것은 몰림·속도 규칙·기기 공유 | "생성기가 개체 안의 사기 구조를 잃는다"는 측정 | 순차 생성기를 다루지 않는다. 두 행위자의 교차 의존은 재지 않는다. 부품 제안 없음 | 결과·결론 절 직접 |
| "From Prediction to Decision: Decision-Focused Fine-Tuning of Autoregressive Tabular Transformers for Cost-Sensitive Financial Events" (arXiv 2611.34858) | IBM 카드 거래(2,440만 행)에서 자기회귀 표 트랜스포머를 생성형 사건 모형으로 두고, 라벨 결정만 비용에 맞게 미세조정한다. 생성 쪽은 사기 비율·라벨 분포의 보존만 본다 | 같은 자료, 자기회귀 생성 모형, 사기 | 합성 자료의 탐지 효용이 목적이 아니다. 행위자 구조 없음 | 초록·실험 절 일부 |
| "FINESSE: An Agent-Based Simulator and Benchmark Dataset for Multimodal Financial Event Sequences" (arXiv 2609.11993) | 사기는 고객의 숨은 위험 상태와 가맹점 위험 점수로 발생한다 | 사기 라벨이 있는 사건열 시뮬레이터 | 별도 행위자 없음. 규칙 기반 | 해당 절 검색 |

### 나. 같은 분야 — 탐지하는 쪽

| 논문 | 원문에서 확인한 것 | 겹침 | 다른 점 | 확인 |
|---|---|---|---|---|
| "An Expectation Maximization Approach to Detecting Compromised Remote Access Accounts" (FLAIRS 2013) | 탈취된 계정을 **두 사용자 모형**으로 본다 — 세션은 원래 사용자 또는 새 사용자가 만든다. 사용자별 나이브 베이즈, EM으로 공격자 모형을 세운다. 공격자가 사용자를 흉내 낼 수 있다는 점을 한계로 적는다 | 한 ID 뒤의 두 행위자 | 탐지. 순차 기억 없음. 생성기 아님 | 초록·서론·알고리즘 절 직접 |
| "Multiple perspectives HMM-based feature engineering for credit card fraud detection" (arXiv 1905.06247) | HMM 8개 — (정상 이력만 / 사기가 하나 이상 든 이력) × (카드 소지자 / 단말) × (금액 / 시간 간격). 각 HMM의 가능도를 특징으로 쓴다 | 정상 열과 사기 열을 **다른 순차 모형**으로 둔다 | 탐지용 특징. 가르는 기준이 "누가 쓴 행인가"가 아니라 "이력에 사기가 있는가"다 | 방법 절 직접 |

### 다. 다른 분야 — 같은 기제

| 논문 | 원문에서 확인한 것 | 겹침 | 다른 점 | 확인 |
|---|---|---|---|---|
| "Modeling Interleaved Hidden Processes" (ICML 2008) | 관측열이 **끼어드는 여러 은닉 과정**에서 나온다. 전환 과정이 토큰을 넘겨 한 시점에 한 과정만 활성이다. "활성이 아닌 과정은 멈춰 있다가 다시 활성이 될 때 이어진다." 동기 예: 프록시 뒤 여러 사용자의 웹 요청 — "사용자마다 하나씩인 과정들이 끼어들어 관측열을 만든다" | **가장 가까운 기제**: 한 ID의 열 = 행위자별 과정의 끼어듦, 각자의 상태가 따로 이어진다. 생성 모형이다 | HMM(신경망 아님). 누가 활성인지 숨어 있어 추론이 과제다(우리는 라벨로 주어지고 그 라벨도 생성한다). 표·거래·사기 아님 | 서론·모형 절 직접 |
| "DialogueRNN: An Attentive RNN for Emotion Detection in Conversations" (AAAI 2019) | 화자마다 상태 벡터(party state)를 둔다. 발화는 **그 화자의 상태만** 바꾼다. 듣는 쪽 상태는 기본형에서 그대로 둔다 | 관측된 행위자 표지가 어느 상태를 갱신할지 고른다 | 인식 과제(감정 분류). 화자 상태 갱신이 전체 문맥(global GRU)을 읽는다 — 줄기 사이를 막지 않는다 | 모형 절 직접. 5차의 "미확인" 항목을 닫는다 |
| "Recurrent Independent Mechanisms" (arXiv 1909.10893) | 활성화되지 않은 모듈의 은닉 상태는 **그대로 남는다** | 활성 줄기만 갱신 | 활성화를 주의로 학습한다(표지 아님). 일반 구조 | 방법 절 직접 |
| "Code-switched Language Models Using Dual RNNs and Same-Source Pretraining" (EMNLP 2018) | 언어마다 LSTM 셀 하나, 선택 비트가 고른다. 다만 한 셀의 상태를 다른 셀로 **넘긴다** | 표지가 고르는 두 셀, 생성 모형 | 상태가 이어져 흐른다 — 기억을 가르지 않는다 | 모형 절 직접 |
| "Markovian RNN: An Adaptive Time Series Prediction Network with HMM-based Switching for Nonstationary Environments" (arXiv 2006.10119) | 국면마다 은닉 상태 전이 가중치가 다르고, 국면별 은닉 상태를 믿음 가중 평균으로 합친다 | 국면별 상태 | 국면이 숨어 있다. 합쳐서 한 상태로 만든다. 예측 | 방법 절 검색 |
| "π-Net: A Parallel Information-sharing Network for Shared-account Cross-domain Sequential Recommendations" (SIGIR 2019); "DisenReason: Behavior Disentanglement and Latent Reasoning for Shared-Account Sequential Recommendation" (arXiv 2603.03782) | 한 계정의 열을 여러 사용자가 만든다고 보고, 숨은 사용자별 표현을 걸러 낸다(π-Net의 shared-account filter unit). DisenReason은 숨은 사용자 수를 추론한다 | "ID 하나가 행위자 하나는 아니다" | 추천. 사용자 표지가 숨어 있다. 라벨 달린 열의 생성 아님 | π-Net 방법 절, DisenReason 초록 직접 |

**읽지 못한 것**: "Temporal Transformer with Conditional Tabular GAN for Credit Card Fraud Detection: A Sequential Deep Learning Approach" (Mathematics 14(7), 2026) — 출판사 사이트가 접근을 거부했다. 검색 요약으로는 CTGAN이 만든 사기 **행**을 실제 사용자 열에 섞는 증강이다(행 단위 생성). "A Survey on Multi-Behavior Sequential Recommendation" (arXiv 2308.15701) — 검색 요약만(행동 종류별 부분열로 이력을 가르는 설계가 흔하다). **찾지 않은 것**: 다중 행위자 궤적 생성(관련이 약하다고 보고 뺐다), 특허, 확정 사기를 고객 프로파일 갱신에서 빼는 업계 관행(검색 1건, 결론 없음).

### 판단

- **기제는 선행이다.** "한 ID의 열을 행위자별 줄기로 두고, 활성인 줄기의 상태만 갱신한다"는 "Modeling Interleaved Hidden Processes"(생성 모형), "DialogueRNN: An Attentive RNN for Emotion Detection in Conversations"(관측된 표지), "Recurrent Independent Mechanisms"에 있다. 기제의 새로움은 주장할 수 없다 — 인용할 것.
- **관점도 선행이다.** "도난 카드의 거래는 다른 사람의 거래열"은 IBM 시뮬레이터("Synthesizing Credit Card Transactions")와 "PersonaLedger: Generating Realistic Financial Transactions with Persona Conditioned LLMs and Rule Grounded Feedback"의 자료 구성, 탐지 쪽의 두 사용자 모형에 있다.
- **이번 대조에서 찾지 못한 것**: (가) 사기 라벨이 있는 거래열에서 **학습한** 순차 표 생성기가 한 모형 안에서 기억의 읽기·쓰기를 행위자별로 가르는 구조, (나) 학습형 생성기가 두 줄기를 섞는다는 측정 — 다른 고객의 과거로 바꿔 넣어 재는 교차 읽기(ρ_f), 사기 행이 들여온 것을 정상 행이 다시 쓰는 오염, (다) 이 분야에서 두 기억이 번갈아 나오는 동안 각자 이어지게 하는 것.
- 따라서 **"자료의 성질(측정) → 학습형 생성기의 실패(측정) → 그 자리의 부품" 묶음은 이번 범위에서 선행을 찾지 못했다. 다만 그 폭은 좁다**: 알려진 기제를, 알려진 관점에 따라, 아직 넣은 예를 찾지 못한 자리에 넣는 것이다. 기여가 서려면 측정과 효과가 받쳐야 하고, 기제의 새로움에 기대서는 안 된다.
- **이번 대조가 새로 요구하는 비교 대상**: "두 생성기를 따로 학습해 끼워 넣기"(정상 열 생성기 + 사기 열 생성기, 라벨 과정에 따라 끼워 넣음 — PersonaLedger의 구성과 사기꾼 전용 생성의 조합). 이것은 부품 없이도 교차 의존을 구성상 0으로 만든다. **모형 안의 부품이 이 단순한 대안보다 낫지 않으면 부품의 근거가 없다.**
- **구분 실험(등록 전 초안)**: 같은 자료·같은 탐지기·같은 seed 규칙으로 (1) 채택 스택 `RA`, (2) `RA`의 기억을 행위자별로 가른 것, (3) 따로 학습해 끼워 넣기. 판정은 등록된 효용(실제 dev)과 구조 수치 셋(ρ_f, 사기 행이 들여온 가맹점의 받아들임, 침입자 자기 재방문)이 바닥 안으로 들어오는지. (2)가 (1)보다 효용이 높지 않으면 "구조는 맞췄으나 효용 이득 없음", (2)가 (3)보다 낫지 않으면 "끼워 넣기로 충분함"으로 기록한다.
- **한계가 더 분명해졌다**: 이 성질은 IBM 자료에서는 시뮬레이터의 규칙이고(원문 확인), PersonaLedger에서도 구성이다. **실제 카드 자료에서 침입자가 주인의 과거를 얼마나 읽는지를 잰 문헌은 이번에 찾지 못했다.** FLAIRS 2013 논문은 공격자가 사용자를 흉내 낼 수 있음을 적는다. 일반 주장은 실제 자료가 있어야 한다.

**대조 상태**: 5차의 미결 항목 가운데 전환·구간별 생성기, 가장(masquerade) 탐지·생성, 공유 계정, 화자별 상태, 조건 열로 문맥을 가리는 구조는 위와 같이 닫았다. 다중 행위자 궤적 생성과 MDPI 논문 원문은 닫지 못했다. 검색으로 못 찾은 것이 없다는 증명은 아니다.

**출처(직접 내려받아 읽은 원문)**: arXiv 1910.03033; arXiv 2601.03149; arXiv 2604.13125; arXiv 2611.34858; arXiv 2609.11993; MIT Lincoln Laboratory가 공개한 FLAIRS 2013 논문 PDF; arXiv 1905.06247; ICML 2008 논문집 413번; arXiv 1811.00405; arXiv 1909.10893; arXiv 1809.01962; arXiv 2006.10119; SIGIR 2019 π-Net 저자 공개본; arXiv 2603.03782.


## 추가 (2026-11-27, 7차) — 다른 생성 논문들은 기여를 어떻게 세웠는가

사용자 지시(2026-11-27): "데이터의 특성을 파악해서… 받았던 피드백… 다른 논문들은 어떤 식으로 기여를 내세웠는지 꼼꼼하게 문헌조사", 그리고 "고객–가맹점 방향으로 진행하는 게 맞다고 판단하는가". 후보의 선행을 찾는 조사가 아니라 **주장의 짜임**을 보는 조사다. 표·순차 표·거래 생성 논문 17편을 내려받아 초록과 기여 문단을 직접 읽었다(전문 통독 아님, 위임 없음). 모델 변경·학습·생성·평가 없음, test 미열람.

### 교수님 말씀 원문 (2026-11-09 녹취록)

- "서브 아키텍처상에서 데이터의 특성 고려해서 이런이런 형태의 component가 새로 추가되었을 때 뭔가 결과가 좋아진다… 데이터셋의 특성을 반영할 수 있는 어떤 component가 타 사람 대비해서 뭔가 하나 있어야… 범용적인 게 아니라 예를 들어 finance 중에서도 transaction data라고 한다면, 그것과 가지고 있는 고유의 특성을 뭔가 아키텍처상에서 녹여낼 수 있느냐"
- "설명이 되어야 할 것 같아. 내가 이거 왜 넣었다. 명분이 있어야… 잘 작동해, 그런 거 넣으니까 다른 것 대비해서 우리가 좋아"
- "graph attention 부분을 사용하는 연구들이 최근에 조금씩 나오는 것 같았고, graph 모델링이 제대로 되어 있나 보면 사실 그렇진 않거든"
- "큰 연구를 3개 엮어서… 그 모델 아키텍처상에서 가지고 있었던 아이디어가 다른 데에도 적용되고 적용되고"

### 논문별 — 내세운 자료의 성질 → 기존 모형의 한계 → 부품

| 논문 (정확한 제목) | 내세운 자료의 성질 | 그래서 넣은 부품 |
|---|---|---|
| "Modeling Tabular Data using Conditional GAN" (NeurIPS 2019, arXiv 1907.00503) | 표에는 이산·연속 열이 섞여 있고, 연속 열은 봉우리가 여럿이며, 범주 열은 심하게 치우쳐 있다 | 봉우리별 정규화; 조건부 생성기 + 표집에 의한 학습 |
| "Using GANs for Sharing Networked Time Series Data: Challenges, Initial Promise, and Open Questions" (IMC 2020, arXiv 1909.13403) | 시계열에 메타데이터가 딸려 있다; 긴 시간 상관; 값 범위가 개체마다 크게 달라 모드 붕괴 | 메타데이터 생성을 시계열에서 분리; 범위(최대·최소)를 따로 생성; 한 번에 여러 시점 출력. 원문이 "이 생각은 Markov 모형에 있었다"고 적는다 |
| "Tabular Transformers for Modeling Multivariate Time Series" (arXiv 2011.01843) | 행은 필드들로 이루어지고 행들이 시간순으로 이어진다(계층 구조) | 필드 트랜스포머 → 행 임베딩 → 순서 트랜스포머 |
| "FATA-Trans: Field And Time-Aware Transformer for Sequential Tabular Data" (arXiv 2310.13818) | 필드에는 변하는 것과 고정된 것이 있다; 행 사이 시간 간격에 행동 패턴이 있다 | 고정·변동 필드를 따로 처리하는 두 필드 트랜스포머; 시간 간격 위치 임베딩 |
| "REaLTabFormer: Generating Realistic Relational and Tabular Data using Transformers" (arXiv 2302.02041) | 표들이 부모–자식 관계로 묶여 있다 | 부모 표를 먼저 만들고 그에 조건부로 자식 열을 생성(Seq2Seq) |
| "ClavaDDPM: Multi-relational Data Synthesis with Cluster-guided Diffusion Models" (arXiv 2405.17724) | 여러 표가 외래 키로 이어지고, 떨어진 표 사이에 상관이 있다 | 군집 라벨을 매개로 한 유도 확산; 다중 부모 맞춤 |
| "Graph-Conditional Flow Matching for Relational Data Generation" (arXiv 2505.15668) | 외래 키 관계가 그래프를 이룬다(다중 부모, 여러 종류의 연결) | 잡음 제거 망 안에 GNN — 연결된 레코드의 정보를 읽는다 |
| "Diffusion Transformers for Tabular Data Time Series Generation" (ICLR 2025, arXiv 2504.07566) | 행 안은 이질적이고, 열의 길이가 제각각이다 | 행별 VAE + 행 안 자기회귀 복호기; 소수 자릿수 표현; 채움 예측으로 길이 생성 |
| "TimeAutoDiff" (TMLR 2025, arXiv 2406.16028) | 이질적 특징 + 시간 구조 | VAE + 잠재 확산, 전체 궤적을 한 번에 표집 |
| "TransactionGPT" (arXiv 2511.08939) | 거래 자료는 메타데이터(가맹점 ID처럼 값이 수백만 개)·특징 벡터·시간이 겹친 구조다 | 3D 트랜스포머, 가상 토큰으로 두 양식 융합 |
| "A Deep Probabilistic Framework for Continuous Time Dynamic Graph Generation" (arXiv 2412.15582) | 상호작용은 두 노드 사이에 어느 시각에 생기는 선이다 | 선 하나의 결합 확률을 자기회귀로 직접 모형화 |
| "Reconstructing Fraudulent Strategies in Online Payments via Interpretable Inverse Reinforcement Learning" (arXiv 2611.04819) | 사기 결제열은 선택 → 결제 결과 → 다음 행동 조정의 연쇄다 | 역강화학습으로 정책 복원, 후보 행동 구성 |
| "Sequential RC-TGAN: Generating Relational Time Series with Spectral Envelope Loss" (arXiv 2606.31904) | 범주형 시계열에 주기성이 있는데 원-핫 부호화는 이를 못 담는다 | 스펙트럼 포락선 손실 |
| "TabularARGN: A Flexible and Efficient Auto-Regressive Framework for Generating High-Fidelity Synthetic Data" (arXiv 2501.12012) | (자료의 성질을 내세우지 않는다) | 효율·유연성·단순함을 기여로 든다 |
| "Improve Fidelity and Utility of Synthetic Credit Card Transaction Time Series from Data-centric Perspective" (arXiv 2401.00965) | 카드 거래열 | 전처리 방식 다섯 가지(모형 변경 없음) |
| "Seq2Synth: Benchmarking Temporal Fidelity in Synthetic Sequential Tabular Data" (arXiv 2607.15606); "Realistic Synthetic Financial Transactions for Anti-Money Laundering Models" (arXiv 2306.16424) | (평가·자료 논문) | 벤치마크·자료 |

### 공통된 짜임

1. **자료의 종류 전체에 해당하는 구조적 성질을 한 문장으로 든다.** "열에 봉우리가 여럿", "시계열에 메타데이터가 딸림", "행은 필드로 이루어짐", "표들이 키로 이어짐", "필드에 고정·변동이 있음". 한 자료에서 잰 통계가 아니라, 듣는 사람이 측정 없이도 수긍하는 성질이다.
2. **기존 모형이 그 성질을 구조상 담지 못한다고 든다.** 성능이 낮다는 것만이 아니라 "담을 자리가 없다"는 주장이다.
3. **부품은 그 성질의 이름을 딴다.** 부품의 기제는 대개 이미 있던 것이다(조건부 GAN, 혼합 정규, Seq2Seq, GNN, 묶음 출력). DoppelGANger는 선행을 본문에 적으면서 기여로 든다. 새로움은 "성질 ↔ 부품"의 짝에 있다.
4. **여러 자료 + 부품을 뺀 비교(ablation)로 받친다.** 기여 목록은 대개 셋이다: 성질·문제, 부품, 평가(흔히 새 지표나 벤치마크 포함).

### 이 틀에 대 본 지금까지의 후보

- 2–6차 후보(상태 기준 이탈, 위반 조합, 행위자 분리)는 틀의 1번에서 어긋난다. 출발점이 **한 시뮬레이터 자료의 사기 행(0.1%)에서 잰 통계**였다. 자료의 종류 전체에 해당하는 구조적 성질이 아니다.
- 1–6차의 선별 기준("기제가 어디든 있으면 내림")은 틀의 3번과 어긋난다. 위 논문들의 부품 기제는 거의 다 선행이 있다.

### "거래는 고객과 가맹점 사이의 사건이다"를 이 틀에 대 보면

- **1번(성질)에 맞는다.** 카드 결제·송금·전자상거래에 모두 해당하는 구조적 성질이고, 측정 없이 수긍된다. "표들이 키로 이어진다"(REaLTabFormer, ClavaDDPM)와 같은 종류의 주장인데, 두 번째 부모(가맹점)가 **여러 고객의 열에 공유되고 시간에 따라 변한다**는 점이 다르다.
- **2번(구조상 한계)에 맞는다.** TabularARGN, REaLTabFormer, TabDiT는 가맹점을 고객 열의 범주 값 하나로 두고, 고객끼리 독립으로 생성한다. 가맹점 쪽 상태를 둘 자리가 없다.
- **내 결과와 맞물린다.** 채택 스택의 효용 상승 .142 → .491(+.349) 가운데 +.324가 가맹점에 관한 고침에서 나왔다(이력 참조 가맹점 .142 → .306, 가맹점 속성 일관성 + 방문율 보정 .331 → .491; 나머지 .306 → .331은 간격 표; RESEARCH_DECISIONS 2026-11-10). 원형 모형이 가장 크게 틀린 곳이 "가맹점을 개체로 다루지 못함"이었다는 뜻이다. 지금은 이것이 모형 밖의 표·규칙 여러 개로 흩어져 있다.
- **교수님 말씀과 닿는다.** "graph 모델링이 제대로 되어 있지 않다", 다른 자료로 이어지는 실(송금·자금세탁).
- **약한 곳 (가)**: 과제로 보일 수 있는가. 등록 탐지기의 특징은 고객 수준이다. 가맹점 쪽 구조를 볼 수 있는 특징(가맹점 위험 등)을 넣었을 때 **실제 자료의 상한이 오르지 않으면** 이 구조는 사기 탐지 과제와 무관하고 성능으로 보일 수 없다(3차의 미측정 항목 iii). 탐지기 특징을 넓히는 것은 측정 도구의 변경이므로 등록이 필요하다.
- **약한 곳 (나)**: 남은 여지. 내 스택이 이미 가맹점 쪽을 표·규칙으로 메웠다(dev .49, 상한 .61). 부품으로 바꿔서 더 오를 여지가 얼마인지는 재지 않았다. 4차(위반 조합)에서 여지 없음으로 끝난 전례가 있다.
- **약한 곳 (다)**: 자료. IBM의 가맹점 쪽 사기 집중은 시뮬레이터의 사기꾼 개체에서 나온다. Sparkov에는 가맹점 쪽 구조가 없다. 양쪽 ID가 있는 둘째 자료가 필요하다(후보: Fraud Detection Handbook 시뮬레이터, PaySim, IBM의 자금세탁 자료 — 모두 시뮬레이터; 실제 자료는 공동 연구 쪽).
- **약한 곳 (라)**: 가까운 선행의 원문 미확인. DG-Gen은 이번에 초록·기여 문단만 읽었다(상호작용을 선으로 직접 생성 — 고객별 열·사기 라벨·탐지 효용의 틀이 아니다). "Generating Synthetic Financial Real-Time Payment Data Via Graph and Sequence Models"(ICDMW 2025)는 비공개여서 읽지 못했다 — 제목으로는 가장 가까울 수 있다.

### 판단

방향은 맞다고 본다 — 지금까지의 후보 가운데 위 논문들의 짜임(1–3번)에 맞는 유일한 것이고, 내 결과가 이미 그쪽을 가리킨다. 다만 "진행"은 설계가 아니라 **3차에서 빚진 측정부터**여야 한다: (iii) 가맹점 쪽 특징을 넣으면 실제 자료의 상한이 오르는가, (iv) 지금 스택이 가맹점 쪽 구조에서 얼마나 틀리는가. 둘 중 하나라도 "아니다"면 이 방향은 사기 탐지 과제로는 보일 수 없다 — 그때는 과제 쪽 재검토이지 부품 탓이 아니다.

**출처(직접 내려받아 초록·기여 문단을 읽은 원문)**: arXiv 1907.00503; 1909.13403; 2011.01843; 2310.13818; 2302.02041; 2405.17724; 2505.15668; 2504.07566; 2406.16028; 2511.08939; 2412.15582; 2611.04819; 2606.31904; 2501.12012; 2401.00965; 2607.15606; 2306.16424. 교수님 말씀은 사용자가 2026-11-25에 준 녹취록 두 건.
