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
