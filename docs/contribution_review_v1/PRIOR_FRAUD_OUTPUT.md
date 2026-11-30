# 사기 전용 출력층 쪽을 바꾸는 형태의 선행 대조 (2026-11-30)

사용자 지시(2026-11-30): "네, 대조부터" — 모델 안의 기여를 "사기 여부를 정하는 부분"이 아니라 "사기 전용 출력층" 쪽에 두는 방향의 선행 연구 대조. **문헌 작업만이다. 모델·등록 조건·실행은 바꾸지 않았고, 새 측정도 하지 않았고, 새로움 주장도 없다.**

## 0. 무엇을 대조하는가

출발점은 [onset_information_v1](../../study1_state_first/onset_information_v1/RESULTS.md)의 추가 측정(결과를 본 뒤에 넣은 것): 고객의 첫 사기는 "하루 중 시각"과 묶여 있다.

지금 모델의 상태(코드로 확인):
- 생성하는 열은 간격, 가맹점, 금액, 업종, 결제 방식, 사기 라벨이다. **하루 중 시각은 열에 없다**(`configs/ibm_tabformer_v1.json`).
- 생성물에는 하루 주기가 없다(집중도 .036 대 실제 .49; 2026-11-12 ibm_time_diag_v1).
- **등록한 탐지기도 시각을 보지 않는다**(`benchmarks/fraud_utility.py`: 금액, 간격, 가맹점 반복, 위치, 업종, 결제 방식과 그 이력).

그래서 후보는 두 형태다.
- (가) 시각을 생성 열로 넣는다. 모델이 "지금 몇 시인지"를 알고 만들게 된다.
- (나) 그 위에서, 사기 전용 출력층이 사기 거래의 시각을 정상 거래와 다르게 만든다(상태에 따라 갈린 시각 분포).

## 1. 방법

- 이전 기록을 먼저 읽었다: 2026-11-08(사기 전용 출력층), 11-09(Sparkov의 야간 비율은 시각 열이 없어 표현 불가), 11-12(시간 구조 진단, Banksformer 본문 확인), 11-27(행위자 분리), 11-29([상태 과정 쪽 대조](PRIOR_INMODEL_STATE.md)).
- 검색 11회(extended 7, standard 4): 시각을 넣은 거래열 생성, 달력·주기 인코딩, 표시에 따라 갈린 시간 분포, 사기와 하루 중 시각, 원형 분포 출력층, 드문 클래스 전용 디코더, 2026년 최신.
- 이번에 원문을 직접 읽은 것: "Synthesizing Credit Card Transactions" 본문 전체. 초록만 직접 읽은 것: "Marked Temporal Dynamics Modeling based on Recurrent Neural Network", "Behavior-Grounded Semantic Enrichment for Financial Fraud Modeling and Reasoning". 나머지는 이전 독해 기록이나 검색 요약이며 표에 적었다.

## 2. 확인한 논문

| 논문 | 읽은 범위 | 무엇을 하나 | 후보와 겹치는 것 | 다른 것 |
|---|---|---|---|---|
| "Banksformer: A Deep Generative Model for Synthetic Transaction Sequences" (ECML PKDD 2022) | 2026-11-12에 저자 학위논문 2장으로 본문 확인. 이번에는 검색 요약만 | 거래 유형 → 날짜 → 금액 순으로 한 줄을 만들고, 달력 특징(월, 일, 월말까지 남은 날, 요일)을 주기 인코딩해 날짜 생성에 쓴다 | **(가)와 같다**: 달력 정보를 모델 안에 넣어 날짜 무늬를 살린다 | 하루 중 시각은 인코딩 목록에 없다(요약 기준). 사기 라벨·가맹점·합성 학습 탐지 평가 없음 |
| "Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus" (KDD 2025) | 본문 전체(2026-11-29) | 사건의 시각을 먼저 만들고, 하루·주 리듬을 위한 주간 시각 임베딩을 넣는다 | **(가)와 같다**: 시계를 입력으로 준다 | 이동 경로. 드문 라벨·사기 없음 |
| "Tabular Transformers for Modeling Multivariate Time Series" (ICASSP 2021), "REaLTabFormer: Generating Realistic Relational and Tabular Data using Transformers", "Improve Fidelity and Utility of Synthetic Credit Card Transaction Time Series from Data-centric Perspective" | 2026-11-29 본문. 시각 열을 어떻게 넣었는지는 이번에 확인하지 못함(마지막 논문은 "날짜·시각 합치기" 전처리를 한다고 기록돼 있음) | 열을 가리지 않고 한 칸씩 만든다 | 시각을 열로 넣으면 별도 부품 없이 생성 대상이 된다 — **(가)는 열 구성(전처리)의 선택이다** | 사기 쪽 평가 없음 |
| "Marked Temporal Dynamics Modeling based on Recurrent Neural Network" (arXiv 1701.03918) | 초록 직접 | 사건의 종류(표시)마다 다른 강도 함수를 두어 "종류와 시간이 서로 얽힌다"를 모형에 넣는다 | **(나)와 같다**: 종류에 따라 시간 분포가 갈린다 | 다음 사건 예측용. 하루 주기·드문 종류·생성 평가 없음 |
| "Addressing Mark Imbalance in Integration-free Neural Marked Temporal Point Processes" (NeurIPS 2025) | 초록·서론(2026-11-29) | 드문 표시를 먼저 정하고 시간을 나중에 정한다 | **(나)의 순서와 같다** | 예측용. 생성·효용 없음 |
| "Feature Engineering Strategies for Credit Card Fraud Detection" (Expert Systems with Applications, 2016) | 검색 요약(초록 수준) | 실제 유럽 카드 자료. 고객의 평소 거래 시각을 원형 분포(von Mises)로 잡아 탐지 특성으로 쓰면 절감액이 평균 13% 늘었다고 보고 | 성질의 **실제 자료 근거**: 사기 탐지에 하루 중 시각이 쓸모 있다 | 탐지 쪽. 생성 아님 |
| "Synthesizing Credit Card Transactions" (IBM 자료를 만든 시뮬레이터) | **본문 전체 직접** | 고객의 구매는 아침·오후·밤, 평일·주말에 따라 달라진다. 사기는 따로 만든 사기꾼 집단이 낸다: 사기꾼마다 사는 곳, 사는 물건, 구매 요일이 있고 "정해진 일정과 장소에서" 한다 | IBM 자료에서 사기의 시각이 정상과 다른 것은 **시뮬레이터의 규칙**이다(사기꾼의 일정 ≠ 카드 주인의 일정) | 규칙 기반. 학습형 생성기 아님 |
| "Behavior-Grounded Semantic Enrichment for Financial Fraud Modeling and Reasoning" (arXiv 2609.34211) | 초록 직접, 나머지는 검색 요약 | 실제 자료(IEEE-CIS)에 맞춘 주기 분포로 시각을 붙인다. 사기가 한낮에 몰린다고 보고(요약 기준) | 실제 자료에서 사기의 시각 무늬 | 시각을 학습형 생성기가 만들지 않는다. 거래 순서·라벨은 그대로 둔다 |

상태별 출력층 자체의 선행(드문 클래스 전용 출력층, 행 단위의 정상/사기 분리 생성, "먼저 고르고 갈린 출력")은 2026-11-08, 11-09, 11-29 기록 그대로이며 이번에 바뀐 것은 없다.

## 3. 대조 (AGENTS.md의 네 항목)

- **가장 가까운 선행 방법**
  - 모델에 시계를 준다: "Banksformer: A Deep Generative Model for Synthetic Transaction Sequences"(달력), "Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus"(주간 시각 임베딩).
  - 종류에 따라 시간 분포를 가른다: "Marked Temporal Dynamics Modeling based on Recurrent Neural Network".
- **정확한 겹침**
  - (가)는 그대로 겹친다. 게다가 한 칸씩 만드는 뼈대에서는 시각을 열로 넣는 것만으로 되므로, 부품이 아니라 전처리 선택이다.
  - (나)의 기제(종류별 시간 분포)도 있다. 우리 쪽에서 보면 이미 만든 사기 전용 출력층에 열 하나(시각)를 더하는 것이다.
- **읽은 범위에서 찾지 못한 것** (없다고 단정하지 않는다): 순차 거래 생성기에서 드문 라벨 상태가 시각 분포를 가르는 출력층, 그리고 그것을 합성 학습 사기 탐지로 평가한 것.
- **남은 문제의 증거**
  - 있는 것: 생성물에 하루 주기가 없다(.036 대 .49). 첫 사기와 하루 중 시각의 묶임(추가 측정, 사후). Sparkov에서도 사기의 야간 비율이 다르나 시각 열이 없어 표현하지 못했다(2026-11-09).
  - **없는 것: 이것이 과제(탐지 성능)에 닿는다는 증거.** 등록한 탐지기는 시각을 보지 않으므로, 생성기가 시각을 아무리 잘 만들어도 지금 평가의 수치는 바뀌지 않는다. 2026-11-12 진단도 "간격 구조는 효용 격차와 무관"이었다(다만 그 탐지기는 시각을 못 본다).
- **가르는 실험** (제안이다. 등록·실행하지 않았다)
  0. 먼저(싸다; CPU, train 고객만): 실제 자료로 학습한 탐지기에 하루 중 시각 특성을 넣으면 탐지 성능이 오르는가. 오르지 않으면 이 방향은 여기서 내린다.
  1. 시각을 열로만 넣은 뼈대(전처리만) — 사기의 시각 분포가 살아나는가. 살아나면 전용 부품은 필요 없다.
  2. 공유 출력층 대 사기 전용 출력층(시각 포함) — 2026-11-08의 결과(공유 출력층은 라벨을 줘도 출력이 안 바뀜)가 시각에서도 나오는가.
  3. 탐지 성능 비교. 탐지기에 시각 특성을 넣는 것은 등록한 평가의 변경이므로 날짜를 적은 수정안이 먼저 필요하다.

## 4. 설계 전에 걸리는 것

1. **지금 평가로는 효과가 수치에 나올 수 없다.** 탐지기가 시각을 보지 않는다. 평가에 시각 특성을 넣으면 그때부터는 다른 평가이고, 지금 돌고 있던 확인 실험(C1)의 탐지기와 달라진다.
2. **(가)는 전처리 수정이다.** 교수님 기준의 "모델 안의 component"로 내세우기 어렵다. 심사자는 "기존 모델에 시각 열 하나 넣으면 되지 않느냐"고 물을 것이고, 그 대조(실험 1)를 반드시 넣어야 한다.
3. **(나)는 이미 만든 것의 연장이다.** 사기 전용 출력층은 2026-11-08에 만들었고 TabularARGN에서만 이득이 있었다. REaLTabFormer는 상태에 따라 출력을 이미 바꾸므로(2026-11-09 결과와 2026-11-27 재검토: 전용 출력층의 이득 없음) 시각 열만 넣으면 될 가능성이 높다. 그러면 다시 "한 뼈대의 결함 보수"가 된다.
4. **IBM 자료의 사기 시각 무늬는 시뮬레이터 규칙이다.** 실제 자료 쪽 근거는 탐지 문헌에 있으나(위 2016년 논문), 이번에는 초록 수준으로만 확인했다.
5. 남은 성능 차이의 약 70%는 정상 거래 쪽이다(2026-11-12). 사기 거래 쪽을 고쳐서 얻을 수 있는 몫은 약 .04로 기록돼 있다(등록한 탐지기 기준).

## 5. 판단 (작성자의 판단이다. 결정은 사용자에게)

- 이 방향을 "새 component"로 세우기는 어렵다. 기제 둘 다 선행이 있고, 한쪽은 전처리이고, 다른 쪽은 이미 만든 것에 열 하나를 더하는 것이다.
- 다만 이번 측정이 준 것은 따로 있다. "사기 거래는 카드 주인이 아니라 다른 사람(사기꾼)이 자기 일정대로 낸다"는 것이 시각에서도 보였다는 점이다. 이것은 2026-11-27의 측정(사기 거래는 주인의 과거에 기대지 않는다: 실제 .016, 생성물 .33–.90)과 같은 성질의 다른 면이고, 실제 자료 근거("An Adversary Model of Fraudsters' Behavior to Improve Oversampling in Credit Card Fraud Detection": 주인의 직전 거래로는 첫 사기를 예측하지 못한다)와 방향이 같다. 즉 **지금의 사기 전용 출력층을 "왜 넣었는가"의 근거는 하나 더 생겼지만, 새 부품의 자리가 생긴 것은 아니다.** (이 연결은 내 해석이며 따로 재지 않았다.)
- 방향을 가르는 가장 싼 다음 걸음은 실험 0이다. 등록이 먼저다.

## 6. 확인하지 못한 것

- "Banksformer: A Deep Generative Model for Synthetic Transaction Sequences"가 하루 중 시각을 다루는지는 원문으로 다시 확인하지 않았다(PDF만 있어 열지 않았다).
- "Feature Engineering Strategies for Credit Card Fraud Detection"은 원문을 읽지 않았다(PDF만 있음). 13%는 검색 요약의 수치다.
- "Tabular Transformers for Modeling Multivariate Time Series"의 생성 모형이 시각 열을 어떻게 넣었는지는 본문에서 찾지 못했다.
- 2609.34211의 "사기가 한낮에 몰린다"는 검색 요약이며 본문에서 확인하지 않았다.
- IBM 자료에서 사기와 정상의 시각 분포 자체(몇 시에 몰리는지)는 재지 않았다. 잰 것은 "시각을 넣으면 첫 사기를 더 잘 맞힌다"뿐이다.
- 이동 경로·통신 흐름·건강 기록 쪽의 "상태에 따라 갈린 시각 생성"은 검색 요약 수준이다. 특허·산업체 시스템은 보지 않았다.

## 출처

- Nickerson et al., Banksformer: A Deep Generative Model for Synthetic Transaction Sequences — https://mlanthology.org/ecmlpkdd/2022/nickerson2022ecmlpkdd-banksformer
- Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus — https://arxiv.org/abs/2409.13790
- Padhi et al., Tabular Transformers for Modeling Multivariate Time Series — https://arxiv.org/abs/2011.01843
- Marked Temporal Dynamics Modeling based on Recurrent Neural Network — https://arxiv.org/abs/1701.03918
- Addressing Mark Imbalance in Integration-free Neural Marked Temporal Point Processes — https://arxiv.org/abs/2510.20414
- Bahnsen et al., Feature Engineering Strategies for Credit Card Fraud Detection — https://www.aminer.org/pub/5736968b6e3b12023e5962ed/feature-engineering-strategies-for-credit-card-fraud-detection
- Altman, Synthesizing Credit Card Transactions — https://arxiv.org/abs/1910.03033
- Shao et al., Behavior-Grounded Semantic Enrichment for Financial Fraud Modeling and Reasoning — https://arxiv.org/abs/2609.34211
