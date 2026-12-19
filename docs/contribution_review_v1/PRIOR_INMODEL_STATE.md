# 상태 과정을 모델 안으로 옮기는 형태의 선행 대조 (2026-11-29)

사용자 지시(2026-11-29): "진행해" — 설계가 "모델 밖의 확률표"에서 "모델 안에서 함께 학습되는 부품"으로 바뀌므로, 바뀌는 부분만 추가로 확인한다. **문헌 작업만이다. 모델·등록 조건·실행은 바꾸지 않았고, 새로움 주장도 없다.**

찾는 것: 드물고(약 0.1%) 한 번 시작하면 이어지는 관측 라벨 상태(사기)를, 한 줄씩 만드는 순차 표 생성기 안에서 학습시키고, 자유 생성에서 무너지지 않게 한 연구.

## 1. 방법

- 이전 기록을 먼저 다시 읽었다: [contribution_review_v1](REVIEW.md), [ibm_design_v2](../ibm_design_v2/PRIOR_WORK.md)(2026-11-11, 준마르코프 계열), [ibm_design_v3](../ibm_design_v3/PRIOR_WORK.md)(2026-11-26, 3차의 후보 C).
- 검색 13회(extended 9, standard 4): 사기 라벨 거래열 생성, 명시적 지속 시간·국면 전환 신경 생성 모형, 자유 생성에서의 사건율 표류와 그 처방, 이상 구간·건강 기록·통신 흐름의 드문 상태 생성, 라벨을 먼저 만드는 순차 생성, 표시가 드문 점과정.
- 본문을 직접 읽은 것 3편(아래 표시), 초록·해당 대목만 확인한 것 3편. 나머지는 검색 요약뿐이다.

## 2. 확인한 논문

| 논문 | 읽은 범위 | 무엇을 하나 | 우리 형태와 겹치는 것 | 다른 것 |
|---|---|---|---|---|
| "Deep Explicit Duration Switching Models for Time Series" (NeurIPS 2021, arXiv 2110.13878) | 초록, 모형 절의 지속 시간 대목 | 깊은 시계열 생성 모형 안에 국면 변수와 **구간 길이 세는 변수**(1 늘리거나 1로 되돌림)를 넣고 함께 학습 | "상태가 이어지는 길이를 모델 안에서 학습한다" — 기제가 같다 | 상태가 잠재(관측 라벨 아님), 드물지 않음, 연속값 시계열, 분할·예측용. 표·거래·사기 아님 |
| "Recurrent Hidden Semi-Markov Model" (ICLR 2017) | 이번에 직접 읽지 않음(이전 위임 독해 + 이번 검색 요약) | 구간 길이를 세는 변수 + 구간마다 다른 RNN 출력 | 구간 길이 + 상태별 출력 | 위와 같음 |
| "Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus" (KDD 2025) | 본문 전체(2026-11-29 재독) | 사건마다 모드를 먼저 고르는 학습되는 층 + 모드별 출력 분포, 손실 하나로 함께 학습 | "먼저 정하고 그에 따라 다른 출력으로" | 모드를 사건마다 새로 고름(이어짐 없음), 두 모드 다 흔함, 라벨·사기 없음 |
| "Rescuing neural spike train models from bad MLE" (NeurIPS 2020, arXiv 2010.12362) | **본문 1–4.1절 직접** | 한 걸음 우도로 맞춘 이진 사건 자기회귀 모형이 자유 생성에서 발산(자기 흥분 폭주) → 자유 생성 표본과 자료의 차이(MMD)를 우도와 함께 최소화. 자유 생성 때와 정답을 넣었을 때의 모형 내부 값을 맞추는 변형도 제안 | 진단(한 걸음 손실은 같은데 자유 생성에서 무너진다)과 처방(자유 생성 표본에 맞춰 학습)이 우리 M1의 실패와 그 대책 그대로다. 2026-11-26의 위임 보고를 원문으로 확인했다 | 신경 발화 자료의 선형 모형, 표·거래 아님, 드문 라벨의 과제 효용 평가 없음 |
| "From Prediction to Decision: Decision-Focused Fine-Tuning of Autoregressive Tabular Transformers for Cost-Sensitive Financial Events" (arXiv 2611.34858, 2026-11-25, 미심사) | **초록·서론·관련 연구·방법·생성 충실도 절 직접** | IBM 카드 자료, 한 줄씩 만드는 표 트랜스포머(STEP). 탐지 결정용 미세 조정이 주제. 부수 실험으로 5건을 보고 5건을 이어 만들어 사기 비율을 잼 | **같은 자료·같은 계열 모형에서 우리 관찰을 독립적으로 재현**: 보통 학습은 사기를 덜 만든다(실제의 0.64배). 클래스 가중·focal·과표집은 사기를 9–136배 과다 생성한다 | 생성 부품 제안이 아니다. 5건짜리 이어 쓰기, 사기 비율만 봄. 이어짐·합성 학습 탐지 효용 없음 |
| "HoTPP Benchmark: Are We Good at the Long Horizon Events Forecasting?" (arXiv 2406.14341) | 초록·해당 대목 | 사건열을 길게 이어 만들면 대부분의 모형이 흔한 라벨만 내놓는다 | "길게 자유 생성하면 드문 라벨이 사라진다"의 근거 | 예측 벤치마크. 처방 없음 |
| "Addressing Mark Imbalance in Integration-free Neural Marked Temporal Point Processes" (NeurIPS 2025, arXiv 2510.20414) | 초록·서론 | 드문 표시를 위해 **표시를 먼저, 시간을 나중에** 예측 + 문턱값 학습 | "드문 것을 먼저 정한다"는 순서 | 다음 사건 예측용. 생성·이어짐·효용 없음 |
| "Synthesize high-dimensional longitudinal electronic health records via hierarchical autoregressive language model" (HALO, arXiv 2304.02169) | 라벨 대목만 | 환자별 방문열 생성 | — | 라벨이 환자 단위의 고정 값이다(사건마다 바뀌는 상태 아님). 해당 없음 |

## 3. 대조 (AGENTS.md의 네 항목)

- **가장 가까운 선행 방법**
  - 부품의 모양: 위 KDD 2025 논문(먼저 고르는 학습되는 층 + 갈린 출력).
  - 이어짐을 모델 안에서 학습: 위 NeurIPS 2021 논문과 ICLR 2017 논문(구간 길이 변수).
  - 자유 생성에서 안 무너지게 학습: 위 NeurIPS 2020 논문.
- **정확한 겹침**: 세 조각 모두 기제로서는 이미 있다. "상태를 먼저 정한다", "이어지는 길이를 학습한다", "자유 생성 표본에 맞춰 학습한다" 어느 것도 새 기제라고 쓸 수 없다.
- **읽은 범위에서 찾지 못한 것** (없다고 단정하지 않는다)
  - 관측된 드문 라벨 상태(사기)의 시작·지속·끝을 순차 표·거래 생성기 안에서 학습한 부품.
  - 그 상태가 출력층을 가르는 것까지 묶은 생성기.
  - 이를 "합성으로 학습해 떼어 둔 고객의 실제 사기를 탐지"로 평가한 것.
  - 이 셋은 2026-11-09, 11-26의 결론과 같다. 이번에 새로 뒤집힌 것은 없다.
- **남은 문제의 증거**: 우리 측정(원형 두 뼈대의 반대 방향 오류, 표준 처방 다섯의 실패)에 더해, 위 2611.34858이 같은 자료에서 독립적으로 같은 현상(보통 학습은 덜 만들고, 표준 처방은 과다 생성)을 보고한다.
- **가르는 실험** (제안이다. 등록·실행은 하지 않았다)
  1. 모델 안의 학습되는 상태 부품 대 모델 밖의 확률표(지금의 것). 같은 뼈대, 같은 seed 규칙.
  2. 이어짐 없이 사건마다 고르는 층(KDD 2025 논문 방식) 대 이어짐을 가진 부품.
  3. 보통 우도로만 학습 대 자유 생성에 맞춘 학습 — M1의 표류가 재현되고 고쳐지는지.
  4. 두 뼈대 모두, 표준 처방 다섯과 함께.

## 4. 설계 전에 걸리는 우리 쪽 결과 두 가지

1. **상태 과정을 더 정교하게 해도 탐지 효용은 오르지 않았다.** 2026-11-11의 `ibm_episode_state_v1`(지속·종료를 넣은 준마르코프 표)은 충실도는 고쳤으나 효용은 .464로 채택 모델(.491)보다 높지 않았다. 2026-11-09의 M1(학습 분류기)도 효용이 같았다(.132 대 .142, .455 대 .448). 즉 상태 부분을 모델 안으로 옮기는 것만으로는 "넣었더니 더 좋아진다"가 나오지 않을 수 있다.
2. **구간 길이를 시작할 때 한 번 정하는 형태는 보통 우도로도 자유 생성에서 안정일 수 있다**(2026-11-26 3차 기록의 주의). 그러면 "학습 방법" 쪽은 따로 필요 없고, 부품은 위 NeurIPS 2021 논문의 기제를 관측 라벨에 쓴 것이 된다.

따라서 설계보다 먼저 볼 것: 모델 안의 학습되는 부품이 확률표보다 **구조상 더 할 수 있는 일**이 자료에 있는가. 후보는 "어느 고객에게, 어떤 맥락에서 사기가 시작되는가"이다 — 확률표는 고객·맥락을 보지 못한다. 2026-11-11에 "사기 진입은 사건당이 아니라 고객당"임을 쟀고, Sparkov에서는 고객 간 배분이 미달이었다. 학습 자료에서 고객 정보·직전 맥락이 사기 시작을 우연보다 잘 맞히는지를 CPU로 재면 이 자리가 있는지 없는지가 갈린다(미등록, 미실행).

## 5. 확인하지 못한 것

- "Recurrent Hidden Semi-Markov Model"은 이번에도 원문을 직접 읽지 않았다.
- 2611.34858은 표 5의 뒤쪽 행과 부록을 읽지 않았다. HoTPP, 2510.20414, HALO는 해당 대목만 읽었다.
- 건강 기록·통신 흐름·이상 구간 생성 쪽은 검색 요약 수준이다. 특허·산업체 시스템은 보지 않았다.

## 출처

- Ansari et al., Deep Explicit Duration Switching Models for Time Series — https://arxiv.org/abs/2110.13878
- Dai et al., Recurrent Hidden Semi-Markov Model (ICLR 2017) — https://hanjun-dai.github.io/pdf/DaiDaiZhaetal17.pdf
- Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus — https://arxiv.org/abs/2409.13790
- Arribas, Zhao, Park, Rescuing neural spike train models from bad MLE — https://arxiv.org/abs/2010.12362
- Golgoon et al., From Prediction to Decision: Decision-Focused Fine-Tuning of Autoregressive Tabular Transformers for Cost-Sensitive Financial Events — https://arxiv.org/abs/2611.34858
- HoTPP Benchmark: Are We Good at the Long Horizon Events Forecasting? — https://arxiv.org/abs/2406.14341
- Addressing Mark Imbalance in Integration-free Neural Marked Temporal Point Processes — https://arxiv.org/abs/2510.20414
- Theodorou et al., HALO — https://arxiv.org/abs/2304.02169
