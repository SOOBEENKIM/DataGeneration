# "유지되는 탐색 구간 상태"의 선행 대조 (2026-12-01)

사용자 지시(2026-12-01): "ㅇㅇ 해" — 선행 연구 대조를 끝낸다. **문헌 작업만이다. 모델·등록 조건·실행은 바꾸지 않았고, 새로움 주장도 없다.**

## 0. 대조하는 후보

- 자료 쪽 발견(세 측정, [결과](../../study1_state_first/new_merchant_share_v1/RESULTS.md)): 실제 카드 거래에서는 처음 가는 가맹점이 몰려 나오고, 탐지가 쓰는 순서 정보의 대부분이 그 배열에 있으며, 두 생성 모델의 합성 자료에는 그 몰림이 없다.
- 후보 부품: 고객의 "지금 시기"를 나타내는 상태를 줄의 내용보다 먼저 정하고, 여러 줄에 걸쳐 유지하며, 그 상태가 새 가맹점 여부·가맹점·업종 등의 출력을 가른다.
  - (가) 관측되는 대리 상태: 가맹점 지역으로 본 "평소 지역 안/밖" — 2026-11-30의 [후보 P](IDEA_SEARCH_20261130.md)(문헌 조사에서 나온 것).
  - (나) 관측되지 않는 상태를 자료에서 학습 — 2026-11-30에 내가 말한 넓힌 형태(내 생각, 그때는 선행 미확인).
- 이전 대조에서 이미 확인한 것은 다시 찾지 않았다: [PRIOR_INMODEL_STATE.md](PRIOR_INMODEL_STATE.md)(구간 길이를 학습하는 모형, 사건마다 고르는 층), [IDEA_SEARCH_20261130.md](IDEA_SEARCH_20261130.md)(위치 상태, 규칙 기반 모의기), [ibm_design_v3](../ibm_design_v3/PRIOR_WORK.md)(탐색/복귀 게이트).

## 1. 방법

- 검색 18회(extended 14, standard 4): 새것의 몰림(카드·소비·이동), 유지되는 탐색 상태를 가진 이동 생성 모형, 구간 단위 잠재 상태를 가진 순차 생성 모형, 잠재 국면을 가진 거래 생성기, 여행·구간 단위 이동 생성기, 구간 잠재 변수를 먼저 만드는 표 시계열 생성기, 카드 자료의 지역 밖 소비, 합성 학습 탐지기와 새 가맹점, 추천의 탐색 국면, 마케팅의 다양성 추구 상태.
- 직접 읽은 범위는 아래 표에 논문별로 적었다. 검색 요약만 본 것은 근거로 쓰지 않고 5절에 적었다.

## 2. 확인한 논문

| 논문 | 읽은 범위 | 무엇을 하나 | 후보와 겹치는 것 | 다른 것 |
|---|---|---|---|---|
| "The dynamics of correlated novelties" (arXiv 1310.1953; Scientific Reports 2014) | 초록 | "새것 하나가 다음 새것을 부른다"를 모형(Polya 항아리의 일반화)으로 만들고 위키백과 편집·태그·글의 단어·새 노래 듣기 네 자료에서 확인 | **자료의 성질**: 새것은 고르게 나오지 않고 몰려 나온다 | 카드 거래·가맹점 아님. 생성 신경망 아님. 과제 평가 없음 |
| "Switching exploration modes in human mobility" (arXiv 2503.10969; J. R. Soc. Interface 2025) | 초록, 본문의 해당 대목 | 휴대전화 궤적에서 이동이 "모듈 안"과 "모듈 사이"로 나뉘고 두 방식의 탐색 성향이 다름을 보이고, 탐색/복귀 모형에 방식 전환을 넣음 | **성질 + 기제**: 지금 있는 모듈이 유지되는 상태 구실을 하고, 새 모듈로 가면 그 안에서 새 장소가 이어진다 | 규칙·모수 모형(학습형 생성기 아님). 이동 자료. 거래·사기·합성 학습 평가 없음 |
| "The Scales of Human Mobility" (Nature 2020; arXiv 2109.07381) | 모형 설명 대목(ar5iv) | 개인의 공간을 겹겹의 그릇(동네·도시·…)으로 보고, 이동 확률을 "어느 수준에서 벗어나는가 × 목적지"로 나눔. 그릇 안에 머무는 시간이 수준마다 다름 | 유지되는 장소 상태 + 수준별로 갈린 선택 | 위와 같음 |
| "ScaleTraj: Scale-Decomposed Human Trajectory Generation" (arXiv 2611.04097, 2026-11-03, 심사 여부 미확인) | 초록, 관련 연구·방법 대목 | 한 걸음씩 만드는 트랜스포머. 이동 거리 수준을 먼저 고르는 층 + 그 수준에 맞춘 목적지 층. 위 그릇 이론에서 출발 | **부품의 모양**: 자료의 성질 → 먼저 고르는 층 → 갈린 출력 | 걸음마다 새로 고른다(유지되는 상태 없음). 이동 자료. 거래·사기 없음 |
| "Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus" (KDD 2025) | 본문 전체(2026-11-29) | 사건마다 가던 곳/새 곳을 먼저 고르고 다른 출력으로 보냄 | 위와 같음 | 사건마다 새로 고른다 |
| "Variational Temporal Abstraction" (NeurIPS 2019, arXiv 1910.00775) | 초록 | 순차 자료의 구간 구조를 추론하고 상태 전이를 구간 단위로 하는 계층 상태 공간 모형 | **유지 기제**: 구간 동안 유지되는 잠재 상태를 학습 | 영상·강화학습용. 표·거래 아님 |
| "Hierarchical Multiscale Recurrent Neural Networks" (ICLR 2017, arXiv 1609.01704) | 초록 | 경계 정보를 주지 않아도 순차 자료의 계층 구조를 찾는 RNN | 느리게 바뀌는 윗층 상태를 학습 | 글자 단위 언어 모형·필기. 생성 과제 효용 없음 |
| "Personalizing Session-based Recommendations with Hierarchical Recurrent Neural Networks" (RecSys 2017, arXiv 1706.04148) | 초록 | 세션을 넘어 이어지는 사용자 수준 은닉 상태 | 여러 사건에 걸쳐 유지되는 윗층 상태 | 추천(다음 항목 예측). 생성 아님 |
| "Posterior Regimes and Latent Deception: Variational Bayesian Inference in Hidden Markov Models for Sequential Fraud Detection in Financial Transactions" (arXiv 2609.34031, 2026-09-27, 미심사) | 초록 | 고객의 거래 이력을 몇 개의 숨은 국면을 지나는 길로 봄. 그중 하나가 사기와 겹침 | 고객 안의 유지되는 숨은 상태를 카드 거래에 씀 | **탐지용**(생성기 아님). IEEE-CIS. 새 가맹점·몰림 없음 |
| "Toward Structured Financial Foundation Models" (arXiv 2610.26516, 2026-10-19) | 초록 | 금융 모형이 "여러 수준에서 유지되는 상태"와 국면 변화를 다뤄야 한다는 연구 의제 | 문제 제기가 같다 | 부품·실험이 없는 의제 글 |
| "PALATE: Pretrained Autoregressive LATent Embeddings" (arXiv 2610.39090; GRAIL @ CIKM 2026) | 초록 | 소비자의 가게 이용열을 GPT식으로 학습. 처음 가는 가게에 손실 가중을 더 줌 | "처음 가는 곳"을 따로 다룸 | 순위용 임베딩(생성 아님). 손실 가중이지 부품 아님 |
| "Synthesizing Credit Card Transactions" (arXiv 1910.03033) | 본문 전체(2026-11-30) | 규칙으로 만든 모의기. 집/여행 상태 기계 | 카드 거래에서의 유지되는 위치 상태 | 규칙 기반. IBM 자료가 이 모의기로 만들어졌다 |
| "Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: A Benchmark on Temporal, Velocity, and Multi-Account Signals" (arXiv 2604.13125) | 해당 문장(2026-11-26) | 표 생성기가 개체 안의 몰림 구조를 못 지킨다고 보고. "행을 넘어 개체 수준 상태를 유지하는 구조가 필요하다" | 문제 제기 | 사기의 속도 무늬에 관한 것. 처방 없음. 한 줄씩 독립으로 만드는 생성기 |

## 3. 대조 (AGENTS.md의 네 항목)

- **가장 가까운 선행 방법**
  - 자료의 성질: "The dynamics of correlated novelties"(새것의 몰림, 다른 분야), "Switching exploration modes in human mobility"와 "The Scales of Human Mobility"(이동에서 장소 묶음이 유지된다).
  - 부품의 모양(학습형 생성기 안): "ScaleTraj: Scale-Decomposed Human Trajectory Generation"과 "Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus" — 둘 다 걸음마다 고른다.
  - 유지 기제: "Variational Temporal Abstraction", "Hierarchical Multiscale Recurrent Neural Networks", "Deep Explicit Duration Switching Models for Time Series".
  - 카드 거래: 규칙 모의기("Synthesizing Credit Card Transactions", Sparkov), 탐지용 숨은 국면(2609.34031).
- **정확한 겹침**
  - "먼저 정하고 유지되는 상태가 출력을 가른다"는 **기제로서 이미 있다.** 이 저장소의 "사기 상태 먼저"와도 같은 틀이다. 새 기제라고 쓸 수 없다.
  - "새것은 몰려 나온다"는 성질도 **다른 분야에서는 알려져 있다.**
  - 이동 생성기에서는 "지금 어디에 있는가"가 출력 그 자체라서 유지가 저절로 된다. 카드 거래 생성기에서는 가맹점이 이름표 하나로만 나오고 위치 열이 없다 — 후보가 겨냥하는 빈자리는 여기다.
- **읽은 범위에서 찾지 못한 것** (없다고 단정하지 않는다)
  1. 카드 거래에서 처음 가는 가맹점이 몰려 나온다는 것을 잰 연구.
  2. 그 몰림이 탐지에 쓰이는 순서 정보의 주된 몫이고 생성기의 합성 자료에는 없다는 측정.
  3. 학습형 순차 거래·표 생성기 안의 유지되는 탐색(또는 위치) 상태.
  4. 그것을 합성으로 학습한 사기 탐지로 평가한 것.
- **남은 문제의 증거**: structure_damage_v1, clustering_check_v1, new_merchant_share_v1(모두 train 고객, 등록 후 실행).
- **가르는 실험** (제안이다. 등록·실행은 하지 않았다)
  1. **열만 추가** 대 상태 부품: 가맹점 지역 열을 생성 열에 넣기만 한 모델과 비교한다. 이것만으로 몰림이 살아나면 후보는 부품이 아니라 전처리 선택이다(시각 후보와 같은 약점).
  2. 걸음마다 고르는 층("Revisiting Synthetic Human Trajectories…", ScaleTraj 방식) 대 유지되는 상태.
  3. 관측되는 대리 상태(가) 대 학습되는 상태(나).
  4. 두 뼈대 모두, 등록 탐지기와 몰림 통계를 함께 본다. 등록 탐지기는 새 가맹점 표시를 이미 보므로 평가를 바꾸지 않아도 효과가 수치에 나올 수 있다.
  - 그 전에(CPU): 몰림이 평소 지역 밖의 기간과 겹치는지. 겹치지 않으면 (가)는 내리고 (나)만 남는다.

## 4. 판단 (작성자)

- 후보는 (가)·(나) 어느 쪽도 **새 기제가 아니다.** "새 아이디어"라고 부를 수 있는 것은 부품의 원리가 아니라, 이 연구가 직접 잰 성질과 그것을 겨냥한 묶음이다.
- 읽은 범위에서 이 연구에만 있는 것은 3절의 네 가지다. 그중 1·2는 이미 잰 것이고 3·4는 아직 하지 않았다.
- 걸리는 점
  1. IBM 자료에서 여행은 모의기의 규칙이다. 몰림이 그 규칙의 흔적일 수 있다. 실제 카드 자료에서 잰 근거를 찾지 못했다.
  2. 같은 자리(정상 거래의 새 가맹점)를 겨냥한 고침 세 번이 +.01–.04였다.
  3. "열만 추가"로 충분할 수 있다(위 실험 1).
  4. 합성–실제 격차(.141)가 이 몰림 때문이라는 것은 아직 재지 않았다.

## 5. 확인하지 못한 것

- 초록만 읽은 것: "Variational Temporal Abstraction", "Hierarchical Multiscale Recurrent Neural Networks", "Personalizing Session-based Recommendations with Hierarchical Recurrent Neural Networks", 2609.34031, 2610.26516, PALATE, "The dynamics of correlated novelties". 본문은 읽지 않았다.
- ScaleTraj의 심사 여부와 실험 절.
- 검색 요약만 본 것(근거로 쓰지 않음): 카드 자료에서 여행을 뽑아낸 석사 논문("Analysis of out-of-town expenditures and tourist trips using credit card transaction data"), 마케팅의 다양성 추구 은닉 마르코프 모형들, "A Deep Markov Model for Clickstream Analytics in Online Shopping", 새 장소 발견 간격이 로그정규라는 이동 연구.
- "Recurrent Hidden Semi-Markov Model"은 여전히 원문을 직접 읽지 않았다.
- 특허·산업체 시스템, 영어가 아닌 문헌은 보지 않았다.

## 출처

- Tria, Loreto, Servedio, Strogatz, The dynamics of correlated novelties — https://arxiv.org/abs/1310.1953
- Zhong, Dong, Wang, Song, Gao, Switching exploration modes in human mobility — https://arxiv.org/abs/2503.10969
- Alessandretti, Aslak, Lehmann, The Scales of Human Mobility — https://arxiv.org/abs/2109.07381
- Zeng, Zhao, Yan, Liu, ScaleTraj: Scale-Decomposed Human Trajectory Generation — https://arxiv.org/abs/2611.04097
- Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus — https://arxiv.org/abs/2409.13790
- Kim, Ahn, Bengio, Variational Temporal Abstraction — https://arxiv.org/abs/1910.00775
- Chung, Ahn, Bengio, Hierarchical Multiscale Recurrent Neural Networks — https://arxiv.org/abs/1609.01704
- Quadrana et al., Personalizing Session-based Recommendations with Hierarchical Recurrent Neural Networks — https://arxiv.org/abs/1706.04148
- Obukofe, O'Hare, Dike, Posterior Regimes and Latent Deception: Variational Bayesian Inference in Hidden Markov Models for Sequential Fraud Detection in Financial Transactions — https://arxiv.org/abs/2609.34031
- Raman et al., Toward Structured Financial Foundation Models — https://arxiv.org/abs/2610.26516
- Zhao et al., PALATE: Pretrained Autoregressive LATent Embeddings — https://arxiv.org/abs/2610.39090
- Altman, Synthesizing Credit Card Transactions — https://arxiv.org/abs/1910.03033
- Sajja, Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: A Benchmark on Temporal, Velocity, and Multi-Account Signals — https://arxiv.org/abs/2604.13125
