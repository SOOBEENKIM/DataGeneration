# Reference 논문 리뷰 — 무엇을 가져와서, 무엇을 바꿔, 어떻게 자기 주장을 세웠나

2026-11-29 작성. 17편 모두 본문 전체(부록·참고문헌 목록 포함)를 읽고 정리했다. 논문마다 같은 순서로 적는다: 문제의식 → 가져온 것 → 바꾼 것 → 자기 주장을 세우는 방식 → 기여가 들어간 자리 → 실험·결과 → 약점 → 사기 관련 → 내 연구와의 관계.

- "가져온 것"의 논문 제목은 각 논문의 참고문헌 목록에 인쇄된 그대로다.
- 수치는 본문의 표에서 옮겼다. 그림으로만 있는 수치는 적지 않았다.
- URL 가운데 (추가)라고 적은 것은 task/motivation 페이지에 없어서 arXiv 번호·DOI로 넣은 것이다.

## 한눈에 보기

| 논문 | 실린 곳 | 뼈대로 가져온 것 | 자기가 바꾼 한 군데 | 부품을 뺀 실험 | 내 연구와의 관계 |
|---|---|---|---|---|---|
| Modeling Tabular Data using Conditional GAN | NeurIPS 2019 | GAN (WGAN-GP, PacGAN) | 숫자 열 표현 + 드문 범주용 조건 입력과 학습 방식 | 있음 | 드문 값을 살리는 방법의 선례, 비교 대상 |
| Tabular Transformers for Modeling Multivariate Time Series | ICASSP 2021 | BERT, GPT | BERT 앞에 칸 단위 층 + IBM 데이터 공개 | 없음 | 내 데이터의 출처 |
| REaLTabFormer | arXiv (미심사) | GPT-2 | 고객별 모델을 "고객 정보 → 거래열" 한 모델로 | 없음 | 둘째 뼈대 |
| TabularARGN | arXiv (미심사) | NADE, LSTM | 모든 열을 범주로 바꾼 조합 + 공개 구현 | 없음 | 첫째 뼈대 |
| Diffusion Transformers for Tabular Data Time Series Generation | ICLR 2025 | Latent Diffusion, DiT, TabSyn | 거래 한 건만 압축 + 숫자 표현 + 길이까지 생성 | 있음 | "특성 → 부품 → 뺀 실험"의 본보기 |
| TimeAutoDiff | TMLR (심사 표기) | Latent Diffusion, AutoDiff, TabSyn | 오토인코더를 시간용으로 바꾸고 네 과제를 한 모델로 | 있음 | 비교 대상 |
| Revisiting Synthetic Human Trajectories: … | KDD 2025 | 시간 모델 (Shchur 2019) | 통계 규칙이던 "새 곳/가던 곳"을 학습되는 부품으로 | 있음 | 가장 가까운 본보기이자 겹치는 선행 |
| Generating realistic synthetic tabular data with integrated LLM and diffusion models | Neurocomputing 2025 | GReaT, MDLM | "값만 가린다"는 규칙 하나 | 없음 | 거의 없음 |
| Improve Fidelity and Utility of Synthetic Credit Card Transaction Time Series … | arXiv (미심사) | CPAR | 전처리 다섯 가지 (모델은 그대로) | 단계 비교만 | 같은 데이터·과제의 선행 (약함) |
| Seq2Synth | CIKM 2026 | SDMetrics, SyntheRela, TabDiT의 지표 | 계산 단위를 시간 구간·궤적으로 + 새 지표 7개 | 해당 없음 | "정적 점수로는 시간 구조를 모른다"의 근거 |
| Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: … | arXiv (미심사) | 탐지용 행동 신호, 기존 평가 틀 | 평가에 "행동 패턴" 층 추가 | 해당 없음 | "행 단위 생성으로는 안 된다"의 근거 |
| The Importance of Future Information in Credit Card Fraud Detection | AISTATS 2022 | 2018년 논문의 LSTM 틀, Bi-LSTM | 입력에 "뒤 거래"를 넣음 | 구성 비교 | 사기 특성의 실제 근거 |
| Sequence classification for credit-card fraud detection | ESWA 2018 | LSTM, 집계 특징 | 구조 변경 없음 (실제 데이터 비교) | 조합 비교 | 사기 특성의 실제 근거 |
| An Adversary Model of Fraudsters' Behavior … | IEEE Access 2023 | TimeGAN, Random Forest | 입력을 "한 카드의 사기만 이은 열"로 | 없음 | 아이디어가 가까운 선행 |
| Towards automated feature engineering … multi-perspective HMMs | FGCS 2020 | HMM, 집계 특징 | HMM 1개를 8개로, 가능도를 특징으로 | 없음 | 사기 특성의 실제 근거 |
| CARTA | ICAIF 2026 | Perceiver, VAE, 임베딩 표 | 조합 (저자 스스로 그렇게 씀) | 있음 (효과 불분명) | 가맹점 열 처리 참고 |
| Diffusion Models in Finance: A Survey | arXiv (미심사) | — | 금융 확산 논문을 데이터 종류별로 묶음 | 해당 없음 | 표를 행 단위로만 다룬다는 점 확인 |

## 논문끼리 이어지는 줄기

- **IBM 데이터 논문 (ICASSP 2021)** → REaLTabFormer(열별 어휘, "한 줄씩 생성" 발상을 가져오고 "고객마다 모델"을 비판), TabDiT(계층 구조를 대조군으로), TimeAutoDiff(카드 데이터), CARTA(데이터), CPAR 전처리 논문(금액 구간화 방법 하나)
- **GReaT** ("행을 문장으로") → REaLTabFormer(전처리를 줄인다는 생각), Neurocomputing 논문(틀 전체)
- **TabSyn** ("표를 압축한 뒤 확산") → TabDiT(인코더 구조), TimeAutoDiff(틀과 학습 일정)
- **REaLTabFormer** → TabDiT(고객 정보 조건 설정, 평가 과제, 일부 수치를 그대로 가져옴), TabularARGN·Seq2Synth(비교 대상)
- **TabDiT** → Seq2Synth(지표 둘과 데이터 셋, 생성 표본까지 가져옴)
- **ESWA 2018** → AISTATS 2022(실험 틀 전체를 물려받음), FGCS 2020(같은 데이터, 결과를 대비)
- **FGCS 2020** → IEEE Access 2023(가까운 선행으로 인용)
- **CTGAN** → 거의 모든 생성 논문의 비교 대상
- 생성 쪽 논문은 사기 특성을 보고한 네 편을 인용하지 않는다. 두 분야를 잇는 논문은 사기 패턴 벤치마크 한 편뿐이고, 그것도 탐지 쪽의 다른 논문(Bahnsen 2016, Dal Pozzolo 2014)을 인용한다.

## 이 논문들이 자기 연구를 만드는 방식

1. **뼈대는 그대로 가져온다.** GAN, BERT, GPT-2, DiT, 시간 모델, LSTM을 구조 변경 없이 쓴다.
2. **자기 것은 좁은 한 군데다.**
   - 입력·출력 표현을 바꾼다: CTGAN(봉우리별 숫자 표현), TabDiT(자릿수 크기 + 4자리), REaLTabFormer(자릿수 글자)
   - 생성 중간에 "먼저 정하는 것"을 넣는다: 이동 경로 논문(새 곳/가던 곳), TabDiT(길이)
   - 조건 입력을 더한다: CTGAN(드문 범주 조건), 이동 경로 논문(시각, 개인 선호)
   - 학습 절차를 바꾼다: CTGAN(드문 범주를 일부러 자주 뽑기), REaLTabFormer(정답 가리기), Neurocomputing 논문(값만 가리기)
   - 입력 범위를 바꾼다: AISTATS 2022(뒤 거래 포함), IEEE Access 2023(사기만 이은 열)
3. **주장은 네 단계로 세운다.** 선행의 빈틈을 한 문장으로 지목 → 데이터의 특성과 부품을 하나씩 대응 → 부품을 뺀 표 → 여러 데이터·여러 비교 모델. "처음"이라는 주장은 절반 정도만 한다.
4. **부품을 뺀 실험이 없는 논문은 전부 미심사이거나 결과가 약하다.**
5. **통계 규칙을 학습되는 부품으로 바꾼 사례가 이동 경로 논문이다.** 옛 모형에서는 "새 곳/가던 곳"을 고정 확률로 정했는데, 이것을 모델 안의 층으로 바꿔 함께 학습했다. 내 연구의 "확률표로 사기 여부를 먼저 정한다"는 그 옛 모형 단계에 해당한다. (이 문단은 읽은 사람의 해석이다.)

---

## A. 생성 모델

### Modeling Tabular Data using Conditional GAN (NeurIPS 2019)

https://arxiv.org/abs/1907.00503 · 참고문헌 29편

- **문제의식**: 표의 한 행을 만드는 GAN들(MedGAN, VeeGAN, TableGAN)이 옛 통계 방법(Bayesian network)보다도 못하다. 원인은 숫자 열에 봉우리가 여럿이고, 범주 열이 심하게 치우쳐 있어서다(범주 열 1,048개 중 636개에서 한 값이 90% 넘음).
- **가져온 것**
  - 모델: GAN("Generative adversarial nets."), "Improved training of wasserstein gans."의 손실, "Pacgan: The power of two samples in generative adversarial networks."
  - 전처리 재료: Bishop의 "Pattern recognition and machine learning."에 있는 봉우리 수 추정 방법
  - 문제의 근거: "Veegan: Reducing mode collapse in gans using implicit variational learning."(GAN이 봉우리를 놓친다는 관찰)
  - 비교 대상: CLBN, PrivBN, MedGAN, VeeGAN, TableGAN — 모두 저자가 직접 구현
- **바꾼 것**
  - 숫자 값 하나를 "어느 봉우리인지 + 그 봉우리 안에서의 위치"로 표현(선행은 최솟값·최댓값으로 누르는 방식)
  - 생성기 입력에 "이 범주 값을 만들어라"는 조건을 넣고, 그 조건을 지키도록 손실 항을 더함
  - 학습할 때 드문 범주를 일부러 자주 뽑음. 이 둘은 인용 없이 저자가 만든 것이다
- **자기 주장을 세우는 방식**: "처음"이라는 주장은 없다. 특성과 부품의 대응을 한 문단으로 적고, 직접 만든 벤치마크(데이터 15개, 방법 7개)와 부품을 뺀 표로 받친다.
- **기여가 들어간 자리**: 입력·출력 표현, 생성기 입력, 손실, 학습 표본 뽑기. 모델 안과 학습 절차다.
- **데이터 형태**: 행이 서로 독립인 일반 표.
- **실험·결과**: 합성으로 학습해 실제로 시험한 F1 평균이 CTGAN 0.469, 실제 데이터 0.743. 부품을 빼면 숫자 표현 −25.7%, 자주 뽑기 −17.8%, 조건 입력까지 −36.5%.
- **약점**: 함께 만든 TVAE가 평균은 더 높다(0.519). 한 부품(PacGAN)은 빼는 쪽이 더 좋은데 넣었다. 반복·분산이 없다.
- **사기 관련**: Kaggle 카드 사기 데이터(행 단위)에서 F1 0.672(실제 0.720). 자주 뽑기를 빼면 0이 된다.
- **내 연구와의 관계**: 드문 값을 "조건으로 넣고 학습 때 자주 뽑는다"로 살린 선례다. 비교 대상(행 단위 기준선)으로 쓴다.

### Tabular Transformers for Modeling Multivariate Time Series (ICASSP 2021)

https://arxiv.org/abs/2011.01843 · 참고문헌 22편

- **문제의식**: 행이 독립인 표는 연구가 많지만, 시간 순서가 있는 표는 적다.
- **가져온 것**
  - 모델: BERT("Bert: Pre-training of deep bidirectional transformers for language understanding")와 GPT("Language models are unsupervised multitask learners")
  - 2단 구조: 글에서 이미 쓰던 방식("Hierarchical transformers for long document classification", "HIBERT: …")
  - 데이터 만드는 방식: "Synthesizing credit card transactions"(저자 Altman이 이 논문의 공저자)
- **바꾼 것**
  - BERT 앞에 "거래 한 건의 칸들을 묶는 층"을 붙이고, 가리는 단위를 단어에서 칸으로 바꿈
  - 숫자를 구간으로 나누고 칸마다 어휘를 따로 둠
  - 생성 쪽(TabGPT)은 GPT 구조 그대로, 입력만 거래열로 바꿈
- **자기 주장을 세우는 방식**: "transformer로 순서 있는 표를 다룬 첫 연구"라고 쓴다. 데이터 공개를 기여로 든다. 부품을 뺀 실험은 없다.
- **기여가 들어간 자리**: 모델 안(칸 단위 층), 전처리, 데이터.
- **데이터 형태**: 고객별 거래열.
- **실험·결과**: 사기 탐지 F1이 0.83 → 0.86(거래 10건 묶음 단위). 생성은 고객 2명에게 각각 따로 모델을 학습해 비슷한 정도만 쟀다.
- **약점**: 2단 구조를 뺀 비교가 없다. 생성 쪽 비교 모델이 없다. 생성한 데이터로 사기 탐지를 해 보지 않았다. 논문은 고객 20,000명이라고 쓰는데 공개 파일은 2,000명이다.
- **사기 관련**: 탐지만 한다. 생성 쪽 사기 평가는 없다.
- **내 연구와의 관계**: 내 데이터의 출처다. 생성 쪽은 "고객마다 모델"이라 그대로 쓸 수 없고, 뒤의 REaLTabFormer가 바로 그 점을 비판하며 출발한다.

### REaLTabFormer: Generating Realistic Relational and Tabular Data using Transformers (arXiv 2023, 미심사)

https://arxiv.org/abs/2302.02041 (추가) · 참고문헌 44편

- **문제의식**: "고객 한 줄 + 그 고객의 거래 여러 줄"처럼 이어진 표를 만드는 모델이 드물다. 기존 도구(SDV)는 세밀한 관계를 못 잡고, TabGPT는 고객마다 모델이 필요하다. 생성 모델이 학습 데이터를 베끼는 문제도 있다.
- **가져온 것**
  - 모델: GPT-2 구조 그대로
  - 발상: IBM 데이터 논문의 "한 줄씩 생성"과 열별 어휘, "Language Models are Realistic Tabular Data Generators"(GReaT)의 "전처리를 줄인다"
  - 베끼기 측정: "Data synthesis based on generative adversarial networks."의 가장 가까운 표본까지의 거리
  - 평가: TabDDPM 논문의 데이터 분할과 평가 모델
- **바꾼 것**
  - 고객마다 모델 → 고객 정보를 읽는 GPT-2(고정)와 거래열을 쓰는 디코더를 이은 한 모델
  - 숫자 구간화 → 숫자를 자릿수 글자로 쪼갬
  - 평가용이던 거리 지표를 "너무 가까워지면 학습을 멈추는" 기준으로 씀
  - 정답 칸을 10% 가리고 학습(베끼기 방지)
- **자기 주장을 세우는 방식**: "처음"이라는 주장은 없다. "GPT의 쓰임을 이어진 표로 넓혔다", "조정 없이도 최고 수준", 공개 패키지를 내세운다. 부품을 뺀 실험은 없다.
- **기여가 들어간 자리**: 모델 조립, 전처리, 학습 절차.
- **데이터 형태**: 고객 한 줄에 길이가 다른 거래열.
- **실험·결과**: 진짜와 구분되지 않는 정도(100이 최선)가 거래열에서 52.08 대 SDV 6.53(Rossmann), 30.48 대 0.00(Airbnb).
- **약점**: 이어진 표의 비교 대상이 SDV 하나다. 데이터를 작게 잘랐다(고객당 50건 이하). 심사를 거치지 않았다.
- **사기 관련**: 없음.
- **내 연구와의 관계**: 둘째 뼈대다.

### TabularARGN: A Flexible and Efficient Auto-Regressive Framework for Generating High-Fidelity Synthetic Data (arXiv 2025, 미심사)

https://arxiv.org/abs/2501.12012 (추가) · 참고문헌 70편

- **문제의식**: 표 생성이 언어 모델 쪽으로 쏠렸다. 순서 있는 표용 기존 방법은 범주를 못 다루거나 길이가 고정이다.
- **가져온 것**
  - 뼈대: "Neural autoregressive distribution estimation"(열을 하나씩 조건부로 만드는 구조), "Long short-term memory"
  - 열 순서를 섞어 학습하는 방법: 선행 여섯 편을 한 문장으로 묶어 인용("Xlnet: …", "Composable generative models", "Tabmt: …" 등)
  - 사생활 보호 장치: "Deep learning with differential privacy"
- **바꾼 것**
  - 모든 열을 범주로 바꿈(숫자는 자릿수나 구간으로)
  - 거래열에서는 LSTM이 앞 거래들을 요약하고, 고객 정보와 "같은 거래의 앞선 열 값"을 함께 넣어 다음 열을 만듦
  - 길이는 첫 시점에 정함
  - 이 거래열 부품들에는 선행 인용도 없고 "새롭다"는 주장도 없다
- **자기 주장을 세우는 방식**: 부품이 아니라 묶음을 내세운다. "품질은 최신 수준, 속도는 훨씬 빠름, 기능은 한 묶음, 코드는 공개." 저자 스스로 "기존 부품을 썼다"고 적는다. 부품을 뺀 실험은 없다.
- **기여가 들어간 자리**: 조합과 구현.
- **데이터 형태**: 일반 표와 고객별 거래열 둘 다.
- **실험·결과**: 거래열 데이터 3개(평균 길이 7, 3, 234)에서 정확도 0.88 / 0.79 / 0.99, REaLTabFormer는 0.77 / 0.74 / 0.89. 생성이 수십 배 빠르다.
- **약점**: 합성으로 학습해 실제로 시험하는 평가가 없다. 지표가 흔한 값만 봐서 드문 값은 재지 않는다. 저자 전원이 제품 회사 소속이고 심사를 거치지 않았다.
- **사기 관련**: 없음. 사기·드문 라벨 실험이 없다.
- **내 연구와의 관계**: 첫째 뼈대다. 구조상 한 거래 안에서 먼저 만든 열이 뒤 열의 입력으로 들어가므로, 사기 여부를 먼저 만들면 뒤 열에 영향을 줄 수 있는 구조다. 다만 논문은 이것을 실험하지 않았다.

### Diffusion Transformers for Tabular Data Time Series Generation (ICLR 2025)

https://arxiv.org/abs/2504.07566 · 참고문헌 46편

- **문제의식**: 순서 있는 표 생성은 연구가 적다. 한 줄씩 만드는 모델(TabGPT, REaLTabFormer)은 비슷한 것만 만들고, 행 단위 확산 모델(TabSyn)은 길이가 다른 열을 못 다룬다.
- **가져온 것**
  - 틀: "High-resolution image synthesis with latent diffusion models"(먼저 압축하고 그 위에서 확산), "Scalable diffusion models with transformers"(DiT)
  - 길이 채우기: "FiT: Flexible Vision Transformer for Diffusion Model"
  - 표용 압축기: TabSyn
  - 문제 설정과 평가 과제: REaLTabFormer(일부 비교 수치는 그 논문에서 그대로 옮김)
  - 같은 연구진의 앞선 논문: "One transformer for all time series: Representing and training with time-dependent heterogeneous tabular data"
- **바꾼 것**
  - 압축기가 거래열 전체가 아니라 거래 한 건만 압축하고, 거래 사이의 관계는 확산 모델에 맡김
  - 한 건 안의 칸은 하나씩 순서대로 복원
  - 숫자를 "자릿수 크기 1칸 + 유효 숫자 4칸"으로 표현
  - 채운 부분을 가리지 않고 "끝 표시"까지 생성하게 해서 길이를 정함
- **자기 주장을 세우는 방식**: "조건 없이 생성하는 첫 딥러닝 방법"이라고 쓴다. 특성과 부품을 대응시키고, 부품을 뺀 표를 싣고, 같은 부품으로 만든 한 줄씩 모델과 비교해 확산의 효과를 따로 보인다.
- **기여가 들어간 자리**: 모델 안(새 구조)과 숫자 표현.
- **데이터 형태**: 고객별 거래열. 최대 길이 50–100건.
- **실험·결과**: 진짜/가짜 구분 정확도(50이 최선)가 Age2에서 50.43, 한 줄씩 모델은 67.53. 부품을 빼면 숫자 표현 83.8, 길이 생성 61.0, 칸 순서 복원 62.2.
- **약점**: 길이가 100을 넘지 못한다. 라벨이 없다고 명시한다. 부품을 뺀 실험이 데이터 하나뿐이다. 일부 데이터는 차이가 오차 안이다. 모델 코드는 공개하지 않았다(평가 코드만).
- **사기 관련**: 없음.
- **내 연구와의 관계**: "특성 → 부품 → 뺀 실험"으로 주장을 세우는 본보기다. 길이 한계 때문에 내 데이터(고객당 연 1,100건)에는 그대로 못 쓴다.

### TimeAutoDiff: A Unified Framework for Generation, Imputation, Forecasting, and Time-Varying Metadata Conditioning of Heterogeneous Time Series Tabular Data (TMLR, 심사 표기)

https://arxiv.org/abs/2406.16028 (추가) · 참고문헌 77편

- **문제의식**: 확산 기반 시계열 생성은 숫자만 다룬다. 표용 확산 모델은 행을 독립으로 본다.
- **가져온 것**
  - 틀: Latent Diffusion, "AutoDiff: combining auto-encoder and diffusion model for tabular data synthesizing", TabSyn
  - 부품: "Tabtransformer: …"의 범주 임베딩, "Fast and reliable generation of ehr time series via diffusion models"의 양방향 순환층
  - 발상: BERT의 가리기(네 과제를 하나로), "Time weaver: a conditional time series generation model"(조건 생성 문제)
  - 지표: "Time-series generative adversarial networks"
- **바꾼 것**
  - 행 단위 압축기를 시점별 층 + 순환층으로 바꿔 시간 길이를 유지
  - 잡음을 걷어내는 쪽에 날짜·시각 정보를 넣음
  - 가리개 하나로 생성·빈칸 채우기·예측·조건 생성을 한 모델로
- **자기 주장을 세우는 방식**: "섞인 자료형을 압축 공간에 넣은 첫 시계열 생성"이라고 쓴다. 기능 비교표에서 자기만 모든 칸이 채워진다. 부품을 뺀 표와 넓은 실험(과제 4, 데이터 9, 비교 모델 17)을 든다.
- **기여가 들어간 자리**: 모델 안(새 구조).
- **데이터 형태**: 길이가 고정된 창(48건)을 한 번에 만든다. 시각은 만들지 않고 받는다. 고객 구분이 없다.
- **실험·결과**: IBM 카드 데이터(고객 100명 × 200건)에서 진짜/가짜 구분 점수 0.215(낮을수록 좋음), TimeGAN 0.482, CPAR 0.500.
- **약점**: 길이가 다른 열을 못 다룬다. 부품을 뺀 표에서 압축기·확산 말고는 빼는 쪽이 나은 칸이 여럿이다. 카드 데이터의 예측 점수 0.001은 실제 데이터끼리 잰 값과 같아서 사기 탐지에 쓸모가 있다는 증거가 못 된다.
- **사기 관련**: "Is Fraud?" 열을 예측 점수의 대상으로만 쓴다. 사기 전용 평가는 없다.
- **내 연구와의 관계**: 비교 대상이다. 같은 연구진이 쓴 CPAR 전처리 논문은 인용하지 않는다.

### Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus (KDD 2025)

https://arxiv.org/abs/2409.13790 · 참고문헌 69편

- **문제의식**: 사람의 이동 경로 생성이 요약 통계를 맞추는 데 기댄다. 통계가 같아도 실제 패턴은 다를 수 있다. 시간을 무시하거나 30분·1시간으로 억지로 맞추고, 옛 모형은 단순한 통계 규칙이다.
- **가져온 것**
  - 모델: "Intensity-free learning of temporal point processes."(다음 사건까지의 시간을 만드는 방법)
  - 아이디어: "Modelling the scaling properties of human mobility."(사람은 새 곳을 가거나 가던 곳으로 돌아간다)
  - 조건 입력: 저자들의 앞선 논문에서 주 168시간 표현, "Practical synthetic human trajectories generation based on variational point processes."에서 개인 선호
  - 논점: "Same stats, different graphs: …"(통계만 믿지 말라)
- **바꾼 것**
  - 옛 모형의 통계 규칙을 학습되는 부품 셋으로 바꿈: ① 새 곳/가던 곳을 고르는 층 ② 안 가 본 곳 가운데 고르는 분포 ③ 과거 방문과의 시간 차이로 가던 곳을 고르는 분포
  - 사건 하나를 시각 → 활동 종류 → 새 곳/가던 곳 → 장소 순서로 만들고, 뒤 단계가 앞 단계의 값을 받음
  - 전체를 손실 하나로 함께 학습
- **자기 주장을 세우는 방식**: "처음"이라는 주장은 없다. "사람이 결정하는 과정을 흉내 내므로 통계 맞추기의 함정을 피한다"고 쓴다. 특성과 부품을 대응시키고, 부품을 뺀 실험 4종, 비교 모델 12개, 과제 4개 × 기법 5개 평가를 든다.
- **기여가 들어간 자리**: 모델 안. 함께 학습된다.
- **데이터 형태**: 사람별 방문 기록(시각, 활동 종류, 장소).
- **실험·결과**: 실제 데이터 3개에서 통계 유사도 59–68%, 과제 성능 11–33% 개선. "새 곳/가던 곳" 부품을 빼면 유사도 50.3%, 과제 성능 17.8% 나빠진다.
- **약점**: 과제 평가가 "합성으로 학습해 실제로 시험"이 아니다. 반복·유의성 검정이 없다. 일부 칸은 부품을 뺀 쪽이 더 좋다. "새 곳/가던 곳"의 정답을 학습 때 어떻게 주는지 본문에 명시가 없다(구조상 "다음 장소가 과거에 있는가"가 정답 구실을 한다).
- **사기 관련**: 없음. 드문 상태를 다루지 않는다.
- **내 연구와의 관계**: 가장 가까운 본보기이자 겹치는 선행이다. "먼저 고르고, 고른 것에 따라 다른 출력으로 보낸다"가 내 "사기 여부 먼저 + 사기 전용 출력층"과 모양이 같다. 다른 점은, 이 논문의 선택은 사건마다 새로 하는 것이고 내 사기 상태는 한 번 시작하면 이어진다는 것이다.

### Generating realistic synthetic tabular data with integrated LLM and diffusion models (Neurocomputing 2025)

https://www.sciencedirect.com/science/article/pii/S0925231225020430 · 참고문헌 68편

- **문제의식**: 표 생성 모델이 데이터가 적을 때와 숫자·범주가 섞일 때 약하다.
- **가져온 것**
  - 틀: "Language models are realistic tabular data generators"(GReaT, 행을 문장으로), "Simple and effective masked diffusion language models"(MDLM, 가렸다가 되살리는 확산)
  - 비교 대상: CTGAN, CTGAN+, TabDDPM, GReaT, SMOTE
  - 같은 저자들의 앞선 논문: "LLMOverTab: tabular data augmentation with language model-driven oversampling"
- **바꾼 것**: "열 이름은 두고 값만 가린다"는 규칙 하나.
- **자기 주장을 세우는 방식**: "새 틀"이라고 부르고 데이터 6개에서 앞선다고 쓴다. 핵심인 "값만 가리기"를 뺀 비교가 없다.
- **기여가 들어간 자리**: 학습할 때 무엇을 가릴지 정하는 규칙. 모델 구조는 기존 언어 모델 그대로다.
- **데이터 형태**: 행이 서로 독립인 일반 표.
- **실험·결과**: 실제 표 6개를 100–1,000행으로 줄여 학습. 100행에서는 6개 모두 최고(F1). 500행·1,000행에서는 일부 데이터에서 GReaT나 TabDDPM이 더 높다.
- **약점**: 비교 모델 셋의 점수가 두 데이터에서 소수점 여섯 자리까지 같다(제대로 학습되지 않은 것으로 보인다). 생성 데이터가 학습 데이터와 거리 0인 경우가 있는데 사생활 보호에 맞는다고 결론 낸다.
- **사기 관련**: 쓰임새로 한 번 언급할 뿐이다.
- **내 연구와의 관계**: 거의 없다. 평가 방식이 같다는 점 정도다.

## B. 같은 데이터·같은 과제의 선행

### Improve Fidelity and Utility of Synthetic Credit Card Transaction Time Series from Data-centric Perspective (arXiv 2024, 미심사)

https://arxiv.org/abs/2401.00965 (추가) · 참고문헌 36편

- **문제의식**: 카드 거래는 고객별 거래열이고 간격이 불규칙하다. CPAR로 만들면 품질이 부족하다. 모델을 고치지 않고 전처리로 올리겠다.
- **가져온 것**
  - 모델: "Sequential models in the synthetic data vault"의 CPAR를 그대로
  - 데이터: "Synthesizing credit card transactions"(IBM 데이터와 같은 열 구성. 본문은 IBM이라고 부르지 않는다)
  - 금액 구간화: IBM 데이터 논문에서 이 방법 하나만
  - 과제 설정: 같은 연구진의 "Downstream task-oriented generative model selections on synthetic data training for fraud detection models"
- **바꾼 것**: 전처리 다섯 단계. 날짜·시각 합치기 → 가맹점 이름·도시·주·우편번호를 한 열로 → 범주에 번호 붙이기 → 금액 구간화 → 금액을 표준화한 뒤 세제곱근.
- **자기 주장을 세우는 방식**: "처음"이라는 주장은 없다. 단계를 하나씩 쌓으며 그림이 실제와 가까워진다고 보인다. 수치 지표, 다른 생성 모델, 실제 데이터로 학습한 기준이 없다.
- **기여가 들어간 자리**: 모델 밖(전처리).
- **데이터 형태**: 고객별 거래열. 고객 3명, 7,846건, 사기 33건.
- **실험·결과**: 합성 데이터로 학습한 탐지기가 사기를 놓치는 비율이 LGBM 3.03%. XGBoost는 거의 100%를 놓친다.
- **약점**: 고객이 3명이다. 탐지기를 검증한 데이터가 생성 모델을 학습시킨 바로 그 데이터로 보인다(따로 떼어 둔 시험 데이터가 없다). 사기를 거래열의 어디에 놓는지에 대한 장치가 없다. 심사를 거치지 않았다.
- **사기 관련**: 사기 라벨을 다른 열과 똑같이 한 줄씩 만든다.
- **내 연구와의 관계**: 같은 데이터, 같은 과제의 유일한 선행이다. 다만 규모와 평가가 약해서, 내 과제(여러 고객, 떼어 둔 고객에서 시험)는 사실상 비어 있는 자리다.

## C. 측정·벤치마크

### Seq2Synth: Benchmarking Temporal Fidelity in Synthetic Sequential Tabular Data (CIKM 2026)

https://arxiv.org/abs/2607.15606 · 참고문헌 35편

- **문제의식**: 순서 있는 표의 합성 데이터를 평가할 때 시간 구조를 보지 않는다. 행 단위 평가는 행을 독립으로 보고, 표 사이 관계 평가는 시간 순서를 보지 않는다.
- **가져온 것**
  - 지표: "SDMetrics: the synthetic data metrics library"(11개를 고쳐 쓰고 1개는 그대로), "SyntheRela: a benchmark for synthetic relational database generation"(2개를 고쳐 씀), TabDiT 논문의 지표 둘(그대로)
  - 데이터와 생성 표본: TabDiT 논문에서 데이터 셋과 그 모델이 만든 표본을 그대로
- **바꾼 것**
  - 같은 통계를 "표 전체"가 아니라 시간 구간, 변화량, 궤적 단위로 계산
  - 새 지표 7개: 시각이 중복·역전되지 않는지, 3건 연속을 그대로 베끼지 않았는지 등
  - 데이터 성질에 따라 쓸 지표를 고르는 절차
- **자기 주장을 세우는 방식**: 선행 벤치마크 8개와의 비교표에서 자기만 모든 칸이 채워진다. 새로 만든 것 7개, 고친 것 17개, 그대로 가져온 것 3개라고 숫자로 밝힌다. 순위가 뒤집힌다는 결과를 든다.
- **기여가 들어간 자리**: 평가 방법. 생성 모델 제안은 없다.
- **데이터 형태**: 6개 분야 13개 데이터. 카드 거래·사기 데이터는 없다.
- **실험·결과**
  - 생성 모델 8개 가운데 6개는 한 줄씩 만드는 방식이 아니다. 한 줄씩 만드는 것은 REaLTabFormer와 TabDiT 둘이다.
  - 정적 점수 순위와 시간 점수 순위의 상관이 평균 0.36–0.53에 그친다.
  - 시각이 겹치지 않는 비율(Rossmann): 한 줄씩 아닌 모델 0.59–0.63, REaLTabFormer 0.999, TabDiT 0.978.
  - 반대로 "3건 연속 베끼지 않음" 점수는 REaLTabFormer 0.18, TabDiT 0.27로 가장 나쁘다(다른 모델 0.83–1.00).
- **약점**: "한 줄씩 모델이 시각에 강하다"는 서술은 데이터 하나에 기댄다. 부록의 다른 데이터에서는 REaLTabFormer의 시각 점수가 가장 낮다. TabDiT는 남이 만든 표본을 쓴 것이라 조건이 같지 않다.
- **사기 관련**: 없음.
- **내 연구와의 관계**: "정적 점수로는 시간 구조를 알 수 없다"의 근거다. "한 줄씩 모델도 못 한다"의 근거로 쓰면 과하다.

### Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: A Benchmark on Temporal, Velocity, and Multi-Account Signals (arXiv 2026, DMLR 투고, 채택 표기 없음)

https://arxiv.org/abs/2604.13125 (추가) · 참고문헌 25편

- **문제의식**: 합성 데이터 평가는 분포가 비슷한지와 분류 성능만 본다. 사기 탐지가 실제로 쓰는 신호(짧은 시간에 몰림, 속도 규칙, 기기·IP 공유)는 재지 않는다.
- **가져온 것**
  - 탐지 쪽의 행동 신호: "Feature engineering strategies for credit card fraud detection", "Learned lessons in credit card fraud detection from a practitioner perspective", "xFraud: explainable fraud transaction detection"
  - 평가 틀: "TabDDPM: modelling tabular data with diffusion models", "SynthEval: …"
  - 평가 대상: CTGAN, TVAE, GaussianCopula, TabularARGN(논문이 아니라 플랫폼을 인용)
- **바꾼 것**
  - 탐지에 쓰던 신호를 "합성 데이터가 그 신호를 보존하는지 재는 지표" 4종으로 바꿈
  - 실제 데이터를 반으로 나눈 두 쪽의 차이를 기준으로 "몇 배 나쁜지"로 점수를 냄
- **자기 주장을 세우는 방식**: "여러 생성 모델을 행동 패턴으로 잰 첫 연구"라고 쓴다. 분류 성능은 2위인데 행동 점수는 최악인 사례(CTGAN)를 들어 새 지표가 필요하다고 보인다.
- **기여가 들어간 자리**: 평가 방법. 생성 모델 제안은 없다.
- **데이터 형태**: 행 단위로 생성한 뒤 개체 번호를 나중에 붙였다. TabularARGN도 행 단위 방식으로 돌렸다.
- **실험·결과**: 실제 기준보다 24–39배 나쁘다. 합성으로 학습해 실제로 시험한 AUROC는 CTGAN 0.798, TabularARGN 0.681, 실제 0.903.
- **약점**: 단독 저자, 미심사. 생성 모델 4개, 데이터 2개. 반복이 없다. 본문 안의 설정 서술이 서로 어긋나는 곳이 있다. 스스로 해법이라고 든 "개체 이력에 조건을 건 생성"(CPAR 등)은 시험하지 않았다.
- **사기 관련**: 사기 데이터 2개(IEEE-CIS, Amazon)를 쓴다.
- **내 연구와의 관계**: "행 단위로 만들면 사기의 시간 패턴이 사라진다"의 근거다. 한 줄씩 만드는 모델도 못 한다는 근거는 아니다.

## D. 사기의 특성을 실제 데이터에서 보고한 논문

### The Importance of Future Information in Credit Card Fraud Detection (AISTATS 2022)

https://arxiv.org/abs/2204.05265 (추가) · 참고문헌 33편

- **문제의식**: 탐지는 그 거래와 과거 거래만 본다. 사람이 확인하는 데 며칠이 걸리므로, 그 사이에 들어온 뒤 거래도 쓸 수 있다.
- **가져온 것**
  - 실험 틀 전체: "Sequence classification for credit-card fraud detection"(거래 묶는 법, 계정 단위 표본, 비교 대상, 지표)
  - 모델: "Framewise phoneme classification with bidirectional LSTM and other neural network architectures"(양방향 LSTM)
  - 특징: "Feature engineering strategies for credit card fraud detection"
- **바꾼 것**: 입력을 "과거 + 대상"에서 "과거 + 대상 + 뒤 거래"로 바꾸고 모델을 양방향으로 바꿈. 카드 단위 지표 둘을 더함.
- **자기 주장을 세우는 방식**: "뒤 거래를 탐지에 쓰는 첫 연구"라고 쓴다. 근거는 자기 데이터에서 잰 수치(확인 지연, 뒤 거래가 도착하는 시간)다.
- **기여가 들어간 자리**: 문제 설정(입력 범위). 모델은 기성품이다.
- **데이터 형태**: Worldline 실제 거래 3천만 건(2017년 1–4월), 사기 0.0263%.
- **실험·결과**: 탐지 점수(AUCPR) 0.344 → 0.403.
- **약점**: 비공개 데이터 하나. 한 표에서는 과거를 길게 본 모델이 더 높다.
- **사기 관련 — 내가 인용하는 수치의 정확한 뜻**: "첫 사기 뒤 다음 2·3·4번째 **거래**가 같은 날 안에 일어나는 계정이 약 78%, 70%, 66%." 이어지는 것은 거래이지 사기가 아니다. 그 거래가 사기인지는 논문에 없다. 카드가 막히는 것은 1시간 안 1% 미만, 하루 안 30% 미만이다.
- **내 연구와의 관계**: "사기 뒤에 거래가 빠르게 이어진다"의 실제 근거다. "사기가 연달아 온다"의 직접 근거는 아니다.

### Sequence classification for credit-card fraud detection (Expert Systems with Applications, 2018)

https://doi.org/10.1016/j.eswa.2018.01.037 (추가) · 참고문헌 45편

- **문제의식**: 탐지기가 거래를 하나씩 따로 본다. 순서를 쓰는 모델이 더 나은가.
- **가져온 것**
  - 모델: "Long short-term memory" 그대로
  - 특징: "Feature engineering strategies for credit card fraud detection"과 "Transaction aggregation as a strategy for credit card fraud detection"의 집계 특징
  - 유일한 선행으로 든 것: "Credit card transactions, fraud detection, and machine learning: Modelling time with lstm recurrent neural networks"
- **바꾼 것**: 구조는 바꾸지 않았다. 계정 단위로 표본을 뽑고, 앞 거래와의 시간 차이를 특징으로 넣고, 온라인과 대면을 나눠 실험하고, 두 모델이 잡는 사기가 얼마나 겹치는지 쟀다.
- **자기 주장을 세우는 방식**: "처음"이라는 주장은 없다. 새 방법이 아니라 실증 결과 네 가지를 내세운다.
- **기여가 들어간 자리**: 실험 비교.
- **데이터 형태**: Worldline 실제 거래(2015년 3–5월).
- **실험·결과**: 대면 거래에서는 LSTM이 낫다(0.138 → 0.200). 온라인에서는 차이가 없다. 집계 특징을 넣으면 Random Forest가 LSTM과 같아진다.
- **약점**: 비공개 데이터 하나, 비교 대상 하나.
- **사기 관련 — 내가 인용하는 수치**: "도용된 계정에는 사기 거래가 평균 약 4건." 한 문장으로만 나오고 표나 분포는 없다. 사기 비율은 온라인 0.42%, 대면 0.05%.
- **내 연구와의 관계**: "사기는 한 번 나오면 여러 건"의 실제 근거(약한 형태)다.

### An Adversary Model of Fraudsters' Behavior to Improve Oversampling in Credit Card Fraud Detection (IEEE Access, 2023)

https://doi.org/10.1109/ACCESS.2023.3337635 (추가) · 참고문헌 56편

- **문제의식**: 사기가 적어서 탐지기가 못 배운다. 사기를 늘리는 기존 방법(SMOTE, GAN)은 사기 한 건 한 건을 서로 무관하게 다룬다.
- **가져온 것**
  - 가장 가까운 선행: "A generative adversarial network–based method for generating negative financial samples"(사기를 시간 순서로 보고 GAN으로 만든다)
  - 모델: "Time-series generative adversarial networks"(TimeGAN)를 구조 변경 없이
  - 가까운 연구로 인용: "Towards automated feature engineering for credit card fraud detection using multi-perspective HMMs"
- **바꾼 것**
  - TimeGAN의 입력을 "한 카드의 사기만 이은 열"로 바꿈
  - "앞 사기의 특징으로 다음 사기의 특징을 맞히는" 회귀 모델을 더함
  - 가장 가까운 선행에 없던 것 세 가지를 채움: 다른 방법과의 비교, 불균형에 맞는 지표, 사기범 행동 모형
- **자기 주장을 세우는 방식**: "사기범 행동의 첫 정량 모형"이라고 쓴다. 가정 두 개를 세우고 데이터로 시험해 하나를 버리고 하나를 설계 근거로 삼는다.
- **기여가 들어간 자리**: 탐지기 학습 전의 데이터 늘리기(모델 밖).
- **데이터 형태**: Worldline 실제 온라인·국제 거래. 특징은 3개만 쓴다(금액, 단말 관련 2개). 만든 사기는 실제 데이터에 더한다.
- **실험·결과**: 다른 늘리기 방법보다 낫다고 쓴다. 다만 한 지표는 다른 방법이, 상위 소수 정밀도는 늘리지 않은 쪽이 가장 좋다. 표의 수치는 그림이라 읽지 못했다.
- **약점**: 특징 3개. 정상 거래와 사기가 언제 시작·끝나는지는 만들지 않는다. 가장 가까운 선행의 방법을 직접 돌려 비교하지 않았다.
- **사기 관련 — 내가 인용하는 관찰**: 카드 주인의 마지막 정상 거래로 첫 사기를 맞히려 했으나 "충분히 정확한 결과를 얻지 못했다". 같은 카드의 연속한 사기 사이에는 의존이 있다(단말 쪽에서 뚜렷하고 금액에서는 약하다).
- **내 연구와의 관계**: 아이디어가 가장 가까운 선행이다. "사기를 앞 사기에 이어지는 과정으로 본 것이 처음"이라고는 쓸 수 없다. 다른 점은 이 논문이 사기만 만들어 실제 데이터에 보탠다는 것이다.

### Towards automated feature engineering for credit card fraud detection using multi-perspective HMMs (Future Generation Computer Systems, 2020)

https://arxiv.org/abs/1909.01185 (추가) · 참고문헌 30편

- **문제의식**: 표준인 집계 특징은 순서를 못 보고, 시간 창이 고정이고, 가맹점 쪽 이력과 사기 라벨을 쓰지 않는다.
- **가져온 것**
  - 아이디어: "Credit card fraud detection using hidden markov model"(거래열이 평소 모형에서 얼마나 그럴듯한지로 사기를 판단)
  - 기준 특징: "Transaction aggregation strategy for credit card fraud detection"
  - 데이터: "Sequence classification for credit-card fraud detection"과 같은 데이터
- **바꾼 것**: 모형 1개를 8개로 늘림(정상/사기 × 카드/단말 × 금액/시간 차이). 임계값으로 판정하지 않고 그럴듯한 정도를 탐지기의 입력 특징으로 넣음.
- **자기 주장을 세우는 방식**: "처음"이라는 주장은 없다. 세 가지 관점마다 이유를 대고, 거래 유형 2 × 탐지기 3 × 특징 묶음 3으로 폭을 보인다.
- **기여가 들어간 자리**: 탐지기에 넣는 특징(모델 밖).
- **데이터 형태**: 벨기에 카드 실제 거래(2015년 3–5월).
- **실험·결과**: 표준 특징 위에 더했을 때 탐지 점수가 온라인 0.343 → 0.375, 대면 0.144 → 0.170.
- **약점**: 표준 특징이 많을수록 추가 이득이 작아진다. 8개를 하나씩 뺀 실험이 없다.
- **사기 관련 — 내가 인용하는 수치**: 시험 구간에서 온라인 540만 건 중 사기 18,472건, 대면 680만 건 중 사기 2,764건. "거래의 44%인 온라인에 사기의 87%"는 이 건수로 내가 계산한 값이다.
- **내 연구와의 관계**: "사기 거래는 정상과 다르게 생겼다(온라인에 몰림)"의 실제 근거다.

## E. 그 밖

### CARTA: Self-Supervised Reusable Transaction Embeddings via Heterogeneous Tokenization and Cross-Attention (ICAIF 2026)

https://arxiv.org/abs/2610.24920 · 참고문헌 26편

- **문제의식**: 사기 라벨은 비싸고 늦게 온다. 가맹점처럼 값이 수천 종인 칸은 그대로 펼 수 없다.
- **가져온 것**: "Perceiver: General Perception with Iterative Attention"(인코더), "Auto-Encoding Variational Bayes", "Entity Embeddings of Categorical Variables"(값이 많은 칸용 임베딩 표), "SCARF: …"(일부를 가린 두 판본으로 학습).
- **바꾼 것**: 입력을 칸 종류별로 다르게 넣고(숫자, 값이 적은 범주, 값이 많은 범주), 거래 한 건을 16차원으로 줄임.
- **자기 주장을 세우는 방식**: "처음"이라는 주장은 없다. 저자 스스로 "부품마다 선례가 있고 조합이 기여"라고 쓴다.
- **기여가 들어간 자리**: 조합. 생성 모델이 아니라 거래 한 건을 요약하는 모델이다.
- **데이터 형태**: 거래 한 건 단위. 고객 이력과 순서를 쓰지 않는다.
- **실험·결과**: IBM 데이터 200만 건에서 탐지 점수 0.508(단순 빈도 표현 0.411, 지도 학습 0.711).
- **약점**: IBM 데이터에서는 부품을 빼면 오히려 오르는 칸이 있다. 무작위로 나눠서 같은 가맹점이 학습·시험에 겹친다고 저자가 인정한다.
- **사기 관련**: IBM 데이터에서 사기가 일부 가맹점에 몰려 있어 가맹점 번호가 강한 사기 신호라고 적는다.
- **내 연구와의 관계**: 가맹점 열을 다루는 방법의 참고다. IBM 데이터의 사기가 가맹점에 몰려 있다는 점은 내 평가에서도 주의할 점이다.

### Diffusion Models in Finance: A Survey (arXiv 2026, 미심사)

https://arxiv.org/abs/2608.12583 · 참고문헌 103편

- **문제의식**: 금융에서 쓰인 확산 모델만 모은 개관이 없다.
- **가져온 것**: 표용 확산의 기초로 TabDDPM과 TabSyn 둘을 든다.
- **바꾼 것**: 금융 논문을 데이터 종류별(시계열, 호가창, 표, 기타)로 묶었다. 새 실험은 없다.
- **자기 주장을 세우는 방식**: "금융 데이터용 확산 모델만 다룬 첫 조사"라고 쓴다.
- **데이터 형태**: 표 데이터를 행 단위 기록으로 다룬다. 고객별 거래열을 만드는 확산 모델(TabDiT, TimeAutoDiff)은 싣지 않았다.
- **약점**: 검색 방법과 포함 기준이 없다. 스스로 망라가 아니라고 밝힌다.
- **사기 관련**: 사기 행을 만들어 탐지기 학습에 보태는 논문 셋을 소개한다. 수치 비교는 없다.
- **내 연구와의 관계**: "표 데이터의 주된 어려움은 시간적 일관성이 아니라 특징과 라벨의 관계, 범주 분포, 업무 제약, 드문 클래스, 사생활"이라는 문장이 있다. 표를 행 단위로 본다는 전제에서 나온 말이다. 이 조사가 "거래열에 확산 모델이 드물다"고 말하는 것은 아니다.
