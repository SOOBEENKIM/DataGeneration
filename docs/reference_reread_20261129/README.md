# 참고 논문 다시 읽기 — 각 논문의 기여가 어디에 들어갔는가 (2026-11-29)

사용자 지시(2026-11-29): "각 논문 정확하게 다시 처음부터 끝까지 읽고 논문에서 주장하고자 하는거 아키텍처의 변화인지 기존에 있던 모델에 본인이 뭔갈 추가해서 성능을 올린건지 어디에 기여가 들어간건지 정리해서 다시 말해줘."

문헌 작업만이다. 모델 변경·학습·생성·평가 없음.

## 읽은 방법과 한계

- 대상 17편의 본문 전체(부록 포함)를 읽었다. arXiv 본문 14편, 사용자가 2026-11-27에 준 PDF 2편("Sequence classification for credit-card fraud detection", "An Adversary Model of Fraudsters' Behavior to Improve Oversampling in Credit Card Fraud Detection"), 사용자가 2026-11-29에 준 PDF 1편("Generating realistic synthetic tabular data with integrated LLM and diffusion models" — 처음에는 출판사 차단으로 읽지 못했고, 같은 날 PDF를 받아 내가 14쪽 전체를 직접 읽었다).
- 전문 정독은 논문별로 나눈 보조 작업 9개가 했고(같은 양식: 서지, 문제의식, 기여의 종류, 기여가 들어간 자리, 근거로 든 자료의 성질, 실험, 한계, 확인 질문), 아래 "직접 대조"라고 적은 항목은 내가 본문에서 해당 문장을 다시 찾아 확인했다.
- 추출본에서 수식으로 조판된 숫자가 빠진 곳이 있다(TimeAutoDiff의 표 2–7, Seq2Synth의 1·2등 칸, Lunghi 논문의 표 1–5는 그림). 그런 값은 적지 않았다.
- 발표처는 본문에 인쇄된 것과 arXiv의 Comments 칸에서 확인한 것만 적었다.

## 1. 사기의 성질을 실제 자료에서 보고한 논문 (생성 논문이 아님)

### "The Importance of Future Information in Credit Card Fraud Detection" (AISTATS 2022)
- 문제: 기존 탐지는 그 거래와 과거 거래만 본다. 사후 확인에는 며칠이 걸리므로 그 사이 들어온 같은 카드의 뒤 거래도 쓸 수 있다.
- 기여의 종류: 문제 설정의 변경 + 실증. 모델은 기성 Bi-LSTM(새 구조 아님). 기반은 Jurgovsky 2018의 LSTM 파이프라인.
- 기여의 자리: 입력 창을 (과거, 대상, 미래)로 잡은 것. 망 밖의 설정이다.
- 자료·결과: Worldline 실제 거래 3천만 건(2017년 1–4월), 사기 0.0263%. 거래 단위 AUCPR 0.344(LSTM) → 0.403(Bi-LSTM, 미래 2건).
- **우리가 인용하는 수치의 정확한 뜻(직접 대조)**: "약 78%, 70%, 66%의 계정에서 첫 사기 뒤 다음 2·3·4번째 **거래**가 같은 날 안에 실행된다." 세는 것은 뒤따르는 거래이지 뒤따르는 **사기**가 아니다. 그 거래가 사기인지는 본문에 없다. 카드가 막히는 시점: 1시간 안 1% 미만, 하루 안 30% 미만.

### "Sequence classification for credit-card fraud detection" (Expert Systems with Applications 100, 2018)
- 문제: 탐지기가 거래를 하나씩 따로 본다. 순서를 쓰는 학습기가 나은가.
- 기여의 종류: 실증 비교(LSTM 대 Random Forest). 새 구조 없음. 표준 LSTM 그대로.
- 자료·결과: Worldline 실제 거래(2015년 3–5월). 대면 거래에서는 LSTM이 낫고(AUCPR .138 → .200), 전자상거래에서는 차이가 없다. 집계 특징을 넣으면 Random Forest가 LSTM과 같아진다.
- **인용 수치(직접 대조)**: "탈취된 계정에는 평균 약 4건의 사기 거래가 있다"는 한 문장(4.1.3절). 표·그림·분포는 없다. 창 길이를 5로 잡은 이유로 든 것이다.

### "An Adversary Model of Fraudsters' Behavior to Improve Oversampling in Credit Card Fraud Detection" (IEEE Access 11, 2023)
- 문제: SMOTE·GAN 같은 과표집은 사기를 서로 무관한 표본으로 다룬다.
- 기여의 종류: 과표집 방법(전처리). 망 안의 부품이 아니다.
- 기여의 자리: (가) 앞 사기의 특징으로 다음 사기의 특징을 맞히는 회귀기(Random Forest) — 사기마다 "다음 사기" 한 건을 만들어 학습 자료에 더한다. (나) 기존 TimeGAN을 구조 변경 없이 "한 카드의 사기만 이은 열"에 적용.
- 자료·결과: Worldline 실제 온라인·국제 거래. 특징은 3개만(금액, 단말 관련 2개). 만든 사기는 **실제 자료에 더해** 탐지기를 학습한다. 다른 과표집보다 낫다고 서술하지만, PRAUC는 Balanced Random Forest가, 상위 소수 정밀도는 과표집 없는 기준이 가장 좋다. 표의 수치는 그림이라 읽지 못했다.
- 인용하는 관찰(직접 대조): 카드 주인의 마지막 정상 거래로 첫 사기를 예측하는 모형은 "충분히 정확한 결과를 얻지 못했다". 저자들은 이것이 증명은 아니라고 단서를 단다.
- 만들지 않는 것: 정상 거래, 사기가 언제 시작하고 끝나는지, 고객 거래열 전체.

### "Towards automated feature engineering for credit card fraud detection using multi-perspective HMMs" (arXiv 1909.01185; Future Generation Computer Systems 102, 2020)
- 문제: 집계 특징은 순서를 못 보고 가맹점 쪽 이력과 사기 라벨을 쓰지 않는다.
- 기여의 종류: 특징 설계. HMM 8개(정상/사기 × 카드/단말 × 금액/시간차)의 가능도를 특징으로 더한다. 망이 아니다.
- 자료·결과: 벨기에 카드 거래(2015년 3–5월). Random Forest의 PR-AUC가 전자상거래 .343 → .375, 대면 .144 → .170.
- **인용 수치**: test 구간 표 8 — 전자상거래 540만 건 중 사기 18,472건, 대면 680만 건 중 사기 2,764건. 여기서 "거래의 44%인 전자상거래에 사기의 87%"는 **내가 계산한 값**이고 논문에 적힌 문장이 아니다.

## 2. 측정·벤치마크 논문

### "Seq2Synth: Benchmarking Temporal Fidelity in Synthetic Sequential Tabular Data" (CIKM 2026)
- 문제: 합성 순차 표의 평가가 시간 구조를 보지 않는다.
- 기여의 종류: 평가 절차와 지표 묶음. 생성기 제안이나 수정은 없다.
- 실험: 6개 분야 13개 자료, 생성기 8개. 카드 거래·사기 자료는 없다("fraud"라는 낱말이 본문에 없다).
- **평가한 생성기의 구성(중요)**: 8개 중 6개는 관계형·동시 생성 계열(ClavaDDPM, RDBDiff, RGCLD, RelDiff, RCTGAN, SDV)이고, 한 줄씩 순서대로 만드는 계열은 REaLTabFormer와 TabDiT 둘이다. TabDiT는 그 저자가 낸 생성 표본을 그대로 썼다(3개 자료). CPAR와 TabularARGN은 단일 표 자료 2개에서만 나온다. TimeAutoDiff, CTGAN은 없다.
- **본문이 말하는 것(직접 대조)**: "정적 충실도가 거의 완벽한 모델도 시각 중복, 불규칙 간격 같은 기본 시간 제약을 어긴다." 그리고 "자기회귀 모델은 궤적 안의 순서는 지키는 편이지만 관계형 행 수에 약하고, 동시 생성 모델은 구조는 낫지만 시각과 궤적 변화에 약하다."
- 따라서 이 논문은 "순차 생성기가 시간 구조를 못 살린다"의 근거로 쓰면 과하다. 정확한 쓰임은 "정적 점수로는 시간 구조를 알 수 없다 + 계열마다 실패하는 곳이 다르다"이다. 부록의 숫자에서는 REaLTabFormer가 여러 자료에서 시각 점수 최저이고 TabularARGN도 한 자료에서 무너지지만, 본문 글이 그렇게 주장하지는 않는다.
- 처방: 실험 없이 방향만 적는다(시각을 순서 있는 대상으로, 길이를 조건으로).

### "Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: A Benchmark on Temporal, Velocity, and Multi-Account Signals" (arXiv 2604.13125; DMLR 투고, 채택 표기 없음; 단독 저자, 소속 Independent Researcher)
- 기여의 종류: 측정. 사기 행동 패턴 4종의 지표와 "실제 자료의 잡음 바닥 대비 몇 배" 점수.
- 실험: CTGAN, TVAE, GaussianCopula, TabularARGN을 IEEE-CIS와 Amazon 사기 자료에서. 종합 악화 24.4–39.0배. 합성 학습 → 실제 시험의 AUROC도 잰다(실제 .903, CTGAN .798, TabularARGN .681).
- **직접 대조**: TabularARGN은 행을 따로 만드는 방식으로 돌렸다. 본문: 한 개체의 합성 거래열은 "독립으로 생성된 행의 집합으로 남는다". 개체 번호는 생성 뒤에 붙였다.
- 한계: 반복·신뢰구간 없음. 본문 안의 설정 서술이 서로 어긋나는 곳이 있다. 심사를 거치지 않았다.

## 3. 생성 모델 논문

### "Modeling Tabular Data using Conditional GAN" (NeurIPS 2019)
- 기여의 종류: 기존 GAN에 부품 추가. 행은 서로 독립으로 만든다(고객·순서 개념 없음).
- 자료의 성질 → 부품(논문이 이 대응을 직접 적는다):
  - 연속 열이 봉우리 여럿 → mode-specific normalization(전처리 + 그에 맞춘 출력층)
  - 범주 열이 심하게 불균형 → 조건 벡터 + 손실 항 + training-by-sampling(학습 절차)
- 증거: 자료 15개, 비교 모델 5개 + Bayesian network 2개. 부품을 뺀 실험: 정규화를 min-max로 바꾸면 −25.7%, training-by-sampling을 빼면 −17.8%, 조건 벡터까지 빼면 −36.5%.

### "Tabular Transformers for Modeling Multivariate Time Series" (ICASSP 2021) — IBM 자료를 낸 논문
- 기여의 종류: 기존 BERT 앞에 칸 단위 transformer를 붙인 2단 구조(TabBERT, 표현 학습용) + GPT를 거래열에 그대로 적용(TabGPT, 생성용) + 자료 공개.
- 주의: 2단 구조는 TabBERT에만 있다. 생성용 TabGPT는 그 구조를 쓰지 않고, **고객마다 모델을 따로** 학습하며(거래가 많은 고객 2명), 생성 자료로 사기 탐지를 해 보지 않았다. 부품을 뺀 실험은 없다.
- **자료 서술(직접 대조)**: 본문은 "2,400만 건, 20,000명"이라고 적는다. 공개 파일에서 우리가 잰 것은 2,000명이다. 논문과 공개 파일이 다르다.

### "REaLTabFormer: Generating Realistic Relational and Tabular Data using Transformers" (arXiv 2302.02041; 심사를 거친 발표처 인쇄 없음)
- 기여의 종류: 기존 GPT-2의 조립. 부모 표는 GPT-2, 자식 표(거래열)는 얼린 부모 모델을 인코더로 쓰는 Seq2Seq.
- 더한 것: 숫자를 자릿수 문자열로 쪼개는 토큰화(전처리), 정답 토큰 가리기와 "학습 자료에 너무 가까워지면 멈춤"(학습 절차).
- 증거: 관계형 비교 대상은 SDV 하나. 부품을 뺀 실험 없음. 사기·카드 거래 실험 없음.

### "TabularARGN: A Flexible and Efficient Auto-Regressive Framework for Generating High-Fidelity Synthetic Data" (arXiv 2501.12012; 심사를 거친 발표처 인쇄 없음; 저자 전원 MOSTLY AI)
- 기여의 종류: 저자 스스로 "기존 부품의 조합"이라고 한다(NADE 뼈대, 열 순서 무작위 학습, LSTM 이력). 새로움은 조합과 공개 구현.
- 구조(우리 뼈대): 모든 열을 범주로 바꾸고, 열마다 임베딩·중간층·출력층. 거래열은 LSTM이 앞 행들을 요약하고, 각 열의 입력 = 이력 벡터 + **같은 행의 앞선 열 값** + 고객 정보. 길이는 첫 시점에 정한다. 학습 때 한 번에 보는 창은 100행.
- 증거: 순차 자료 3개(평균 길이 7, 3, 234). 부품을 뺀 실험 없음. 합성 학습 → 실제 시험 평가 없음. 사기·드문 라벨 실험 없음.
- 정정: 우리 기록의 "부록 F 표 2–3"은 사기 실험이 아니라 자료 명세표다.

### "Diffusion Transformers for Tabular Data Time Series Generation" (ICLR 2025)
- 기여의 종류: 새 모델 구조 전체(행 하나를 압축하는 VAE + 그 압축 벡터의 열 위에서 도는 확산 transformer).
- 자료의 성질 → 부품:
  - 숫자·범주 혼합, 금액의 긴 꼬리 → 숫자 표현(자릿수 크기 + 유효 숫자)
  - 한 행 안의 칸끼리 의존 → 행 안을 한 칸씩 만드는 디코더
  - 행 사이의 시간 의존 → 확산 transformer
  - 길이가 제각각 → 끝 표시 행까지 함께 생성
- 증거: 공개 자료 6개 + 은행 자료 1개. 부품을 뺀 실험(판별 정확도, 낮을수록 좋음, 전체 50.8): 숫자 표현을 구간화로 바꾸면 83.8, 길이 예측을 빼면 61.0, 행 디코더를 병렬로 바꾸면 62.2, 같은 부품의 자기회귀 대조군 68.3.
- 한계: 한 열의 최대 길이 50–100행. 행·열 단위 라벨이 없다고 명시. 사기 실험 없음. **공개한 것은 평가 코드뿐**(직접 대조).

### TimeAutoDiff — "TimeAutoDiff: A Unified Framework for Generation, Imputation, Forecasting, and Time-Varying Metadata Conditioning of Heterogeneous Time Series Tabular Data" (arXiv 2406.16028; OpenReview 심사 표기)
- 기여의 종류: 새 모델 구조 전체(VAE + 잠재 공간 확산). 설계는 기존 표 확산 모델(AutoDiff, TabSyn)의 확장이라고 저자가 밝힌다.
- 방식: **고정 길이 창 전체를 한 번에** 만든다. 주 실험 창 길이 48(직접 대조). 시각은 만들지 않고 주어진 것을 받는다. 고객 번호나 고객별 조건 입력 없음.
- IBM 카드 자료 사용: 고객 100명, 200건으로 잘라 씀(직접 대조). 예측 점수의 대상 열이 "Is Fraud?"이지만 사기 전용 평가는 없다.
- 부품을 뺀 실험은 있으나 수치는 추출본에서 읽지 못했다.

### "Revisiting Synthetic Human Trajectories: Imitative Generation and Benchmarks Beyond Datasaurus" (KDD 2025; 발표처는 Crossref로 확인한 이전 기록)
- 기여의 종류: 기존 시간 모델(Shchur et al. 2019)에 부품 추가 + 과제 기반 평가 절차.
- 구조: 사건 하나를 시각 → 활동 종류 → **"새 곳/가던 곳" 선택** → 장소 순서로 만든다. 선택은 망 안의 층(MLP + softmax)이 내고, 가던 곳은 자기 이력에서, 새 곳은 안 가 본 곳에서 고른다. 전체를 하나의 가능도 손실로 함께 학습한다(직접 대조).
- 자료의 성질 → 부품: 불규칙한 시각 → 시간 모델, 하루·주 리듬 → 주간 시각 임베딩, 새 곳과 가던 곳의 경쟁 → 두 모드 디코더.
- 증거: 실제 자료 3개, 비교 모델 12개. 부품을 뺀 실험: 두 모드 디코더를 빼면 유사도 50.3%, 과제 성능 17.8% 나빠진다.
- 주의: 과제 평가는 "합성으로 학습 → 실제로 시험"이 아니다. 합성 안에서 낸 성능과 실제 안에서 낸 성능의 차이를 본다. 드문 상태·라벨은 다루지 않는다.

### "Generating realistic synthetic tabular data with integrated LLM and diffusion models" (Neurocomputing 655, 2025, 131371; Isomura, Shimizu, Goto; 2025-01 접수, 2025-08 채택) — 내가 전문을 직접 읽음
- 문제: 표 생성 모델이 표본이 적을 때와 숫자·범주가 섞일 때 약하고, 언어 모델이 표 생성에 덜 쓰인다.
- 기여의 종류: **기존 방법 둘의 결합 + 설계 선택 하나.** 행을 문장으로 바꾸는 방식은 GReaT("Language models are realistic tabular data generators")에서, 가렸다가 되살리는 확산은 MDLM("Simple and effective masked diffusion language models")에서 가져왔다. 새로 넣은 것은 "열 이름은 그대로 두고 값만 가린다"는 것 하나다(모델 이름 TabularMDLM).
- 기여의 자리: 학습 때 무엇을 가릴지 정하는 규칙(학습 절차). 망의 구조는 사전 학습된 언어 모델 그대로다. 어떤 언어 모델을 썼는지는 본문에 없다(비교 대상 GReaT의 뼈대가 DistilGPT2라는 것만 적혀 있다).
- 행은 서로 독립이다. 고객·순서·거래열 개념이 없다.
- 실험: 실제 표 자료 6개(Adult, Heart, Higgs-small, Customer, Loan, Miniboone)를 100·200·500·1,000행으로 줄여 학습. 비교 모델 CTGAN, CTGAN+, TabDDPM, GReaT. 평가는 합성으로 학습 → 실제로 시험(LightGBM; 정확도·정밀도·재현율·F1).
- 결과(표 5, F1): 100행에서는 여섯 자료 모두 최고(.586 / .852 / .636 / .571 / .735 / .759; GReaT는 .556 / .816 / .457 / .145 / .713 / .700). 500행에서는 Adult에서 GReaT(.605 대 .589), Miniboone에서 TabDDPM(.773 대 .740)이 더 높고, 1,000행 Miniboone도 TabDDPM(.808 대 .771)이 높다. "일관되게 앞선다"는 서술은 표와 맞지 않는다.
- **부품을 뺀 실험이 없다.** 핵심 주장인 "값만 가리기"와 "전부 가리기"를 비교한 표가 없다.
- 읽은 사람의 관찰:
  - Heart·Customer에서 CTGAN, CTGAN+, TabDDPM의 값이 소수점 여섯 자리까지 같다(.553790, .265303). 비교 모델이 한 값만 내는 상태로 무너진 것으로 보이며, 저자도 "trivial generators"로 무너졌다고 적는다. 비교가 공정한지 의심스럽다.
  - 가장 가까운 학습 표본까지의 거리(표 6)가 Adult에서 0.0000이다. 저자 스스로 "0이면 외운 것"이라고 적었는데, 같은 절에서 사생활 보호에 맞는다고 결론 낸다. 서로 어긋난다.
  - 불균형 실험(9:1, 100행)은 SMOTE하고만 비교한다. F1이 실제 자료 그대로 학습한 것보다 높은 자료는 여섯 중 둘(Adult, Customer)뿐이다(Loan은 .216 대 .354).
  - 반복 실행·분산 보고가 없다.
- 사기: 논의 절에서 쓰임새로 한 번 언급할 뿐, 사기 자료나 실험은 없다.
- 우리 연구와의 관계: 거의 없다(행 단위, 소표본). 참고가 되는 점은 평가 방식(합성 학습 → 실제 시험)이 같다는 것과, **부품을 뺀 실험 없이 "결합"만으로 낸 논문이 어떤 약점을 갖는지**의 사례라는 것이다.

## 4. 표현 학습·조사·같은 자료의 선행

### "CARTA: Self-Supervised Reusable Transaction Embeddings via Heterogeneous Tokenization and Cross-Attention" (ICAIF 2026)
- 생성기가 아니다. 거래 한 건을 16차원으로 줄이는 표현 모델이고, 고객 이력·순서를 쓰지 않는다.
- 기여의 종류: 기존 부품의 조합(저자가 그렇게 적는다). 가맹점처럼 값이 수천 종인 칸은 칸마다 학습되는 임베딩 표로 넣는다.
- IBM 자료에서: 사기가 일부 가맹점에 몰려 있어 가맹점 번호가 강한 사기 신호다. 무작위 분할이라 같은 가맹점이 학습·시험에 겹친다고 저자가 인정한다. 부품을 뺀 실험이 IBM 자료에서는 부품의 효과를 받치지 못한다(빼면 오히려 오르는 칸이 있다).

### "Diffusion Models in Finance: A Survey" (arXiv 2608.12583; 발표처 없음)
- 조사 논문. 금융 표 자료를 행 단위 기록으로 다룬다. 고객별 거래열을 만드는 확산 모델은 싣지 않았다(TabDiT, TimeAutoDiff도 없음).
- **직접 대조**: "주된 모형화 과제는 시간적 일관성이 아니라 특징–라벨 관계, 범주 분포, 업무 제약, 드문 클래스, 사생활의 보존이다." 인용·실험 근거 없는 서술이며, 표를 행 단위로 본다는 전제에서 나온 말이다.
- 이 조사는 "거래열에 확산 모델이 드물다"고 말하지 않는다. 싣지 않았을 뿐이고, 스스로 망라가 아니라고 밝힌다. "드물다"는 별도의 검색으로 세워야 한다.

### "Improve Fidelity and Utility of Synthetic Credit Card Transaction Time Series from Data-centric Perspective" (arXiv 2401.00965; 발표처 없음)
- 기여의 종류: 전처리 다섯 가지. 모델(SDV의 CPAR)은 바꾸지 않는다.
- **직접 대조**: 고객 **3명**만 쓴다. 충실도는 그림 비교뿐(수치 없음). 탐지기는 합성 자료로 학습해 "원자료"로 검증하는데, 그 원자료가 CPAR을 학습시킨 그 3명의 자료로 보여 따로 떼어 둔 시험 자료가 없다. 실제 자료로 학습한 기준선도 없다.
- 자료는 본문에서 IBM이나 TabFormer라고 부르지 않고 Altman의 "Synthesizing credit card transactions"를 출처로 든다(열 구성은 같다).
- 따라서 "같은 과제의 가장 가까운 선행"이기는 하나 비교 기준으로는 약하다.

## 5. 이 읽기에서 드러난 것

### 기여가 들어가는 자리는 네 가지였다

| 유형 | 논문 | 발표처 |
|---|---|---|
| 자료의 성질마다 이름 붙은 부품을 모델 안에 넣고, 빼면 얼마나 떨어지는지 보임 | CTGAN, TabDiT, MIRAGE(이동 경로) | NeurIPS, ICLR, KDD |
| 새 모델 전체(기존 틀의 재조립) | TimeAutoDiff, TabFormer | TMLR(심사 표기), ICASSP |
| 문제 설정·실증·특징 설계(실제 자료) | AISTATS 2022, ESWA 2018, IEEE Access 2023, FGCS 2020 | 학회·저널 |
| 측정·벤치마크 | Seq2Synth, 사기 패턴 벤치마크 | CIKM, 미심사 |
| 기존 부품의 조합(부품을 뺀 실험 없음) | TabularARGN, REaLTabFormer, CPAR 전처리 논문 | **모두 미심사** |
| 기존 방법 둘의 결합 + 설계 선택 하나(부품을 뺀 실험 없음) | Neurocomputing 2025 논문(TabularMDLM) | 저널 |

- 첫 줄의 세 편은 공통으로 (1) 자료의 성질 3–5개를 꼽고, (2) 성질마다 부품 하나를 대응시키고, (3) 그 부품은 모델과 함께 학습되거나 모델의 입출력 형식을 바꾸며, (4) 부품을 하나씩 뺀 표가 있고, (5) 자료 3–15개와 비교 모델 5–12개를 쓴다.
- **우리 뼈대 둘(TabularARGN, REaLTabFormer)과 같은 과제의 선행(CPAR 전처리 논문)은 모두 마지막 줄**이다. 심사를 거치지 않았고 부품을 뺀 실험이 없다.

### 비어 있는 자리
- 읽은 생성 논문 가운데 **드문 라벨이나 드문 상태가 이어지는 과정**을 모델 안에서 다룬 것은 없다. TabDiT는 라벨이 없다고 명시하고, TabularARGN·REaLTabFormer·TimeAutoDiff에는 사기 실험이 없다.
- 고객 거래열을 만들어 **합성만으로 학습한 탐지기를 떼어 둔 고객에서 시험**한 논문도 없다. 가장 가까운 CPAR 전처리 논문은 고객 3명에 시험 자료가 따로 없다.
- 구조 면에서 가장 가까운 틀은 MIRAGE의 "모드를 먼저 고르고 그 모드에 따라 다른 출력 분포로 보낸다"이다. 이것은 망 안에서 함께 학습되는 형태이고, 우리의 "사기 여부 먼저 + 사기 전용 출력층"과 모양이 같다. 본보기이면서 동시에 **겹치는 선행**이다.

### 이전에 내가 한 말 가운데 고쳐야 하는 것
1. "첫 사기 뒤 같은 날 2~4건이 더 이어지는 카드가 66~78%" — 이어지는 것은 **거래**이지 사기가 아니다. "사기가 연달아 온다"의 직접 근거로 쓰면 틀린다. 직접 근거는 "탈취 계정당 사기 평균 약 4건"(한 문장, 표 없음)과 연속 사기 사이의 의존(Lunghi 2023)이다.
2. Seq2Synth를 "순서 있는 표를 만드는 생성 모델들도 시간 구조를 어긴다"의 근거라고 한 것 — 과했다. 평가한 8개 중 6개는 관계형·동시 생성 계열이고, 본문은 자기회귀 계열이 순서를 더 잘 지킨다고 쓴다.
3. "사기의 87%가 전자상거래" — 논문의 문장이 아니라 표의 건수로 내가 계산한 값이다(이것은 전에도 밝혔다).
4. IBM 자료 논문의 "20,000명" — 논문은 20,000명, 공개 파일은 2,000명이다. 우리 수치(2,000명)는 파일 기준이다.
5. CPAR 전처리 논문을 "같은 과제의 선행"이라고만 한 것 — 고객 3명, 수치 없는 충실도, 떼어 둔 시험 자료 없음이라는 점을 함께 적어야 한다.
6. TabularARGN 논문의 "부록 F 표 2–3"을 사기 관련 실험처럼 적은 이전 기록 — 자료 명세표다.

### 각 논문이 기대는 선행 (본문의 "무엇을 바탕으로 했는가"에서 뽑은 것; 참고문헌 목록 전체를 표로 만든 것은 아니다)

| 논문 | 바탕으로 삼은 선행 |
|---|---|
| "Modeling Tabular Data using Conditional GAN" | GAN, WGAN-GP, PacGAN; 비교 대상 MedGAN, VeeGAN, TableGAN |
| "Tabular Transformers for Modeling Multivariate Time Series" | BERT, GPT, 언어 쪽의 계층형 transformer; 자료는 Altman의 "Synthesizing credit card transactions" 방식 |
| REaLTabFormer | GPT-2, GReaT, TabGPT(위 IBM 논문), SDV |
| TabularARGN | NADE(Uria et al. 2016), 열 순서 무작위 학습의 선행들, LSTM |
| "Diffusion Transformers for Tabular Data Time Series Generation" | Latent Diffusion, DiT, FiT(길이 채우기), TabSyn(인코더·KL 일정), IBM 논문의 계층 구조(대조군), REaLTabFormer(비교) |
| TimeAutoDiff | β-VAE, DDPM, AutoDiff, TabSyn, TabDDPM, TimeGAN, TimeDiff; 비교 대상에 CPAR; 자료로 IBM 논문 |
| "Revisiting Synthetic Human Trajectories: …" | Shchur et al. 2019의 시간 모델, Song et al. 2010의 탐색/복귀 모형 |
| "The Importance of Future Information in Credit Card Fraud Detection" | "Sequence classification for credit-card fraud detection"의 실험 틀을 그대로 물려받음(공저자 겹침) |
| "Sequence classification for credit-card fraud detection" | 표준 LSTM, Bahnsen et al. 2016의 집계 특징 |
| "An Adversary Model of Fraudsters' Behavior …" | TimeGAN, SMOTE, CTGAN; 참고문헌에 위 HMM 논문 |
| "Towards automated feature engineering … multi-perspective HMMs" | Whitrow et al. 2008의 집계 특징, HMM |
| Seq2Synth | SDMetrics, SyntheRela, TabDiT의 지표(MLD-TS, MLE-TS) |
| 사기 패턴 벤치마크 | Bahnsen et al. 2016, Dal Pozzolo et al. 2014; 참고문헌에 CPAR 전처리 논문 |
| CPAR 전처리 논문 | SDV의 CPAR, Altman의 자료, IBM 논문(금액 구간화) |
| CARTA | Perceiver, InfoNCE, SCARF, VIME, TabTransformer, TabBERT(IBM 논문) |
| Neurocomputing 2025 | GReaT, MDLM, TabDDPM, CTGAN, SMOTE |

- 이어진 줄기: IBM 논문 → REaLTabFormer, TabDiT, TimeAutoDiff, CARTA, CPAR 전처리 논문. GReaT → REaLTabFormer, Neurocomputing 2025. TabSyn → TabDiT, TimeAutoDiff. ESWA 2018 → AISTATS 2022.
- 생성 쪽 논문들은 사기의 성질을 보고한 네 편을 인용하지 않는다(2026-11-29 확인; 목록을 글자 그대로 대조한 것은 일부).

### 확인하지 못한 것
- 각 논문의 참고문헌 목록 전체(수십 편씩)를 하나하나 대조한 표는 만들지 않았다. 위 표는 본문이 "바탕"이라고 밝힌 것만이다.
- Lunghi 2023의 표 수치(그림), TimeAutoDiff의 주 결과표 수치, Seq2Synth의 순위 상관 수치.
- Seq2Synth 메모의 "이용재 교수님 연구실 논문" — 저자 목록에 Yongjae Lee가 있으나 소속 연구실은 확인하지 않았다.
