# data_candidates_v1 — 자료를 넓히기 위한 후보 조사 (2026-11-27)

사용자 지시(2026-11-27): ibm_gap_locate_v1의 "흩어져 있다" 판정 뒤 "자료 조사 시작". 찾는 것은 **구조가 과제에 실제로 쓰이는** 거래 자료다 — 고객과 상대방 ID가 둘 다 있고, 라벨과 과제가 있으며, 다른 생성 논문과 겨룰 수 있는 것.
이 문서는 후보 목록과 확인 수준의 기록이다. **자료를 내려받지 않았고, 모델 변경·학습·생성·평가 없음.** 각 항목의 "확인"은 무엇을 직접 읽었는지를 적는다(논문 본문·공식 문서를 직접 읽음 / 검색 요약 / 기억).

## 1. 주요 생성 논문이 실제로 쓴 자료 (내려받은 본문에서 직접 확인)

| 논문 | 쓴 자료 | 사기 라벨 |
|---|---|---|
| "Diffusion Transformers for Tabular Data Time Series Generation" (ICLR 2025) | Age1, Age2, Leaving, PKDD'99 Financial(Berka), Rossmann, Airbnb — 앞의 넷은 **실제 은행의 고객별 거래열** | 없음 |
| "Seq2Synth: Benchmarking Temporal Fidelity in Synthetic Sequential Tabular Data" | 13개(핵심 7: Rossmann, Berka, Fannie Mae, Walmart, AirBnB, PTB-XL, Freddie Mac) | 없음 |
| "ClavaDDPM: Multi-relational Data Synthesis with Cluster-guided Diffusion Models" | California, Instacart, Berka, MovieLens, CCS | 없음 |
| "TabularARGN: …" | Berka, baseball, California 등 | 없음 |
| "REaLTabFormer: …" | Rossmann, Airbnb | 없음 |
| "TimeAutoDiff: …" | 시계열 7개 + Card Fraud(다중 열) 1개 | 있음(1개) |
| "Improve Fidelity and Utility of Synthetic Credit Card Transaction Time Series from Data-centric Perspective" | IBM/TabFormer | 있음 |
| "Reconstructing Fraudulent Strategies in Online Payments via Interpretable Inverse Reinforcement Learning" | Ant International의 **비공개** 실제 결제 자료(사용자 129만, 결제 2,628만) | 있음 |
| "TransactionGPT" | Visa의 **비공개** 실제 거래 | 있음(이상 거래) |

- **본 학회 생성 논문의 겨루는 자리는 사기 자료가 아니다.** 실제 은행 거래열(Age, Leaving, Berka)에서 충실도·판별 가능성으로 겨룬다.
- **실제 사기 거래열을 쓴 생성 논문은 모두 비공개 자료다.**

## 2. 후보 자료

| 자료 | 실제 / 모의 | 양쪽 ID | 라벨·과제 | 규모 | 구조가 과제에 쓰이는가 | 확인 |
|---|---|---|---|---|---|---|
| IBM/TabFormer(지금) | 모의 | 고객, 가맹점 | 행 단위 사기 | 2,000명, 2,439만 행 | 한두 규칙이 지배(이 저장소의 측정 넷) | 직접 측정 |
| Sparkov(지금, 보조) | 모의 | 카드, 가맹점 | 행 단위 사기 | — | 가맹점 습관·가맹점 쪽 집중 없음(이전 기록) | 이전 기록 |
| Fraud Detection Handbook 시뮬레이터 | 모의 | 고객, 단말기 | 행 단위 사기, 시나리오 표지 | 기본 5,000명, 단말기 10,000개, 약 175만 행, 183일 | **사기가 규칙 셋으로 덧씌워진다**: (1) 금액 > 220, (2) 매일 단말기 둘을 뽑아 28일간 그 단말기의 모든 거래, (3) 매일 고객 셋을 뽑아 14일간 거래의 1/3을 금액 5배로. 단말기 쪽 상태가 **구성상** 쓰인다 | 공식 문서 직접 |
| BankSim | 모의(스페인 은행의 집계 자료 기반) | 고객, 가맹점 | 행 단위 사기 | 594,643행, 180걸음, 사기 7,200 | 미확인. 가맹점 수가 적다(약 50, 기억) | 검색 요약 + 기억 |
| PaySim | 모의(모바일 머니) | 보내는 쪽, 받는 쪽 | 행 단위 사기 | 약 630만 행(기억) | 계정당 거래가 매우 적어 고객별 거래열이 서지 않는다(기억) | 기억 |
| IBM 자금세탁 자료("Realistic Synthetic Financial Transactions for Anti-Money Laundering Models", NeurIPS 2023 자료·벤치마크) | 모의(같은 IBM 연구진의 시뮬레이터) | **보내는 계좌, 받는 계좌** | 행 단위 세탁 | HI-Small 507.8만 거래·51.9만 계좌·세탁 0.10%(제3자 논문의 수치); 최대 1.8억 | **쓰인다(구성상)**: 원문 표 2 — HI-Small 소수 클래스 F1이 GIN 28.7, 그래프 특징 + XGBoost 63.2. 세탁 패턴이 여러 계좌에 걸친 모양(순환 등)이다 | 원문 직접(성능), 규모는 검색 요약 |
| IEEE-CIS | **실제**(전자상거래 결제) | 없음(카드 지문 `card1` 등으로 추정만) | 행 단위 사기 3.5% | 590,540행 | 고객·가맹점 열이 없어 거래열이 모호하다 | 검색 요약 |
| Elliptic++ | **실제**(비트코인) | 주소 ↔ 거래 | 주소·거래 단위 불법 | 거래 20.4만, 주소 82.3만, 49 시점 | 그래프 구조가 과제의 중심. 금액 열이 아니라 가공된 특징 위주 | 검색 요약 + 초록 직접 |
| Age(Age1·Age2), Leaving(Rosbank 이탈) | **실제 은행** | 고객만(업종 코드, 가맹점 ID 없음 — 기억) | 고객 단위(나이대, 이탈) | Age 5만 명·4,400만 건, Rosbank 1만 명·100만 건 | **약하다**: "EBES: Easy Benchmarking for Event Sequences"의 표 3 — 평가 때 사건 순서를 뒤섞어도 Age 정확도 −1.2 ~ −1.6%, 실제 사건열 전반에서 "순서가 생각만큼 중요하지 않다" | 원문 직접(규모는 MBD 논문 표 1) |
| PKDD'99 Financial(Berka) | **실제 은행**(체코) | 계좌, 일부 거래에 상대 계좌 | 대출 상환(고객 단위, 표본 작음) | 계좌 4,500개 규모(기억) | 미확인. 이 저장소에 재현 기록이 있다 | 기억 + 저장소 기록 |
| MBD("Multimodal Banking Dataset: Understanding Client Needs through Event Sequences") | **실제 은행**(법인 고객) | 고객, **익명화된 상대방의 속성** | 고객 단위(상품 넷의 월별 구매) | 200만 명, 거래 9.5억; MBD-mini는 고객 10% | **약하다**: EBES 표 3 — 순서를 뒤섞어도 사건열 모형의 ROC AUC −0.1 ~ −0.3%. 상대방 속성이 과제에 쓰이는지는 미확인. 열 구성·이용 조건 미확인 | 원문 직접(초록·표), 나머지 미확인 |
| PersonaLedger 자료 | LLM 생성 | 고객, 수취인 | 도용 구간(다른 사용자의 하루치 끼워 넣기), 유동성 | 23,000명, 3,000만 건 | 도용 라벨이 구성(끼워 넣기)이다 | 원문 직접(6차) |

## 3. 조사에서 드러난 것

1. **고객·상대방 ID와 행 단위 사기 라벨이 모두 있는 공개 카드 자료는 전부 시뮬레이터다.** 그 사기는 만든 사람이 넣은 규칙이다(IBM: 사기꾼 개체, Handbook: 규칙 셋, PersonaLedger: 끼워 넣기). IBM에서 본 "규칙 한두 개가 지배한다"는 그 자료만의 사정이 아니라 **이 부류의 성질**일 가능성이 높다.
2. **실제 사기 거래열은 공개된 것이 없다.** 그것을 쓴 생성 논문은 기업 내부 자료다. 실제 자료로 가는 길은 공동 연구뿐이다.
3. **실제 은행 거래열은 공개돼 있지만 과제가 고객 단위 분류이고, 그 과제는 순서 구조를 거의 쓰지 않는다**(EBES). 여기서는 "구조를 담는 부품이 과제 효용을 올린다"를 보이기 어렵다 — IBM에서 겪은 것과 같은 문제가 다른 모양으로 나온다. 다만 **본 학회 생성 논문이 실제로 겨루는 자리**는 여기다(충실도 중심).
4. **구조가 과제에 쓰인다고 원문이 직접 보여 주는 공개 자료는 IBM 자금세탁 자료 하나다**(그래프 특징으로 F1 두 배). 모의 자료이고 구조가 구성상 들어 있다는 한계는 IBM/TabFormer와 같다. 계좌당 거래 수가 평균 약 10건(507.8만 / 51.9만)이어서 고객별 긴 거래열이라는 지금의 틀과 다르다(분포 미확인).

## 4. 판단 (실행 결정은 사용자에게)

- 세 갈래가 있고 서로 배타적이지 않다.
  - **(가) 자금세탁 자료로 넓힌다**: 과제(행 단위 세탁 탐지)가 사기 탐지와 같은 꼴이고, 상대방 쪽 구조가 과제에 쓰이며, 교수님이 말한 그래프·"다른 데로 이어지는 실"과 닿는다. 내린 방향(가맹점 쪽 상태)이 여기서는 살 수 있다. 약점: 모의 자료, 계좌당 거래열이 짧음, 생성 논문의 비교 수치가 없음(미확인).
  - **(나) 실제 은행 거래열(Age, Leaving, Berka)로 넓힌다**: 실제 자료이고 본 학회 비교 대상(TabDiT)의 자리다. 약점: 사기 라벨이 없어 지금까지의 사기 쪽 부품이 이어지지 않고, 과제 효용으로 구조를 보이기 어렵다(교수님의 "통계적 충실도만으로는 부족하다"와 부딪힌다).
  - **(다) 공동 연구로 실제 사기 자료를 얻는다**: 유일하게 "실제 + 사기 + 거래열"이 되는 길. 시기와 조건이 내 손 밖이다.
- 권고: **(가)를 먼저 거른다.** 생성기 없이 실제 표만으로 할 수 있는 CPU 측정 — (i) 계좌별 거래열의 길이 분포(고객별 생성 틀이 서는가), (ii) 계좌 이력 특징만의 탐지기 대 상대방·그래프 쪽 특징을 더한 탐지기(구조의 값), (iii) 한 특징만으로 얻는 성능(규칙 하나가 지배하는가) — 을 등록하고 잰다. 통과하면 그때 기준 생성기 학습(GPU)을 따로 등록한다. (다)는 필요한 자료의 조건(사기 라벨, 상대방 ID, 고객별 거래열)을 교수님께 전달할 수 있게 정리해 둔다.
- 내려받기에는 사용자 승인이 필요하다(Kaggle 계정 필요). 이 문서 시점에 받은 자료는 없다.

## 5. 미확인

- BankSim·PaySim·Berka의 열과 규모(기억에 의한 항목), IBM 자금세탁 자료의 열 구성·이용 조건·계좌별 거래 수 분포, MBD의 열 구성·이용 조건, Age·Leaving에 가맹점 ID가 없다는 것.
- 자금세탁 자료나 Handbook 시뮬레이터를 쓴 **생성** 논문이 있는지(찾아보지 않았다).
- 이더리움 피싱 계정 자료 등 다른 암호자산 자료, 2026년에 새로 공개된 자료(검색 1건으로는 실제 자료를 찾지 못했다 — 없다는 증명은 아니다).

## 출처 (직접 읽은 것)

- Garuti et al., Diffusion Transformers for Tabular Data Time Series Generation — arXiv 2504.07566
- Kwon et al., Seq2Synth: Benchmarking Temporal Fidelity in Synthetic Sequential Tabular Data — arXiv 2607.15606
- Altman et al., Realistic Synthetic Financial Transactions for Anti-Money Laundering Models — arXiv 2306.16424
- Osin et al., EBES: Easy Benchmarking for Event Sequences — arXiv 2410.03399
- Mollaev et al., Multimodal Banking Dataset: Understanding Client Needs through Event Sequences — arXiv 2409.17587
- Elmougy, Liu, Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics — arXiv 2306.06108
- Fraud Detection Handbook, Transaction data simulator — https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html
