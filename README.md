# DataGeneration

고객별 카드 거래열을 사기 라벨과 함께 생성하는 연구의 코드와 기록이다. 과제는 사기 탐지이고, 자료는 공개된 IBM 카드 거래 시뮬레이션 자료(TabFormer 자료)의 2013년 1년치다.

결과와 그 해석은 이 파일에 적지 않는다. 아래 문서를 본다.

## 어디에 무엇이 있는가

| 위치 | 내용 |
|---|---|
| `study1_state_first/` | 지금 연구(2026-11-27 – ). 실험마다 폴더 하나에 `PROTOCOL.md`(실험 전 등록)와 `RESULTS.md`가 있다. 본 실험은 `card_place_v1/` |
| `study1_state_first/scripts/` | 지금 연구의 실행 스크립트 |
| `docs/RESEARCH_DECISIONS.md` | 날짜순 결정 기록. 모델 변경이나 새 실험 전에 먼저 읽는다 (`AGENTS.md`) |
| `docs/ibm_*`, `docs/fraud_*`, `docs/rare_state_persistence_v1/` 등 | 2026-11-07 – 11-27의 기록: 자료 준비, 출발점 모델의 보완 단계, 한 번 연 2013 시험 구간 |
| `benchmarks/` | 공용 코드. 카드·장소 기억 층은 `argn_place_state.py`(TabularARGN 쪽)와 `rtf_card_state.py`(REaLTabFormer 쪽), 사기 탐지 평가는 `fraud_utility.py` |
| `scripts/` | 2026-11의 실행 스크립트 |
| `tests/` | 남아 있는 공용 코드의 테스트 |

## 들어 있지 않은 것

원자료, 준비된 표, 학습된 가중치, 생성 표, 행 단위 점수 파일은 이 저장소에 올리지 않는다. 실행 산출물은 `artifacts/` 아래에 두며 git에서 제외한다.

## 이전 연구

2026-11-07 이전의 코드와 기록(TabDiff 기반 CoF-SeqGen, CS-SAF, Sparkov 자료의 TabularARGN 실험)은 2026-12-21에 현재 상태에서 지웠다. git 이력에는 그대로 있고, 마지막으로 모두 들어 있는 커밋은 `ef012ce`다. 내역은 `docs/RESEARCH_DECISIONS.md`의 2026-12-21 항목에 있다.
