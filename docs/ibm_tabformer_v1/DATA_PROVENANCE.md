# IBM/TabFormer 원본 자료의 출처 확인 (2026-11-26)

등록 문서([PROTOCOL.md](PROTOCOL.md))와 실행 기록은 고치지 않는다. 이 문서는 그동안 적혀 있지 않던 원본 자료의 출처를 뒤늦게 확인해 남기는 기록이다. 새 학습·생성·평가 없음, 봉인 test 미열람.

## 확인한 것

| 항목 | 값 |
|---|---|
| 공개 저장소 | https://github.com/IBM/TabFormer |
| 저장소 안의 경로 | `data/credit_card/transactions.tgz` (Git LFS) |
| 저장소에 등록된 값(LFS 포인터, `main`·`master` 두 가지 모두) | sha256 `e9f589a0958f40d60f81b1a2e8428db86e00c05755caf44fb055827976c0efa2`, 278,576,638바이트 |
| 서버의 압축 파일 | `workspace/data/ibm_tabformer_raw/transactions.tgz`, 278,576,638바이트, 함께 저장된 `transactions.tgz.sha256`의 값이 위와 같음 |
| 압축을 푼 파일 | `card_transaction.v1.csv`, 2,354,626,737바이트, sha256 `68c438319cf27614d5564b7b520814036f0d7e087b3a17d8c15081848e0f02de`([PROFILE.json](PROFILE.json)의 `raw_sha256`) |
| 서버에 놓인 때 | 2026-11-08 11:58 KST (압축 안의 CSV 수정 시각은 2020-10-28) |

판단: 서버의 압축 파일은 위 공개 저장소의 파일과 **내용이 같다**(체크섬·크기 일치).

## 확인하지 못한 것

- 내려받은 경로. 서버의 `download.log`는 0바이트이고 내려받기 명령이 스크립트·문서 어디에도 남아 있지 않다. 그 저장소에서 직접 받았는지 같은 파일을 다른 곳에서 받았는지는 가를 수 없다.
- 서버의 압축 파일 체크섬을 이번에 다시 계산하지는 않았다. 2026-11-08에 함께 저장된 체크섬 파일의 값과 크기를 저장소의 값과 맞춰 본 것이다.
- 자료의 이용 조건(라이선스)은 이 기록에서 확인하지 않았다.

## 확인 방법

- 저장소의 LFS 포인터: `https://raw.githubusercontent.com/IBM/TabFormer/main/data/credit_card/transactions.tgz` (및 `master`)를 읽어 `oid sha256`과 `size`를 얻었다. 자료 본문은 내려받지 않았다.
- 서버: 원본 폴더의 파일 목록과 `transactions.tgz.sha256`을 읽었다(읽기만).

## 자료 설명에 쓸 문장

IBM/TabFormer 카드 거래 자료(Altman 2019의 시뮬레이터로 만든 합성 자료, Padhi et al. 2021과 함께 공개; 고객 2,000명, 거래 약 2,440만 건). 공개 저장소 github.com/IBM/TabFormer의 `data/credit_card/transactions.tgz`와 체크섬이 같은 파일을 썼다.
