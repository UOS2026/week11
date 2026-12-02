# AI Lab #11 — Refining CLIP's Zero-Shot Predictions (WikiArt)

제출 파일: [`submission/AILAB_w11_2021440014_김명준.ipynb`](submission/AILAB_w11_2021440014_김명준.ipynb) (실행 결과 + Results Report 포함). 마감 2026-12-03 (목) 14:00.

## 최종 모델 선택 (2026-12-02, Validation 평균으로만)

팀원 브랜치의 방법을 Validation balanced accuracy(seed 5개 평균)로 비교했다. 브랜치마다 개발 중에 Test를 돌려 본 적은 있지만 선택에는 쓰지 않았다.

| 후보 (브랜치) | Val 평균 | 가장 나쁜 seed | 비고 |
|---|---:|---:|---|
| Vanilla CLIP / CGPR | 43.12 / 43.42 | | baseline |
| 김명준 (kmj) | 59.54 | 57.41 | |
| 김동윤 v13 (dongyun) | 65.57 | 64.06 | seed별 설정 |
| 박소연 (soyeon, 이전 제출본) | 66.53 | 63.72 | `scripts/soyeon_v1/`, `final/soyeon_v1/` |
| 조명희 V2 → V5 (myeonghee) | 68.82 → 69.70 | | |
| 조명희 V2 seed별 설정 | 69.96 | 67.67 | |
| **조명희 V6, 과제 데이터만** | **69.92** | **67.99** | **최종** |
| 조명희 V5 / V6 + 연대표 | 70.13 / 70.23 | | 사조별 연도 구간 숫자 표 = 허용 입력 밖이라 제외 |

규칙: 허용 입력만 쓰는 후보 중 평균이 1등에서 0.1 %p 안인 것 → 가장 나쁜 seed가 높은 것.

## 최종 결과 (이 노트북에서 Test 한 번)

| Seed | Vanilla CLIP | CGPR | **Ours (V6)** | stronger baseline 대비 |
|---|---:|---:|---:|---:|
| 42 | 46.74 | 47.22 | **73.92** | +26.69 |
| 43 | 46.67 | 46.97 | **71.95** | +24.98 |
| 44 | 46.98 | 47.76 | **70.47** | +22.72 |
| 45 | 46.81 | 47.16 | **71.52** | +24.36 |
| 46 | 47.29 | 47.80 | **72.20** | +24.39 |
| 평균 ± std | 46.90 ± 0.25 | 47.38 ± 0.38 | **72.01 ± 1.25** | **+24.63 %p** |

Validation: Ours 69.92 ± 1.38 (stronger baseline 대비 +26.32 %p). V2~V6의 Validation은 이 노트북에서 다시 계산해서 명희 브랜치 기록과 소수점 끝까지 같음을 확인했다.

## 방법 요약

`custom_refine()` ([scripts/refine_code.py](scripts/refine_code.py))은 `team_refine()` ([scripts/team_lib.py](scripts/team_lib.py))을 부른다. 학습 없음, 레이블 미사용.

- V2: 박소연의 작가 투표 + 균형 + 제목 연도 EM에 작가 작품 수 가중을 더하고, 김동윤의 스타일 설명 점수를 더한 설정과 3:1로 섞음
- V3: 작가 이름 문장 × 대표 화가 문장 근거 (애매한 그림일수록 세게)
- V4: 각 작가를 뺀 다른 작가 기준 스타일 근거, V5: 클래스 비율 보정
- V6: 같은 작가 그림을 제목 연도순으로 앞뒤 시기 예측 전달 + 다른 EM과의 차이 보정
- 텍스트(스타일 설명 60, 대표 화가 문장 90, 작가 이름 문장 639×3)는 노트북의 `encode_texts()`로 임베딩 ([scripts/team_text.py](scripts/team_text.py))
- 설정: [final/team_v6/final_config.json](final/team_v6/final_config.json) (5개 seed 공통)

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `AILAB_w11_updated.ipynb` | 강사 노트북 (수정 없음) |
| `scripts/lab.py`, `harness.py` | 노트북 프로토콜 셀을 그대로 exec해서 노트북과 같은 조건으로 Validation 계산 |
| `scripts/team_text.py`, `team_lib.py`, `refine_code.py` | 노트북에 들어가는 §2.4 텍스트 셀, §2.5 라이브러리 셀(명희 브랜치 함수 원본 그대로), `custom_refine()` |
| `scripts/build_notebook.py`, `finalize.py`, `nb_cells/`, `report.md` | 제출 노트북 빌드 (바뀌는 셀 외에는 강사 노트북과 같음을 assert, FINAL TEST 셀 그대로) |
| `final/team_v6/` | 최종 설정, 브랜치 Validation 기록, Val 전용 실행(`prefinal_run/`), Test 한 번 실행(`run/`) |
| `scripts/soyeon_v1/`, `final/soyeon_v1/` | 이전 제출본(박소연 방법, Val 66.53) 코드와 실행 기록. 경로는 원래 `scripts/`, `final/` 기준 |
| `scripts/archive/`, `results/` | 박소연 브랜치 탐색 스크립트와 Validation 스윕 결과 |
| `submission/` | 최종 실행 노트북 + Results Report |

## 재현 (CPU만 필요)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install "numpy>=1.24,<3" "pandas>=2,<3" "scipy>=1.10,<2" "matplotlib>=3.7,<4" pillow nbconvert ipykernel torch open_clip_torch
```

데이터 파일 두 개를 `data/`에 받은 뒤:

```powershell
.venv\Scripts\python scripts\build_notebook.py final\team_v6\final_config.json final\team_v6\draft_full.ipynb
```

`encode_texts()`가 처음 실행될 때 CLIP ViT-B/32 가중치(약 600MB)를 받는다. 작가 이름 문장은 메모리 때문에 256개씩 나눠 인코딩한다.
