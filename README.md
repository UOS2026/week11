# AI Lab #11 — Refining CLIP's Zero-Shot Predictions (WikiArt)

제출 파일: [`submission/AILAB_w11_2021440014_김명준.ipynb`](submission/AILAB_w11_2021440014_김명준.ipynb) (실행 결과 + Results Report 포함). 마감 2026-12-03 (목) 14:00.

## 최종 결과 (Test는 모든 설정 확정 후 한 번만 평가)

| Seed | Vanilla CLIP | CGPR | **Ours** | stronger baseline 대비 |
|---|---:|---:|---:|---:|
| 42 | 46.74 | 47.22 | **72.93** | +25.71 |
| 43 | 46.67 | 46.97 | **70.35** | +23.38 |
| 44 | 46.98 | 47.76 | **71.69** | +23.93 |
| 45 | 46.81 | 47.16 | **70.76** | +23.59 |
| 46 | 47.29 | 47.80 | **70.47** | +22.67 |
| 평균 ± std | 46.90 ± 0.25 | 47.38 ± 0.38 | **71.24 ± 1.08** | **+23.86 %p** |

Validation: Ours 66.53 ± 2.61, Vanilla 43.12, CGPR 43.42 (seed별 stronger baseline 대비 평균 +22.93 %p).

## 방법 요약

`custom_refine()` ([scripts/refine_code.py](scripts/refine_code.py)) — 작가·연도를 함께 쓰는 transductive EM, 학습 없음, 레이블 미사용.

- 고정 증거: CLIP zero-shot 로그 확률 + 스타일별 개념 구절 10개의 log-mean-exp × 0.25
- 작가 풀링: 같은 작가 그림들의 평균 확률의 로그 × 3 (artist-disjoint 분할이라 한 작가의 작품이 모두 같은 풀에 있음)
- 클래스 균형: Sinkhorn 3번 (스타일별 확률 합을 균등하게)
- EM 5번: 의사 레이블로 이미지 공간 스타일 프로토타입과 스타일별 연도 정규분포(제목 속 연도, 없으면 작가 중앙값)를 다시 추정
- 파일명의 스타일 폴더(정답)는 연도를 뽑기 전에 잘라 냄 ([scripts/meta_code.py](scripts/meta_code.py))
- 설정은 5개 seed 공통 하나: [final/final_config.json](final/final_config.json)

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `AILAB_w11_updated.ipynb` | 강사 노트북 (수정 없음, md5 bb829468…) |
| `scripts/lab.py`, `harness.py` | 노트북 프로토콜 셀(setup, 로더, helper, refiner, harness)을 그대로 exec해서 노트북과 같은 조건으로 Validation 계산 |
| `scripts/refine_code.py`, `meta_code.py` | 노트북에 들어가는 `custom_refine()`과 §2.4 연도 셀 |
| `scripts/sweep.py` | Validation-only 스윕 (`ladder`, `joint` 432개 조합) → `results/sweep_*.csv` |
| `scripts/build_notebook.py`, `finalize.py`, `nb_cells/`, `report.md` | 제출 노트북 빌드 (바뀌는 셀 외에는 강사 노트북과 같음을 assert, FINAL TEST 셀 그대로) |
| `scripts/archive/` | 탐색 스크립트 (작가 이름 프롬프트, 제목 임베딩, 템플릿, kNN 전파, KDE 연도 등 효과 없던 시도 포함) |
| `results/` | 스윕 결과 CSV (Validation만) |
| `final/prefinal_run/` | Test 없이 Validation까지만 실행한 노트북 (스윕 숫자 재현 확인용) |
| `final/run/` | Test를 한 번 평가한 최종 실행 (예측 아티팩트 `results/clip_refinement_w11/*.npz` 포함) |
| `submission/` | 최종 실행 노트북 + Results Report |

## 재현 (CPU만 필요)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install "numpy>=1.24,<3" "pandas>=2,<3" "scipy>=1.10,<2" "matplotlib>=3.7,<4" pillow nbconvert ipykernel
```

데이터 파일 두 개(`ailab_wikiart_clip_vitb32.npz`, `ailab_wikiart_thumbnails.npz`)를 `data/`에 받은 뒤:

```powershell
.venv\Scripts\python scripts\sweep.py ladder
.venv\Scripts\python scripts\build_notebook.py final\final_config.json final\draft_full.ipynb
```

`scripts/archive/`의 텍스트 실험을 다시 돌리려면 `torch`, `open_clip_torch`와 CLIP ViT-B/32 가중치(약 600MB)가 필요하다. 최종 방법은 쓰지 않는다.
