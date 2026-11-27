# 탐색 스크립트 (Validation만 사용)

최종 방법을 정하기 전에 돌린 스크립트들이다. PC의 임시 작업 폴더에서 실행해서 경로가 절대 경로로 박혀 있다. 그대로 다시 돌리려면 경로를 고쳐야 한다.
최종 결과에 쓰인 코드는 `scripts/refine_code.py`, `meta_code.py`, `sweep.py`이고, 여기 있는 것은 기록용이다.

| 파일 | 내용 |
|---|---|
| `explore1~3.py` | baseline 재현, 작가 순도, zero-shot 점수가 softmax(100·cos) 확률임을 확인 |
| `explore4~6.py` | 작가 풀링, Sinkhorn 균형, 개념 log-mean-exp, 이미지 프로토타입 EM |
| `explore7~9.py`, `explore17.py` | 제목 속 연도 분석, 연도 정규분포 / KDE |
| `explore10~14.py`, `explore20.py`, `explore24.py` | kNN 전파, 균형 목표, 가중치 격자, 작가 kNN, 작가 단위 통계 |
| `explore13.py`, `explore15~16b.py` | 작가 이름 프롬프트 ("a painting by …", "a {style} painting by …") |
| `explore18.py` | 이미지·텍스트 임베딩 centering |
| `explore21~23.py` | 제목 임베딩, 템플릿 18개, DCLIP 스타일 문장 |
| `enc_all.py` | 작가·제목 문장을 `encode_texts()`로 임베딩 (`text_cache/`, git 제외) |
| `refine_code_with_title.py` | 제목 프로토타입을 넣었던 이전 버전 설명 (`results/sweep_title.csv`) |
