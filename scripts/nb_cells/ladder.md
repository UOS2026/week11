### 4.2 우리가 해 본 실험 (Validation만 사용)

아래 셀은 `custom_refine()`의 구성 요소를 하나씩 켜 가며 Validation balanced accuracy를 다시 계산한다. 이어서 최종 설정 주변에서 값 하나씩만 바꿔 본 민감도 표와, EM이 레이블 없이 추정한 스타일별 연도를 보여 준다.
이 셀은 `custom_refine()`을 직접 부르고 `refine_and_save()`는 쓰지 않는다. 그래서 위에서 저장한 Validation 결과와 아티팩트는 바뀌지 않는다. Test 레이블은 읽지 않는다.
