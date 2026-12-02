### 2.4 팀 텍스트 근거 (`encode_texts()`)

최종 방법은 김동윤이 만든 문장 세 묶음을 CLIP 텍스트 인코더로 임베딩해서 쓴다. 2.3절의 `encode_texts()`를 그대로 불렀다.

- **스타일 설명 60개** : 스타일마다 화풍을 묘사한 문장 4개다("An image of theatrical chiaroscuro and dramatic diagonal movement." 같은 것).
- **대표 화가 문장 90개** : 스타일마다 잘 알려진 화가 6명을 "a Baroque painting in the style of Rembrandt" 꼴로 적었다.
- **작가 이름 문장** : 메타데이터에 있는 작가 이름 639개를 세 가지 틀("a fine-art painting by …" 등)에 넣고 평균 냈다. 이 벡터를 클래스 이름, 스타일 설명, 가장 가까운 대표 화가 문장 2개와 비교한 값이 작가별 스타일 근거가 된다.

레이블과 파일명 앞의 스타일 폴더는 읽지 않는다. 브랜치에서 저장한 임베딩이 float16이라 여기서도 float16으로 맞췄다. 그래야 브랜치 실행과 숫자가 똑같이 나온다. 작가 이름 문장은 한 번에 넣으면 메모리가 1 GB 넘게 필요해서 256개씩 나눠 넣었다.
