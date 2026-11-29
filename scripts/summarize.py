"""Summarize saved measurements and attach the report to the executed notebook."""
import csv
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED

from build_notebook import THEMES

RESULTS = Path("results")
FINAL = RESULTS / "clip_refinement_w11"


def records(file):
    with file.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize():
    path = Path("AILAB_w11_vfinal.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["metadata"]["w11"]["test_evaluated"]
    rounds = int(notebook["metadata"]["w11"]["selected_round"][1:])
    score = json.loads((FINAL / "final_score.json").read_text())
    test = records(FINAL / "test_comparison.csv")
    measured = records(FINAL / "test_summary.csv")
    val = records(FINAL / "validation_per_seed.csv")
    assert len(test) == 5
    assert abs(score["test_bacc"] - mean(float(row["Your Method"]) for row in test)) < 1e-8
    assert abs(score["improvement_pp"] - mean(float(row["Improvement (pp)"]) for row in test)) < 1e-8
    trials = []
    for number in range(1, rounds + 1):
        tested = records(RESULTS / f"v{number}" / "validation_candidates.csv")
        scores = [max(float(row["Validation bAcc (%)"]) for row in tested if int(row["Seed"]) == seed)
                  for seed in range(42, 47)]
        trials.append((number, len(tested), mean(scores)))
    val_score = mean(float(row["Balanced Accuracy"]) for row in val if row["Method"] == "Your Method") * 100
    assert abs(val_score - trials[-1][2]) < 1e-7
    summary = {row["Method"]: row for row in measured}
    comparison = [
        "| Seed | Vanilla CLIP | CGPR | 제안 방법 | 더 강한 기준 대비 (%p) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in test:
        comparison.append(f"| {row['Seed']} | {float(row['Vanilla CLIP']):.2f}% | "
                          f"{float(row['CGPR']):.2f}% | {float(row['Your Method']):.2f}% | "
                          f"{float(row['Improvement (pp)']):+.2f} |")
    qualitative = []
    for example in records(FINAL / "qualitative_examples.csv"):
        filename = example["filename"].rsplit("/", 1)[-1]
        status = "정분류" if example["case"] == "correct" else "오분류"
        qualitative.append(f"- **{status}** · {example['author']}, {filename}. 실제 {example['truth']}, "
                           f"예측 {example['prediction']}, 보정 전 CLIP 확신도 {100*float(example['clip_confidence']):.1f}%.")
    test_mean, gain = score["test_bacc"], score["improvement_pp"]
    test_sd = float(summary["Your Method"]["Test bAcc std (%)"])
    target = "70% 목표에 도달했다." if test_mean >= 70 else f"70% 목표에 {70-test_mean:.2f}%p 못 미쳤다."
    trial_count = sum(n for _, n, _ in trials)
    report = "\n".join([
        "## 6. Results Report", "",
        "### 방법과 설계", "",
        "Vanilla CLIP은 화풍명과 작품 사이의 zero-shot 유사도를 사용한다. CGPR은 시각 k-NN 중 "
        "개념 구절을 공유하는 연결을 남기고, 불확실한 작품의 점수를 이웃과 혼합한다. "
        "제안 후보는 개념 사전의 스타일별 집계, 작가별 투표, 동일 작가 내부 및 작가 간 그래프, "
        "의사 레이블 프로토타입, 새 시각 프롬프트와 메타데이터 텍스트를 별도로 비교했다. "
        "작품 제목은 파일의 화풍 디렉터리를 제거한 뒤 추출했다. 작가 및 제목 신호는 동결 CLIP으로 "
        "인코딩했다. 평가 풀의 관측 특징만 사용해 보정하고, 레이블은 평가와 설정 선택에 사용했다.",
        "",
        "### Validation 실험", "",
        f"{rounds}단계에서 시드·설정 조합 {trial_count:,}개를 평가했다. "
        f"첫 선택의 평균 Balanced Accuracy는 {trials[0][2]:.2f}%였고 최종 선택은 {val_score:.2f}%였다. "
        "시드마다 동일한 고정 분할과 기준선을 사용하고 Validation 점수가 가장 높은 설정을 고정했다. "
        "각 단계의 실제 수치는 앞 절의 표와 저장된 후보별 CSV에 기록했다.",
        "",
        "### 최종 Test", "",
        "설정이 고정된 뒤 제공된 Test 셀을 한 번 실행했다. 시드별 개선폭은 Vanilla CLIP과 CGPR 중 더 높은 점수를 기준으로 계산했다.",
        "",
        *comparison, "",
        f"**제안 방법 평균 {test_mean:.2f}% ± {test_sd:.2f}%**, **평균 개선폭 {gain:+.2f}%p**. {target} "
        "표준편차는 다섯 작가 분할 사이의 표본 표준편차다.",
        "",
        "### 정성 분석", "",
        "위 그림은 seed 42의 제공 썸네일에서 보정 전 CLIP 확신도가 가장 높은 정분류와 오분류를 보여준다.",
        "",
        *qualitative, "",
        "작가 집계는 비슷한 작품이 여러 점 있을 때 약한 개별 신호를 보완할 수 있다. "
        "한 작가가 여러 화풍을 사용하거나 표현이 인접한 화풍과 겹칠 때는 작가 합의가 오히려 개별 작품의 단서를 약화시킬 수 있다. "
        "썸네일 두 점은 이 조건을 살펴보기 위한 예시이며 전체 오류의 대표 표본으로 해석하기 어렵다.",
        "",
    ])
    cell = next(cell for cell in notebook["cells"] if "".join(cell["source"]).startswith("## 6. Results Report"))
    cell["source"] = report.splitlines(keepends=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    (FINAL / "results_report.md").write_text(report, encoding="utf-8", newline="\n")
    with ZipFile("w11_final_artifacts.zip", "w", compression=ZIP_DEFLATED) as archive:
        archive.write(path, path.name)
        for item in sorted(FINAL.iterdir()):
            if item.is_file():
                archive.write(item, item.as_posix())
    english = [
        "# Week 11 - CLIP Style Refinement", "",
        f"Final balanced accuracy **{test_mean:.2f}%**. Mean gain over the stronger baseline **{gain:+.2f} pp**.",
        f"Final Validation balanced accuracy **{val_score:.2f}%**. Test was evaluated once using the frozen Validation selection.",
        "MyUBAI used NumPy 1.26.4 and SciPy 1.15.3 in an isolated single-thread numerical environment.",
        "", "## Validation search", "",
        "| Version | Approach | Seed-config evaluations | Selected mean bAcc |",
        "| --- | --- | ---: | ---: |",
        *(f"| v{i} | {THEMES[i]} | {n:,} | {s:.2f}% |" for i,n,s in trials),
        "", "## Saved outputs", "",
        "- [Executed notebook](AILAB_w11_vfinal.ipynb)",
        "- [Final per-seed comparison](results/clip_refinement_w11/test_comparison.csv)",
        "- [Results Report](results/clip_refinement_w11/results_report.md)",
        "",
    ]
    Path("README.md").write_text("\n".join(english), encoding="utf-8", newline="\n")
    print(f"{trial_count} trials, Validation {val_score:.3f}%, Test {test_mean:.3f}% +/- {test_sd:.3f} pp, gain {gain:+.3f} pp")


if __name__ == "__main__":
    summarize()
