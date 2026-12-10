"""website/data/ 를 다시 만든다 (2026-12-10 Claude 작성).

app.py가 읽는 파일만 ../experiment 와 ../lost-in-the-middle 에서 복사한다. 원본은 읽기만 한다.
큰 질문 파일(2,655문제)은 실험에 쓴 500문제만 뽑고, 각 줄에 "qid"(원본 파일의 줄 번호)를 붙인다.

실행 (website/ 폴더에서):  python3 make_bundle.py
"""
import gzip
import json
import shutil
from pathlib import Path

HERE = Path(__file__).parent
WORK = HERE.parent  # 작업파일/
OUT = HERE / "data"

LITM = WORK / "lost-in-the-middle"  # nelson-liu/lost-in-the-middle @ 29b8a6d
EXP = WORK / "experiment"
QA = LITM / "qa_data/20_total_documents/nq-open-20_total_documents_gold_at_0.jsonl.gz"
QIDS = EXP / "question_ids_seed0_n500.json"


def latest(folder, pattern):
    return sorted(folder.glob(pattern))[-1]  # app.py와 같은 규칙: 이름순 마지막


# 1) 복사할 파일 목록: (원본, data/ 안의 자리). 다 모은 뒤에 복사해서, 원본이 없으면 data/를 건드리기 전에 멈춘다
copies = [
    (LITM / "src/lost_in_the_middle/prompts/qa.prompt", "qa.prompt"),
    (LITM / "LICENSE", "LICENSE_lost-in-the-middle"),
    (QIDS, QIDS.name),
]
copies += [(p, f"runs/qwen2.5-7b-instruct/{p.name}")  # 모델 답 12조건 + 방해 1등 반복 2조건(k1_pos9_d1at…). 「직접 해 보기」는 Qwen 답만 보여 준다
           for p in sorted((EXP / "runs/qwen2.5-7b-instruct").glob("k*_pos*.jsonl"))
           if not p.name.endswith(".meta.jsonl")]
copies += [(p, f"scores/qwen2.5-7b-instruct/{p.name}")  # 문제별 채점도 Qwen 것만 쓴다
           for p in sorted((EXP / "scores/qwen2.5-7b-instruct").glob("*.csv"))]
boot_qwen = latest(EXP / "analysis", "bootstrap_*.json")
boot_mistral = latest(EXP / "analysis/mistral-7b-instruct-v0.3", "bootstrap_*.json")
explore = latest(EXP / "analysis", "explore_d1_*.json")  # 결과를 본 뒤 고른 비교 (두 모델 함께)
copies += [
    (boot_qwen, f"analysis/{boot_qwen.name}"),
    (boot_mistral, f"analysis/mistral-7b-instruct-v0.3/{boot_mistral.name}"),
    (explore, f"analysis/{explore.name}"),
]
# 그림은 종류마다 이름순 마지막 것 (방해 1등 조건은 그림에 없다)
#   figk1_en·figk2_en·figk3_en = 결과 탭 본문 (figures_by_k.py, 두 모델 나란히, 글자 전부 영어). figk*_models_*는 시안이라 안 쓴다
#   fig2 = Qwen 12조건, fig3 = 두 모델 12조건 (결과 탭의 펼치기 칸 안)
figs = [latest(EXP / "analysis", f"{kind}_*.png")
        for kind in ("figk1_en", "figk2_en", "figk3_en", "fig2_conditions", "fig3_models")]
copies += [(fig, f"analysis/{fig.name}") for fig in figs]

missing = [str(src) for src, _ in copies + [(QA, "")] if not src.exists()]
if missing:
    raise SystemExit("원본이 없다:\n" + "\n".join(missing))
runs = [dst for _, dst in copies if dst.startswith("runs/")]
assert len(runs) == 14 and sum("_d1at" in r for r in runs) == 2, "12조건 + 방해 1등 2조건이어야 한다"

# 2) data/ 를 비우고 다시 채운다 (data/ 는 이 스크립트가 만든 사본뿐)
if OUT.exists():
    shutil.rmtree(OUT)
for src, dst in copies:
    (OUT / dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, OUT / dst)

# 3) 500문제만 뽑기. 줄 번호가 qid다 (app.py와 실험 코드의 규칙)
wanted = set(json.loads(QIDS.read_text())["question_ids"])
n = 0
with gzip.open(QA, "rt") as fin, \
        gzip.GzipFile(OUT / "nq-open-20docs_500q.jsonl.gz", "wb", mtime=0) as fout:  # mtime=0: 다시 만들어도 같은 바이트
    for qid, line in enumerate(fin):
        if qid in wanted:
            fout.write((json.dumps({"qid": qid, **json.loads(line)}, ensure_ascii=False) + "\n").encode())
            n += 1
assert n == len(wanted) == 500, n

print(f"data/ 완료: 파일 {len(copies) + 1}개, 질문 {n}개")
print(f"  bootstrap = {boot_qwen.name}, mistral-7b-instruct-v0.3/{boot_mistral.name}, 탐색 = {explore.name}")
print(f"  그림 = {', '.join(fig.name for fig in figs)}")
