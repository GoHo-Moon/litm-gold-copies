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
copies += [(p, f"runs/qwen2.5-7b-instruct/{p.name}")  # Qwen 답 12조건 (이름에 _d1at가 든 추가 조건은 화면에 없어서 뺀다)
           for p in sorted((EXP / "runs/qwen2.5-7b-instruct").glob("k*_pos*.jsonl"))
           if not p.name.endswith(".meta.jsonl") and "_d1at" not in p.name]
figs = [latest(EXP / "analysis", f"figsum_{m}_*.png") for m in ("qwen", "mistral")]  # figure_summary.py
copies += [(fig, f"figures/{fig.name}") for fig in figs]

missing = [str(src) for src, _ in copies + [(QA, "")] if not src.exists()]
if missing:
    raise SystemExit("원본이 없다:\n" + "\n".join(missing))
runs = [dst for _, dst in copies if dst.startswith("runs/")]
assert len(runs) == 12, "12조건이어야 한다"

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
print(f"  그림 = {', '.join(fig.name for fig in figs)}")
