"""기말 프로젝트 웹사이트 프로토타입 (Streamlit, 2026-12-08 Claude 작성).

하는 일: 질문 하나와 정답 문서 자리를 고르면
  - 문서 20개가 어떻게 놓이는지
  - 모델에 실제로 들어가는 글(프롬프트)
  - 그 조건으로 이미 돌린 실험의 모델 답 (있으면)
을 보여 준다. 모델을 여기서 돌리지는 않는다 (7B는 무거워서). 저장된 실험 결과를 읽기만 한다.

실행:  streamlit run app.py
"""
import csv
import gzip
import json
import string
from pathlib import Path

import regex  # 저자 코드가 re 대신 regex 패키지를 써서 똑같이 맞춘다
import streamlit as st

HERE = Path(__file__).parent
BUNDLE = HERE / "data"  # make_bundle.py가 만든 사본. 앱은 이 폴더만 읽는다
DATA = BUNDLE / "nq-open-20docs_500q.jsonl.gz"  # 500문제만, 줄마다 "qid"
TEMPLATE = BUNDLE / "qa.prompt"
QIDS = BUNDLE / "question_ids_seed0_n500.json"
N_DOCS = 20

SCORES = BUNDLE / "scores/qwen2.5-7b-instruct"
ANALYSIS = BUNDLE / "analysis"

MODELS = {  # 결과 탭에 나란히 놓는 모델: 화면 이름 → 모델 폴더 이름 (bootstrap json 위치를 정한다)
    "Qwen2.5-7B": "qwen2.5-7b-instruct",
    "Mistral-7B-v0.3": "mistral-7b-instruct-v0.3",
}

CONDITIONS = {  # 실험 12가지: 이름 → 정답 문서 자리 (0부터 셈)
    "정답 1개 · 자리 0 (맨 앞)": [0],
    "정답 1개 · 자리 4": [4],
    "정답 1개 · 자리 9 (가운데)": [9],
    "정답 1개 · 자리 14": [14],
    "정답 1개 · 자리 19 (맨 끝)": [19],
    "정답 2개 · 가운데 9, 10": [9, 10],
    "정답 2개 · 양끝 0, 19": [0, 19],
    "정답 2개 · 0, 9": [0, 9],
    "정답 2개 · 9, 19": [9, 19],
    "정답 2개 · 4, 14": [4, 14],
    "정답 3개 · 가운데 8, 9, 10": [8, 9, 10],
    "정답 3개 · 0, 9, 19": [0, 9, 19],
}

D1_CONDITIONS = {  # 추가 조건: 이름 → (조건 이름, 방해 문서 1등 D1의 자리). 정답은 늘 자리 9에 1장
    "기준 · D1 자리 0 (k1_pos9)": ("k1_pos9", [0]),  # 정답 1개 · 자리 9와 같은 배치. D1은 원래 자리 0에 있다
    "D1 2장 · 자리 0, 19 (k1_pos9_d1at0-19)": ("k1_pos9_d1at0-19", [0, 19]),
    "D1 3장 · 자리 0, 10, 19 (k1_pos9_d1at0-10-19)": ("k1_pos9_d1at0-10-19", [0, 10, 19]),
}
D1_GOLD = [9]


# ---------- run_generation.py와 같은 규칙 (그 파일의 세 함수를 torch 없이 옮긴 것)

def place_gold_copies(ctxs, positions):
    gold = [c for c in ctxs if c["isgold"]][0]
    distractors = [c for c in ctxs if not c["isgold"]]      # 19개, 검색 순위 높은 순
    out = list(distractors[: N_DOCS - len(positions)])     # 사본 수만큼 꼴찌부터 뺀다
    for p in sorted(positions):
        out.insert(p, gold)
    return out


def place_with_top1_copies(ctxs, gold_positions, top1_positions):
    # 정답은 gold_positions에, 방해 문서 1등(D1)은 top1_positions 자리마다 똑같이 넣는다.
    # 예) 정답 [9], D1 [0, 19] → 2등부터 17개만 남기고 0번에 D1, 9번에 정답, 19번에 D1을 끼운다 → 20개
    gold = [c for c in ctxs if c["isgold"]][0]
    distractors = [c for c in ctxs if not c["isgold"]]      # 19개, 검색 순위 높은 순
    top1 = distractors[0]                                  # 방해 문서 1등
    out = list(distractors[1:][: N_DOCS - len(gold_positions) - len(top1_positions)])  # 순위 낮은 것부터 빠진다
    inserts = [(p, gold) for p in gold_positions] + [(p, top1) for p in top1_positions]
    for p, doc in sorted(inserts, key=lambda x: x[0]):     # 작은 자리부터 끼워야 최종 자리가 정확히 p가 된다
        out.insert(p, doc)
    return out


def build_prompt(template, question, ctxs):
    lines = [f"Document [{i + 1}](Title: {c['title']}) {c['text']}" for i, c in enumerate(ctxs)]
    return template.format(question=question, search_results="\n".join(lines))


# ---------- 채점: experiment/score.py의 세 함수를 그대로 옮긴 것 (저자 metrics.py · evaluate_qa_responses.py 규칙)

def normalize_answer(s):
    # 순서: 소문자로 → 문장부호 빼기 → a/an/the 빼기 → 띄어쓰기 한 칸으로
    # 예: "The Wilhelm Röntgen." → "the wilhelm röntgen." → "the wilhelm röntgen"
    #     → " wilhelm röntgen" → "wilhelm röntgen"
    def remove_articles(text):
        # \b = 단어 경계. "the"는 빠지지만 "theory" 안의 the는 안 빠진다
        return regex.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        # split()이 공백·줄바꿈을 다 잘라 내고, " ".join이 한 칸으로 다시 붙인다
        return " ".join(text.split())

    def remove_punc(text):
        # string.punctuation = !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~ (영어 문장부호 32개)
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def best_subspan_em(prediction, ground_truths):
    # 정답 후보가 여러 개일 수 있다 (예: ["Wilhelm Conrad Röntgen", "Röntgen"]).
    # 하나라도 모델 답 안에 통째로 들어 있으면 1점, 하나도 없으면 0점.
    # "subspan" = 모델 답이 길어도, 정답이 그 안의 한 토막이기만 하면 된다는 뜻
    pred = normalize_answer(prediction)
    for gt in ground_truths:
        if normalize_answer(gt) in pred:
            return 1.0
    return 0.0


def first_line(response):
    # 저자 evaluate_qa_responses.py와 똑같이: 첫 줄바꿈 앞까지만 남긴다.
    # 저자 주석 요지: 안 자르면 모델이 문서를 길게 베껴 쓰기만 해도 정답이 우연히 들어가 점수를 얻는다.
    return response.split("\n")[0].strip()


# ---------- 읽기 (한 번만 읽고 캐시)

@st.cache_data
def load():
    ids = json.loads(QIDS.read_text())["question_ids"]
    examples = {}
    with gzip.open(DATA, "rt") as f:
        for line in f:
            ex = json.loads(line)
            examples[ex["qid"]] = ex
    template = TEMPLATE.read_text().rstrip("\n")
    return ids, examples, template


@st.cache_data(ttl=60)  # 실험이 도는 중이라 1분마다 다시 읽는다
def load_answers(cond_file, model_dir="qwen2.5-7b-instruct"):
    path = BUNDLE / "runs" / model_dir / cond_file
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["qid"]: r for r in map(json.loads, f)}


@st.cache_data(ttl=60)
def load_scores(cond_file):
    # experiment/score.py가 만든 문제별 점수 (em_first = 첫 줄 기준, 본 결과)
    path = SCORES / cond_file.replace(".jsonl", ".csv")
    if not path.exists():
        return {}
    with open(path) as f:
        return {int(r["qid"]): r for r in csv.DictReader(f)}


def latest(folder, pattern):
    found = sorted(folder.glob(pattern))
    return found[-1] if found else None


def boot_dir(model_dir):
    # bootstrap.py와 같은 규칙: Qwen은 analysis/ 바로 아래, 다른 모델은 analysis/<모델 폴더>/
    return ANALYSIS if model_dir == "qwen2.5-7b-instruct" else ANALYSIS / model_dir


def verdict(ci):
    # 차이의 95% CI가 0의 어느 쪽에 있는가
    if ci[0] > 0:
        return "0보다 위"
    if ci[1] < 0:
        return "0보다 아래"
    return "0을 걸침"


def cond_file(positions):
    return f"k{len(positions)}_pos" + "-".join(map(str, positions)) + ".jsonl"


def acc_cell(v):
    return f"{v['acc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]" if v else "—"


def diff_cell(v):
    return f"{v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] · {verdict(v['ci'])}" if v else "—"


def touches_d1(comp):
    # 방해 문서 1등 조건이 들어간 비교인가 (기존 비교 표와 추가 조건 표를 가른다)
    return any("_d1at" in c for c in comp["plus"] + comp["minus"])


def grid_html(positions, top1=()):
    def color(i):
        return "#ffe600" if i in positions else "#4a7fd6" if i in top1 else "#cfcfca"
    cells = "".join(
        f'<div style="flex:1;aspect-ratio:1/1.5;border-radius:2px;background:{color(i)}"></div>'
        for i in range(N_DOCS))
    nums = "".join(f'<div style="flex:1;text-align:center;font-size:11px;color:#888">{i}</div>' for i in range(N_DOCS))
    return f'<div style="display:flex;gap:3px">{cells}</div><div style="display:flex;gap:3px">{nums}</div>'


# ---------- 화면

st.set_page_config(page_title="정답 문서 개수와 자리", layout="wide")
st.title("같은 정답 문서를 한 번 더 넣으면, 모델이 더 잘 찾을까?")
st.caption("인공지능특강 기말 프로젝트 · Lost in the Middle (Liu et al., 2024) 후속 실험")

ids, examples, template = load()
tab_intro, tab_try, tab_result = st.tabs(["소개", "직접 해 보기", "결과"])

with tab_intro:
    st.markdown(
        "**질문.** Lost in the Middle은 정답 문서 1개의 자리만 바꿨고, 가운데에 있을 때 정확도가 가장 낮았다. "
        "같은 정답 문서를 2개로 늘리면 어떻게 될까? 그 2개를 어디 두느냐도 중요할까?\n\n"
        "**방법.** NaturalQuestions-Open 질문 500개마다 Wikipedia 문서 20개(정답 1 + 방해 19)를 주고 "
        "Qwen2.5-7B-Instruct가 답을 쓰게 한다. 정답 문서의 개수(1–3)와 자리만 바꾼 12가지 조건을 비교한다. "
        "같은 12가지 조건을 Mistral-7B-Instruct-v0.3으로도 돌렸다(결과 탭). "
        "사본을 하나 넣을 때마다 검색 순위가 가장 낮은 방해 문서를 하나 빼서, 문서는 늘 20개다."
    )
    for name, pos in CONDITIONS.items():
        st.markdown(f"<div style='font-size:14px;margin-top:8px'>{name}</div>", unsafe_allow_html=True)
        st.markdown(grid_html(pos), unsafe_allow_html=True)
    st.caption("노란 칸 = 정답 문서, 회색 칸 = 방해 문서. 데이터·프롬프트: nelson-liu/lost-in-the-middle @ 29b8a6d.")

with tab_try:
    left, right = st.columns([1, 2])
    with left:
        qid = st.selectbox(
            "질문 고르기 (실험에 쓴 500문제)", ids,
            format_func=lambda q: f"{q}번 · {examples[q]['question']}")
        options = {name: (cond_file(pos), pos, []) for name, pos in CONDITIONS.items()}  # 이름 → (답 파일, 정답 자리, D1 자리)
        for key, top1 in list(D1_CONDITIONS.values())[1:]:  # 기준은 「정답 1개 · 자리 9」와 같아서 뺀다
            options[f"정답 1개 · 자리 9 + 방해 1등 {len(top1)}장 ({', '.join(map(str, top1))})"] = (key + ".jsonl", D1_GOLD, top1)
        fname, positions, top1 = options[st.radio("정답 문서 자리", list(options))]
    ex = examples[qid]
    ctxs = place_with_top1_copies(ex["ctxs"], positions, top1) if top1 else place_gold_copies(ex["ctxs"], positions)
    prompt = build_prompt(template, ex["question"], ctxs)
    with right:
        st.markdown(grid_html(positions, top1), unsafe_allow_html=True)
        if top1:
            st.caption("노란 칸 = 정답 문서, 파란 칸 = 방해 문서 1등(D1, 검색 점수가 가장 높은 방해 문서)의 사본")
        st.markdown(f"**질문:** {ex['question']}  \n**정답:** {', '.join(ex['answers'])}")
        rec = load_answers(fname).get(qid)
        if rec:
            st.markdown("**모델(Qwen2.5-7B)의 답:**")
            st.info(rec["response"])
            sc = load_scores(fname).get(qid)
            if sc:
                st.markdown("**채점 (첫 줄 기준):** " + ("✅ 맞음" if float(sc["em_first"]) == 1 else "❌ 틀림"))
            st.caption(f"입력 {rec['prompt_tokens']} 토큰 · 답 {rec['new_tokens']} 토큰 · {rec['sec']}초")
        else:
            st.warning("이 문제·조건은 아직 실험을 안 돌렸다 (또는 도는 중).")
        st.markdown("**문서 20개**")
        st.dataframe(
            [{"자리": i, "정답 문서": "✅" if c["isgold"] else "",
              **({"방해 1등": "🔷" if i in top1 else ""} if top1 else {}), "제목": c["title"]}
             for i, c in enumerate(ctxs)],
            hide_index=True, width="stretch", height=420)
        with st.expander(f"모델에 들어가는 글 전체 보기 ({len(prompt):,}자)"):
            st.text(prompt)
        pasted = st.text_area("**직접 채점해 보기** — 위 「모델에 들어가는 글」을 아무 LLM에 넣고 나온 답을 붙여 넣으면, "
                              "실험과 같은 방식(첫 줄 기준 best-subspan EM)으로 채점한다.")
        if pasted.strip():
            line = first_line(pasted)
            st.markdown("**채점 (첫 줄 기준):** "
                        + ("✅ 맞음" if best_subspan_em(line, ex["answers"]) == 1 else "❌ 틀림"))
            st.caption(f"채점한 첫 줄: {line}")

with tab_result:
    boots = {}  # 모델 이름 → (bootstrap json 경로, 내용). 모델마다 가장 최근 것
    for model, folder in MODELS.items():
        path = latest(boot_dir(folder), "bootstrap_*.json")
        if path:
            boots[model] = (path, json.loads(path.read_text()))
    if boots:
        first = next(iter(boots.values()))[1]
        st.markdown(f"**정확도** (문제 {first['n_questions']}개, 첫 줄 기준 best-subspan EM, "
                    f"paired bootstrap {first['n_boot']:,}번으로 95% CI)")
        rows = []
        for name, pos in CONDITIONS.items():
            key = cond_file(pos)[:-6]
            row = {"조건": name}
            for model, (_, boot) in boots.items():
                row[model] = acc_cell(boot["conditions"].get(key))
            rows.append(row)
        st.dataframe(rows, hide_index=True, width="stretch", height="content")  # 12줄이 스크롤 없이 다 보이게
        st.markdown("**비교** (차이의 95% CI가 통째로 0보다 위나 아래면 우연으로 보기 어렵다)")
        rows = []
        for comp, c in first["comparisons"].items():
            if touches_d1(c):  # 방해 1등 비교는 아래 추가 조건 묶음에
                continue
            row = {"비교": comp}
            for model, (_, boot) in boots.items():
                row[model] = diff_cell(boot["comparisons"].get(comp))
            rows.append(row)
        st.dataframe(rows, hide_index=True, width="stretch")
        fig3 = latest(ANALYSIS, "fig3_models_*.png")  # 두 모델을 나란히 그린 그림 (figures_models.py)
        if fig3:
            st.image(str(fig3))
        if "Qwen2.5-7B" in boots:  # fig1·fig2는 Qwen만 그린 그림 (figures.py)
            c1, c2 = st.columns(2)
            for col, kind in ((c1, "fig1_position"), (c2, "fig2_conditions")):
                fig = latest(ANALYSIS, f"{kind}_*.png")
                if fig:
                    col.image(str(fig), caption="Qwen2.5-7B")
        sources = " · ".join(f"{model} {path.name}" for model, (path, _) in boots.items())
        st.caption(f"출처: {sources} · 그림은 자리를 1부터 센다 (자리 0 = 1번째 문서).")

        # ---- 추가 조건: 방해 문서 1등(D1) 반복 (run_generation.py의 place_with_top1_copies)
        st.divider()
        st.subheader("추가 조건: 방해 문서 1등(D1) 반복")
        st.markdown("정답 문서는 자리 9에 1장 그대로 둔다. D1 = 검색 점수가 가장 높은 방해 문서(원래 자리 0). "
                    "D1 사본을 하나 넣을 때마다 검색 순위가 가장 낮은 방해 문서를 하나 빼서, 문서는 늘 20개다. "
                    "D1 2장 조건은 기준과 자리 19만 다르다.")
        for name, (_, top1) in D1_CONDITIONS.items():
            st.markdown(f"<div style='font-size:14px;margin-top:8px'>{name}</div>", unsafe_allow_html=True)
            st.markdown(grid_html(D1_GOLD, top1), unsafe_allow_html=True)
        st.caption("노란 칸 = 정답 문서, 파란 칸 = D1, 회색 칸 = 그 밖의 방해 문서.")
        st.markdown("**정확도** (위와 같은 방식)")
        rows = []
        for name, (key, _) in D1_CONDITIONS.items():
            row = {"조건": name}
            for model, (_, boot) in boots.items():
                row[model] = acc_cell(boot["conditions"].get(key))
            rows.append(row)
        st.dataframe(rows, hide_index=True, width="stretch")
        st.markdown("**미리 정한 비교**")
        rows = []
        for comp, c in first["comparisons"].items():
            if not touches_d1(c):
                continue
            row = {"비교": comp}
            for model, (_, boot) in boots.items():
                row[model] = diff_cell(boot["comparisons"].get(comp))
            rows.append(row)
        st.dataframe(rows, hide_index=True, width="stretch")
        st.markdown("**읽는 법.** '2장 − 기준'의 95% CI가 통째로 0보다 아래면 해가 된다고 본다. "
                    "여섯 칸 모두 0을 걸쳐서 500문제로는 해를 검출하지 못했다. 해가 없다는 뜻은 아니다.  \n"
                    "**한계.** 이 차이에는 같은 문서의 반복과, 관련도 높은 방해 문서가 맨 끝에 오는 효과가 섞여 있다.")
        explore_path = latest(ANALYSIS, "explore_d1_*.json")
        if explore_path:
            explore = json.loads(explore_path.read_text())["models"]
            st.markdown("**결과를 본 뒤 고른 비교(탐색)** — 미리 정한 비교가 아니다. "
                        "두 조건은 자리 19 한 칸만 다르다(정답 사본 / D1 사본).")
            rows = []
            for comp in explore[MODELS[next(iter(boots))]]:
                row = {"비교": comp}
                for model in boots:
                    row[model] = diff_cell(explore.get(MODELS[model], {}).get(comp))
                rows.append(row)
            st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(f"출처: {sources}" + (f" · 탐색 {explore_path.name}" if explore_path else ""))
    else:
        st.info("아직 채점·bootstrap 결과가 없다.")
