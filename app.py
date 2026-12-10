"""기말 프로젝트 웹사이트 (Streamlit, 2026-12-08 Claude 작성, 12-11 발표 순서로 탭을 다시 나눔).

탭 4개 (발표 순서와 같다):
  배경 (LitM)     — Lost in the Middle이 잰 것
  방법과 데이터   — 고정한 것 / 바꾼 것 / 잰 것, 데이터 예시, 12조건 배치
  실험            — 질문 하나와 조건 하나를 고르면 문서 20장 배치·prompt·실험 때 모델 답과 채점 과정
  결과            — k=1·2·3 그림과 비교, 방해 문서 1등 반복 조건
모델을 여기서 돌리지는 않는다 (7B는 무거워서). 저장된 실험 결과를 읽기만 한다.
화면의 자리는 1부터 센다 (그림과 같게). 코드 이름(k2_pos0-19 등)은 0부터다.

실행:  streamlit run app.py
"""
import csv
import gzip
import html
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

CONDITIONS = {  # 실험 12가지: 화면 이름(자리 1부터) → 정답 문서 자리 (코드와 같게 0부터)
    "정답 1개 · 1번째 (맨 앞)": [0],
    "정답 1개 · 5번째": [4],
    "정답 1개 · 10번째 (가운데)": [9],
    "정답 1개 · 15번째": [14],
    "정답 1개 · 20번째 (맨 끝)": [19],
    "정답 2개 · 가운데 10, 11번째": [9, 10],
    "정답 2개 · 양끝 1, 20번째": [0, 19],
    "정답 2개 · 1, 10번째": [0, 9],
    "정답 2개 · 10, 20번째": [9, 19],
    "정답 2개 · 5, 15번째": [4, 14],
    "정답 3개 · 가운데 9, 10, 11번째": [8, 9, 10],
    "정답 3개 · 1, 10, 20번째": [0, 9, 19],
}

D1_CONDITIONS = {  # 추가 조건: 화면 이름 → (조건 이름, 방해 문서 1등 D1의 자리, 0부터). 정답은 늘 10번째(자리 9)에 1장
    "기준 · D1 1번째 (k1_pos9)": ("k1_pos9", [0]),  # 정답 1개 · 10번째와 같은 배치. D1은 원래 1번째에 있다
    "D1 2장 · 1, 20번째 (k1_pos9_d1at0-19)": ("k1_pos9_d1at0-19", [0, 19]),
    "D1 3장 · 1, 11, 20번째 (k1_pos9_d1at0-10-19)": ("k1_pos9_d1at0-10-19", [0, 10, 19]),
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
    # experiment/score.py가 만든 문제별 점수 (em_first = 첫 줄 기준, 본 결과 · em_full = 답 전체, 참고용)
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


def pos_text(positions):
    # 화면용: 0부터 센 자리 → "1, 20번째"
    return ", ".join(str(p + 1) for p in positions) + "번째"


def shown(name):
    # bootstrap json의 비교 이름은 자리를 0부터 적었다. 화면에는 1부터 (그림과 같게).
    # 괄호 안 숫자 목록 "(0,19)" → "(1, 20번째)", "19에(" → "20번째에(". 코드 이름 괄호 (k2_pos9-19)는 그대로 둔다
    name = regex.sub(r"\((\d+(?:,\d+)*)\)",
                     lambda m: "(" + pos_text(int(x) for x in m[1].split(",")) + ")", name)
    return regex.sub(r"(\d+)에\(", lambda m: f"{int(m[1]) + 1}번째에(", name)


def acc_cell(v):
    return f"{v['acc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]" if v else "—"


def diff_cell(v):
    return f"{v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] · {verdict(v['ci'])}" if v else "—"


def touches_d1(comp):
    # 방해 문서 1등 조건이 들어간 비교인가 (12조건 비교와 추가 조건 비교를 가른다)
    return any("_d1at" in c for c in comp["plus"] + comp["minus"])


def comp_k(comp):
    # 비교가 어느 k 묶음에 속하는가 = 앞쪽(plus) 조건의 정답 문서 장수. 예: "k2_pos9-10" → 2
    return int(comp["plus"][0][1])


def grid_html(positions, top1=()):
    def color(i):
        return "#ffe600" if i in positions else "#4a7fd6" if i in top1 else "#cfcfca"
    cells = "".join(
        f'<div style="flex:1;aspect-ratio:1/1.5;border-radius:2px;background:{color(i)}"></div>'
        for i in range(N_DOCS))
    nums = "".join(f'<div style="flex:1;text-align:center;font-size:11px;color:#888">{i + 1}</div>' for i in range(N_DOCS))
    return f'<div style="display:flex;gap:3px">{cells}</div><div style="display:flex;gap:3px">{nums}</div>'


def mark(text, needles):
    # 화면용: text 안의 needles를 대소문자 무시하고 노란 형광으로 칠한다 (판정은 best_subspan_em이 따로 한다)
    needles = [n for n in needles if n]
    out = html.escape(text)
    if needles:
        pattern = "|".join(regex.escape(html.escape(n)) for n in sorted(needles, key=len, reverse=True))
        out = regex.sub(pattern, lambda m: f"<mark style='background:#ffd43b'>{m[0]}</mark>", out,
                        flags=regex.IGNORECASE)
    return out.replace("\n", "<br>")


def show_scoring(text, answers, em_first, em_full):
    # 채점 과정: 첫 줄이 어디까지인지 → 정리한 첫 줄에서 정답 문자열을 찾음 → 판정
    line = first_line(text)
    rest = text.split("\n", 1)[1] if "\n" in text else ""
    st.html("<div style='border:1px solid #ddd;border-radius:6px;padding:10px;line-height:1.6'>"
            f"<span style='background:#fff3bf;font-weight:600'>{mark(line, answers)}</span>"
            + (f"<div style='color:#999;margin-top:6px'>{mark(rest, answers)}</div>" if rest.strip() else "")
            + "</div>")
    norm = normalize_answer(line)
    st.html("<div style='font-size:14px;color:#555'>채점에 쓰는 첫 줄 (소문자로 바꾸고 문장부호와 a/an/the를 뺀 것): "
            f"<code>{mark(norm, [normalize_answer(a) for a in answers])}</code></div>")
    st.markdown("**판정:** " + ("첫 줄에 정답 문자열이 있다 → **1**" if em_first == 1 else "첫 줄에 정답 문자열이 없다 → **0**"))
    if em_full != em_first:
        st.markdown(f"참고: 답 전체로 채점하면 {int(em_full)} (em_full). 실험 점수는 첫 줄만 본 {int(em_first)} (em_first).")


# ---------- 화면

st.set_page_config(page_title="Answer Document Count and Placement", layout="wide")
st.title("How Answer Document Count and Placement Affect Multi-Document QA")
st.caption("인공지능특강 기말 프로젝트 · C6210703 문현율")
st.markdown("**질문.** 같은 정답 문서를 한 번 더 넣으면, 모델이 더 잘 찾을까?")

ids, examples, template = load()
tab_bg, tab_method, tab_try, tab_result = st.tabs(["배경 (LitM)", "방법과 데이터", "실험", "결과"])

with tab_bg:
    st.markdown(
        "**Lost in the Middle** (Liu et al., TACL 2024)은 언어 모델에 질문 하나와 Wikipedia 문서 20장을 주고 답을 쓰게 했다. "
        "20장 중 1장만 정답이 들어 있는 문서(정답 문서)이고, 나머지 19장은 검색기가 찾아 온, 정답이 없는 문서(방해 문서)다.\n\n"
        "정답 문서의 자리만 바꿔 가며 정확도를 쟀더니, 맨 앞이나 맨 끝에 있을 때 높고 가운데에 있을 때 낮은 "
        "U자 모양이 나왔다 (U-shaped performance curve).\n\n"
        "이 실험은 모델을 **학습시키지 않는다**. 이미 학습된 모델에 글을 넣고 답을 받는 추론(inference) 실험이다. 이 프로젝트도 같다."
    )
    with st.expander("더 보기: 이 프로젝트가 가져온 것"):
        st.markdown(
            "- 원 논문은 문서 10·20·30장 설정과 key-value retrieval 과제도 했다. 이 프로젝트는 그중 multi-document QA, 문서 20장 설정만 쓴다.\n"
            "- 질문·문서 데이터와 prompt는 저자가 공개한 저장소(nelson-liu/lost-in-the-middle @ 29b8a6d) 그대로다.\n"
            "- 채점도 저자 코드 그대로다 (모델 답의 첫 줄에 정답 문자열이 있는지)."
        )

with tab_method:
    st.markdown("#### 고정한 것")
    st.markdown(
        "- **질문 500개**: NaturalQuestions-Open 2,655문제 중 seed 0으로 뽑은 500문제. 모든 조건에 같은 500문제를 쓴다.\n"
        "- **문서 20장**: 저자 데이터 그대로 (정답 문서 1장 + 검색 순위 순 방해 문서 19장).\n"
        "- **모델에 넣는 글(prompt)**: 저자 `qa.prompt` 그대로.\n"
        "- **모델 2개**: Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3. greedy decoding(do_sample=False), 답은 최대 100 token."
    )
    st.markdown("#### 바꾼 것")
    st.markdown("정답 문서 **사본의 개수(1–3장)와 자리** → 12조건. 사본을 하나 넣을 때마다 검색 순위가 가장 낮은 방해 문서를 하나 빼서, 문서는 늘 20장이다.")
    for name, pos in CONDITIONS.items():
        st.markdown(f"<div style='font-size:14px;margin-top:8px'>{name}</div>", unsafe_allow_html=True)
        st.markdown(grid_html(pos), unsafe_allow_html=True)
    st.caption("노란 칸 = 정답 문서, 회색 칸 = 방해 문서. 숫자 = 문서 순서 (1부터).")
    st.markdown("#### 잰 것")
    st.markdown(
        "- **채점**: 모델 답의 첫 줄에 정답 문자열이 있으면 1, 없으면 0. 조건마다 500문제 평균 = 정확도.\n"
        "- **95% CI**: CI = confidence interval (신뢰구간). 같은 500문제를 다시 뽑는 것을 10,000번 흉내 내서(paired bootstrap) 얻은 범위다. "
        "두 조건의 차이에서 CI 전체가 0보다 위면 \"올랐다\", 0보다 아래면 \"내려갔다\", 0을 걸치면 \"500문제로는 구별 못 했다\"로 읽는다.\n"
        "- **왜 500문제인가**: 시간. 조건 하나(500문제)에 답 생성 시간만 92–107분이 걸렸다 (두 모델, 14조건)."
    )
    st.markdown("#### 데이터 예시 (한 문제)")
    ex0 = examples[ids[0]]
    gold0 = [c for c in ex0["ctxs"] if c["isgold"]][0]
    st.markdown(f"**질문:** {ex0['question']}  \n**정답 문자열:** {', '.join(ex0['answers'])}  \n"
                f"**정답 문서** (문서 20장 중 하나, Wikipedia 문단) — *{gold0['title']}*")
    st.info(gold0["text"])
    with st.expander("나머지 19장 (방해 문서) 제목"):
        st.markdown("\n".join(f"{i + 1}. {c['title']}" for i, c in enumerate(c for c in ex0["ctxs"] if not c["isgold"])))
    with st.expander("자세히: 채점 규칙"):
        st.markdown(
            "저자 코드(`metrics.py`의 best_subspan_em, `evaluate_qa_responses.py`의 첫 줄 자르기)를 그대로 쓴다.\n"
            "1. 모델 답에서 첫 줄바꿈 앞까지만 남긴다 (첫 줄).\n"
            "2. 첫 줄과 정답 문자열을 똑같이 정리한다: 소문자로 → 문장부호 빼기 → a/an/the 빼기 → 띄어쓰기 한 칸으로.\n"
            "3. 정리한 정답 문자열 중 하나라도 정리한 첫 줄 안에 통째로 들어 있으면 1, 아니면 0.\n\n"
            "답 전체를 보는 점수(em_full)도 참고로 따로 냈다. 본 결과는 첫 줄 기준(em_first)이다."
        )
    with st.expander("처음 소개 글"):
        st.markdown(
            "**질문.** Lost in the Middle은 정답 문서 1개의 자리만 바꿨고, 가운데에 있을 때 정확도가 가장 낮았다. "
            "같은 정답 문서를 2개로 늘리면 어떻게 될까? 그 2개를 어디 두느냐도 중요할까?\n\n"
            "**방법.** NaturalQuestions-Open 질문 500개마다 Wikipedia 문서 20개(정답 1 + 방해 19)를 주고 "
            "Qwen2.5-7B-Instruct가 답을 쓰게 한다. 정답 문서의 개수(1–3)와 자리만 바꾼 12가지 조건을 비교한다. "
            "같은 12가지 조건을 Mistral-7B-Instruct-v0.3으로도 돌렸다(결과 탭). "
            "사본을 하나 넣을 때마다 검색 순위가 가장 낮은 방해 문서를 하나 빼서, 문서는 늘 20개다."
        )
    st.caption("데이터·prompt: nelson-liu/lost-in-the-middle @ 29b8a6d (MIT License).")

with tab_try:
    left, right = st.columns([1, 2])
    with left:
        qid = st.selectbox(
            "질문 고르기 (실험에 쓴 500문제)", ids,
            format_func=lambda q: f"{q}번 · {examples[q]['question']}")
        options = {name: (cond_file(pos), pos, []) for name, pos in CONDITIONS.items()}  # 이름 → (답 파일, 정답 자리, D1 자리)
        for key, top1 in list(D1_CONDITIONS.values())[1:]:  # 기준은 「정답 1개 · 10번째」와 같아서 뺀다
            options[f"정답 1개 · 10번째 + 방해 1등 {len(top1)}장 ({pos_text(top1)})"] = (key + ".jsonl", D1_GOLD, top1)
        fname, positions, top1 = options[st.radio("조건 (자리는 1부터)", list(options))]
    ex = examples[qid]
    ctxs = place_with_top1_copies(ex["ctxs"], positions, top1) if top1 else place_gold_copies(ex["ctxs"], positions)
    prompt = build_prompt(template, ex["question"], ctxs)
    with right:
        st.markdown(grid_html(positions, top1), unsafe_allow_html=True)
        st.caption("노란 칸 = 정답 문서" + (", 파란 칸 = 방해 문서 1등(D1, 검색 점수가 가장 높은 방해 문서)의 사본" if top1 else "")
                   + ", 회색 칸 = 방해 문서")
        st.markdown(f"**질문:** {ex['question']}  \n"
                    f"**정답 문자열** (데이터에 적힌 정답. 이 중 하나가 모델 답의 첫 줄에 있으면 1점): {', '.join(ex['answers'])}")
        st.markdown("**입력: 문서 20장** (✅ = 정답 문서: 정답 문자열이 들어 있는 Wikipedia 문단. 모델이 쓴 답과는 다른 것이다)")
        st.dataframe(
            [{"자리": i + 1, "정답 문서": "✅" if c["isgold"] else "",
              **({"방해 1등": "🔷" if i in top1 else ""} if top1 else {}), "제목": c["title"]}
             for i, c in enumerate(ctxs)],
            hide_index=True, width="stretch", height=420)
        gold = [c for c in ctxs if c["isgold"]][0]
        with st.expander(f"정답 문서 본문 보기 ({gold['title']})"):
            st.write(gold["text"])
        with st.expander(f"모델에 들어가는 글 전체 보기 ({len(prompt):,}자)"):
            st.text(prompt)
        rec = load_answers(fname).get(qid)
        if rec:
            st.markdown("**출력: 모델이 쓴 답** (Qwen2.5-7B가 실험 때 쓴 글 전체 · 노란 바탕 = 채점하는 첫 줄 · 형광 = 정답 문자열)")
            sc = load_scores(fname).get(qid)
            if sc:
                show_scoring(rec["response"], ex["answers"], float(sc["em_first"]), float(sc["em_full"]))
            st.caption(f"입력 {rec['prompt_tokens']} 토큰 · 답 {rec['new_tokens']} 토큰 · {rec['sec']}초")
        else:
            st.warning("이 문제·조건은 아직 실험을 안 돌렸다 (또는 도는 중).")
        pasted = st.text_area("**직접 채점해 보기** — 위 「모델에 들어가는 글」을 아무 LLM에 넣고 나온 답을 붙여 넣으면, "
                              "실험과 같은 방식(첫 줄 기준 best-subspan EM)으로 채점한다.")
        if pasted.strip():
            show_scoring(pasted, ex["answers"], best_subspan_em(first_line(pasted), ex["answers"]),
                         best_subspan_em(pasted, ex["answers"]))

with tab_result:
    boots = {}  # 모델 이름 → (bootstrap json 경로, 내용). 모델마다 가장 최근 것
    for model, folder in MODELS.items():
        path = latest(boot_dir(folder), "bootstrap_*.json")
        if path:
            boots[model] = (path, json.loads(path.read_text()))
    if boots:
        first = next(iter(boots.values()))[1]
        explore_path = latest(ANALYSIS, "explore_d1_*.json")
        st.markdown(f"정확도 = 문제 {first['n_questions']}개 중 맞은 비율 (첫 줄 기준 best-subspan EM). "
                    f"괄호 = 95% CI (paired bootstrap {first['n_boot']:,}번). 자리는 1부터 센다. "
                    "비교 = 앞 조건 − 뒤 조건의 차이 [95% CI].")
        # 버튼 하나를 누르면 그 묶음만 보인다
        view = st.segmented_control("볼 결과", ["k = 1", "k = 2", "k = 3", "방해 문서 1등 반복", "전체 표 · 예전 그림",
                                              "한계와 다음 연구"], default="k = 1", required=True)
        TITLES = {"k = 1": "k = 1: 정답 문서 1장, 자리만 바꿈", "k = 2": "k = 2: 같은 정답 문서 2장",
                  "k = 3": "k = 3: 같은 정답 문서 3장"}

        if view in TITLES:
            k = int(view[-1])
            st.subheader(TITLES[view])
            fig = latest(ANALYSIS, f"figk{k}_en_*.png")  # figures_by_k.py: 왼쪽 Qwen, 오른쪽 Mistral
            if fig:
                st.image(str(fig))
                if k > 1:
                    st.caption("파란 점선 = 같은 모델의 k=1 결과 (10번째, 1번째).")
            rows = []
            for comp, c in first["comparisons"].items():
                if touches_d1(c) or comp_k(c) != k:
                    continue
                row = {"비교": shown(comp)}
                for model, (_, boot) in boots.items():
                    row[model] = diff_cell(boot["comparisons"].get(comp))
                rows.append(row)
            st.dataframe(rows, hide_index=True, width="stretch")
            for model, (_, boot) in boots.items():  # 사실 문장: 이 k에서 정확도가 가장 높은·낮은 배치
                accs = {tuple(pos): boot["conditions"][cond_file(pos)[:-6]]["acc"]
                        for pos in CONDITIONS.values() if len(pos) == k}
                hi, lo = max(accs, key=accs.get), min(accs, key=accs.get)
                st.markdown(f"- {model}: 가장 높은 배치 {pos_text(hi)} ({accs[hi]:.3f}), "
                            f"가장 낮은 배치 {pos_text(lo)} ({accs[lo]:.3f})")

        elif view == "방해 문서 1등 반복":  # run_generation.py의 place_with_top1_copies
            st.subheader("추가 조건: 방해 문서 1등(D1) 반복")
            st.markdown("정답 문서는 10번째에 1장 그대로 둔다. D1 = 검색 점수가 가장 높은 방해 문서(원래 1번째). "
                        "D1 사본을 하나 넣을 때마다 검색 순위가 가장 낮은 방해 문서를 하나 빼서, 문서는 늘 20장이다. "
                        "D1 2장 조건은 기준과 20번째 자리만 다르다.")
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
                row = {"비교": shown(comp)}
                for model, (_, boot) in boots.items():
                    row[model] = diff_cell(boot["comparisons"].get(comp))
                rows.append(row)
            st.dataframe(rows, hide_index=True, width="stretch")
            st.markdown("**읽는 법.** '2장 − 기준'의 95% CI가 통째로 0보다 아래면 해가 된다고 본다. "
                        "여섯 칸 모두 0을 걸쳐서 500문제로는 해를 검출하지 못했다. 해가 없다는 뜻은 아니다.  \n"
                        "**한계.** 이 차이에는 같은 문서의 반복과, 관련도 높은 방해 문서가 맨 끝에 오는 효과가 섞여 있다.")
            if explore_path:
                explore = json.loads(explore_path.read_text())["models"]
                st.markdown("**결과를 본 뒤 고른 비교(탐색)** — 미리 정한 비교가 아니다. "
                            "두 조건은 20번째 한 칸만 다르다(정답 사본 / D1 사본).")
                rows = []
                for comp in explore[MODELS[next(iter(boots))]]:
                    row = {"비교": shown(comp)}
                    for model in boots:
                        row[model] = diff_cell(explore.get(MODELS[model], {}).get(comp))
                    rows.append(row)
                st.dataframe(rows, hide_index=True, width="stretch")

        elif view == "전체 표 · 예전 그림":
            st.markdown("**12조건 정확도**")
            rows = []
            for name, pos in CONDITIONS.items():
                key = cond_file(pos)[:-6]
                row = {"조건": name, "코드 (자리 0부터)": key}
                for model, (_, boot) in boots.items():
                    row[model] = acc_cell(boot["conditions"].get(key))
                rows.append(row)
            st.dataframe(rows, hide_index=True, width="stretch", height="content")  # 12줄이 스크롤 없이 다 보이게
            st.markdown("**12조건 사이 비교 8개**")
            rows = []
            for comp, c in first["comparisons"].items():
                if touches_d1(c):
                    continue
                row = {"비교": shown(comp)}
                for model, (_, boot) in boots.items():
                    row[model] = diff_cell(boot["comparisons"].get(comp))
                rows.append(row)
            st.dataframe(rows, hide_index=True, width="stretch")
            st.markdown("**예전 그림: 12조건을 한 장에**")
            fig3 = latest(ANALYSIS, "fig3_models_*.png")  # 두 모델 (figures_models.py)
            if fig3:
                st.image(str(fig3))
            fig2 = latest(ANALYSIS, "fig2_conditions_*.png")  # Qwen만 (figures.py)
            if fig2:
                st.image(str(fig2), caption="Qwen2.5-7B", width=520)

        elif view == "한계와 다음 연구":
            st.markdown(
                "**실험 범위**\n"
                "- 모델은 7B instruct 모델 2개, 데이터는 NQ-Open 500문제 · 문서 20장 한 설정, 지표는 첫 줄 기준 best-subspan EM 하나다.\n"
                "- 정답 문서 자리 조합은 12가지만 봤다.\n\n"
                "**방해 문서 1등 반복 조건 (실행 전에 적어 둔 한계)**\n"
                "- 'D1 2장 − 기준'의 차이에는 같은 문서의 반복과, 관련도 높은 방해 문서가 맨 끝 자리에 오는 효과가 섞여 있다.\n"
                "- 3장 조건은 D1이 정답 바로 뒤(11번째)에 온다.\n"
                "- 정답 문서 자리는 10번째 하나뿐이다.\n\n"
                "**돌리지 않은 조건**\n"
                "- 반복 없이 D1만 맨 끝(20번째)으로 옮긴 통제 조건. 위의 두 효과를 가르는 조건이다."
            )
        sources = " · ".join(f"{model} {path.name}" for model, (path, _) in boots.items())
        st.caption(f"출처: {sources}" + (f" · 탐색 {explore_path.name}" if explore_path else "")
                   + " · 그림: figures_by_k.py (k별), figures_models.py · figures.py (예전 그림)")
    else:
        st.info("아직 채점·bootstrap 결과가 없다.")
