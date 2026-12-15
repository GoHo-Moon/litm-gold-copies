"""기말 프로젝트 웹사이트 (Streamlit, Claude 작성 · 2026-12-15 한 페이지로 다시 씀).

위에서 아래로 세 칸: 질문 → 직접 해 보기(정답 문서의 개수와 자리를 고르면 모델 답과 채점) → 결과 그림.
문서 배치 · prompt · 채점은 이 자리에서 계산한다. 모델 답만 실험 때 저장한 것을 읽는다 (7B 모델은 이 서버에서 못 돌린다).
화면의 자리는 1부터, 코드와 파일 이름(k2_pos0-19 등)은 0부터 센다.
화면 글은 texts.md에 있다.

실행:  streamlit run app.py
"""
import gzip
import html
import json
import string
from pathlib import Path

import regex  # 저자 코드가 re 대신 regex 패키지를 써서 똑같이 맞춘다
import streamlit as st

HERE = Path(__file__).parent
DATA = HERE / "data"  # make_bundle.py가 만든 사본. 앱은 이 폴더만 읽는다
N_DOCS = 20
FIRST_QID = 813  # 처음 열었을 때 보이는 질문 (자리에 따라 답이 갈리는 예)

PLACES = {  # 정답 문서 장수 → {화면 이름: 자리(0부터)}. 실험한 12가지
    1: {"가운데": [9], "맨 앞": [0], "맨 끝": [19], "5번째": [4], "15번째": [14]},
    2: {"가운데": [9, 10], "양끝": [0, 19], "앞 + 가운데": [0, 9], "가운데 + 끝": [9, 19], "5 + 15번째": [4, 14]},
    3: {"가운데": [8, 9, 10], "앞 + 가운데 + 끝": [0, 9, 19]},
}


# ---------- 입력 만들기: run_generation.py의 두 함수를 torch 없이 옮긴 것

def place_gold_copies(ctxs, positions):
    gold = [c for c in ctxs if c["isgold"]][0]
    distractors = [c for c in ctxs if not c["isgold"]]      # 19개, 검색 순위 높은 순
    out = list(distractors[: N_DOCS - len(positions)])     # 사본 수만큼 꼴찌부터 뺀다
    for p in sorted(positions):
        out.insert(p, gold)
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


# ---------- 읽기

def load_texts():
    # "## 이름표" 아래 줄들이 그 칸의 글
    texts, key = {}, None
    for line in (HERE / "texts.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            key = line[3:].strip()
            texts[key] = []
        elif key:
            texts[key].append(line)
    return {k: "\n".join(v).strip() for k, v in texts.items()}


@st.cache_data
def load_examples():
    ids = json.loads((DATA / "question_ids_seed0_n500.json").read_text())["question_ids"]
    with gzip.open(DATA / "nq-open-20docs_500q.jsonl.gz", "rt") as f:
        examples = {ex["qid"]: ex for ex in map(json.loads, f)}
    return ids, examples, (DATA / "qa.prompt").read_text().rstrip("\n")


@st.cache_data
def load_answers(positions):
    name = f"k{len(positions)}_pos" + "-".join(map(str, positions))  # 예: [0, 19] → k2_pos0-19
    with open(DATA / "runs/qwen2.5-7b-instruct" / f"{name}.jsonl") as f:
        return {r["qid"]: r["response"] for r in map(json.loads, f)}


# ---------- 그리기

def strip_html(ctxs):
    # 문서 20장 띠. 칸에 마우스를 올리면 문서 제목이 나온다
    cells = "".join(
        f'<div style="flex:1;text-align:center;font-size:11px;color:#888" title="{html.escape(c["title"])}">'
        f'<div style="height:38px;border-radius:3px;margin-bottom:3px;background:{"#ffc400" if c["isgold"] else "#d9d9d4"}"></div>'
        f"{i + 1}</div>" for i, c in enumerate(ctxs))
    return f'<div style="display:flex;gap:3px">{cells}</div>'


def mark(text, needles):
    # 정답 글자를 노랗게 칠한다 (판정은 best_subspan_em이 따로 한다)
    pattern = "|".join(regex.escape(html.escape(n)) for n in sorted(needles, key=len, reverse=True))
    return regex.sub(pattern, lambda m: f'<mark style="background:#ffe27a">{m[0]}</mark>', html.escape(text),
                     flags=regex.IGNORECASE)


def show_answer(response, answers):
    line = first_line(response)
    right = best_subspan_em(line, answers) == 1
    st.html(f'<div style="font-size:17px;line-height:1.6">{mark(line, answers)}</div>')
    color, label = ("green", T["맞음"]) if right else ("red", T["틀림"])
    st.markdown(f":{color}-badge[{label}]  " + T["정답"].format(answers=", ".join(answers)))


# ---------- 화면

T = load_texts()
st.set_page_config(page_title="Answer Document Count and Placement", layout="centered")
ids, examples, template = load_examples()

st.header(T["제목"])
st.caption(T["과목 줄"])
st.markdown(f"##### {T['질문']}")

st.subheader(T["해 보기 제목"], divider="gray")
st.caption(T["해 보기 설명"])
qid = st.selectbox(T["질문 고르기"], ids, index=ids.index(FIRST_QID), format_func=lambda q: examples[q]["question"])
k = st.segmented_control(T["개수 고르기"], list(PLACES), format_func=lambda n: f"{n}장", default=1, required=True)
place = st.segmented_control(T["자리 고르기"], list(PLACES[k]), default="가운데", required=True, key=f"place{k}")
ex, positions = examples[qid], PLACES[k][place]
ctxs = place_gold_copies(ex["ctxs"], positions)
st.html(strip_html(ctxs))
st.caption(T["띠 설명"])

with st.container(border=True):
    st.caption(T["모델 답 제목"])
    show_answer(load_answers(positions)[qid], ex["answers"])
    st.caption(T["채점 설명"])

with st.expander(T["다른 모델 제목"]):
    st.caption(T["다른 모델 설명"])
    st.code(build_prompt(template, ex["question"], ctxs), language=None, height=220, wrap_lines=True)
    pasted = st.text_area(T["답 붙여 넣기"])
    if pasted.strip():
        show_answer(pasted, ex["answers"])

st.subheader(T["결과 제목"], divider="gray")
st.markdown(T["결과 문장"])
for col, fig in zip(st.columns(2), ("qwen", "mistral")):
    col.image(str(next((DATA / "figures").glob(f"figsum_{fig}_*.png"))))
st.caption(T["결과 설명"])
st.caption(T["출처"])
