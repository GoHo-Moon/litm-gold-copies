# 정답 문서 개수와 자리 — 웹사이트

**앱:** https://litm-gold-copies.streamlit.app

인공지능특강 기말 프로젝트. Lost in the Middle(Liu et al., 2024)은 정답 문서 1개의 자리만 바꿨다. 이 프로젝트는 같은 정답 문서를 1–3개로 늘리고 그 자리를 바꾼 12가지 조건에서 정확도가 어떻게 달라지는지 본다(NQ-Open 500문제, 문서 20개, Qwen2.5-7B-Instruct와 Mistral-7B-Instruct-v0.3). 정답 대신 방해 문서 1등을 반복한 추가 조건 2가지도 있다.

## 실행 (명령 3개)

Python 3.11 이상이 필요하다(streamlit 1.68의 요구). 이 폴더에서:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

브라우저에서 http://localhost:8501 을 연다. Windows에서는 `.venv\Scripts\pip`, `.venv\Scripts\streamlit`으로 바꿔 친다.

앱이 읽는 파일은 모두 `data/`에 들어 있어서 이 폴더만 복사해도 뜬다. 인터넷은 `pip install`에만 쓴다.

Streamlit Community Cloud에 올릴 때는 main file을 `app.py`로, Advanced settings의 Python version을 3.12(로컬에서 확인한 버전)로 고른다.

## 사이트가 보여 주는 것

탭 4개는 발표 순서와 같다. 화면의 자리는 1부터 센다(그림과 같게). 코드 이름(`k2_pos0-19` 등)은 0부터다.

- **배경 (LitM)**: Lost in the Middle이 잰 것(문서 20장 중 정답 문서 1장의 자리를 바꾸면 정확도가 U자). 학습이 아니라 이미 학습된 모델의 추론 실험이라는 점.
- **방법과 데이터**: 고정한 것 / 바꾼 것 / 잰 것, 12가지 조건의 문서 배치(노란 칸 = 정답 문서), 채점과 95% CI 설명, 데이터 예시 한 문제.
- **실험**: 실험에 쓴 500문제 중 하나와 조건 하나(12가지 + 방해 문서 1등 반복 2가지)를 고르면,
  - 문서 20장의 배치를 실험 코드(`run_generation.py`)와 같은 규칙으로 그 자리에서 만든다(사본 하나를 넣을 때마다 검색 순위가 가장 낮은 방해 문서 하나를 뺀다).
  - 모델에 들어가는 prompt 전체를 보여 준다.
  - 그 문제·조건에서 Qwen2.5-7B-Instruct가 실험 때 쓴 답과 채점 과정(채점하는 첫 줄, 정답 문자열이 맞은 곳, 판정, em_full과 다르면 그 사실)을 보여 준다.
  - **직접 채점해 보기**: 그 prompt를 아무 LLM에 넣고 나온 답을 붙여 넣으면, 실험과 같은 방식(첫 줄 기준 best-subspan EM)으로 그 자리에서 채점한다.
- **결과**: 정답 문서 장수 k=1 → 2 → 3 순서로 그림 한 장(왼쪽 Qwen, 오른쪽 Mistral)과 그 k의 비교(차이와 95% CI, paired bootstrap)를 보여 준다.
  - **추가 조건: 방해 문서 1등(D1) 반복**: 정답은 10번째에 1장 그대로 두고, 검색 점수가 가장 높은 방해 문서를 1·20번째(2장) 또는 1·11·20번째(3장)에 넣은 조건. 두 모델의 정확도, 미리 정한 비교 3개, 결과를 본 뒤 고른 비교(탐색) 1개.
  - 펼치기 칸: 12조건 전체 표, 비교 8개 전체, 예전 그림 2장, 한계.

## 화면 글 고치기

화면에 나오는 글(제목, 설명, 탭·버튼 이름 등)은 모두 `texts.md`에 있다. `## 이름표` 아래 글만 고치면 되고, 규칙은 그 파일 맨 위에 있다. GitHub 웹에서 고쳐 commit하면 Streamlit Cloud가 1–2분 뒤 다시 띄운다. 조건 이름과 표의 열 이름은 자리 숫자와 묶여 있어서 `app.py`에 있다.

## 모델은 사이트에서 돌리지 않는다

7B 모델은 GPU가 있어야 돌아서, 사이트는 실험 때 저장한 답(`data/runs/`)과 채점·bootstrap 결과를 읽어서 보여 준다. 사이트에서 새로 계산하는 것은 문서 배치, prompt, 붙여 넣은 답의 채점이다. 채점 함수(`normalize_answer`, `best_subspan_em`, `first_line`)는 실험의 `score.py`에서 그대로 옮겼고, 저장된 Qwen 답 7,000개(14조건 × 500)를 이 함수로 다시 채점하면 실험의 점수와 모두 같다.

## data/ 안에 있는 것

| 파일 | 원본 (`작업파일/` 기준) |
|---|---|
| `nq-open-20docs_500q.jsonl.gz` | `lost-in-the-middle/qa_data/20_total_documents/nq-open-20_total_documents_gold_at_0.jsonl.gz`(2,655문제)에서 500문제만 뽑은 것. 각 줄에 `qid`(원본 파일의 줄 번호, 0부터)를 붙였다 |
| `qa.prompt` | `lost-in-the-middle/src/lost_in_the_middle/prompts/qa.prompt` 그대로 |
| `LICENSE_lost-in-the-middle` | `lost-in-the-middle/LICENSE` 그대로 |
| `question_ids_seed0_n500.json` | `experiment/question_ids_seed0_n500.json` (500문제 목록, seed 0) |
| `runs/qwen2.5-7b-instruct/k*_pos*.jsonl` | `experiment/runs/qwen2.5-7b-instruct/` 14조건(12 + 방해 1등 반복 `k1_pos9_d1at…` 2) × 500줄 |
| `scores/qwen2.5-7b-instruct/*.csv` | `experiment/scores/qwen2.5-7b-instruct/` 문제별 채점 |
| `analysis/bootstrap_*.json`, `analysis/mistral-7b-instruct-v0.3/bootstrap_*.json` | `experiment/analysis/`의 같은 자리, 모델마다 이름순 마지막 것 |
| `analysis/explore_d1_*.json` | `experiment/analysis/`, 이름순 마지막 것 (결과를 본 뒤 고른 비교) |
| `analysis/fig*.png` | `experiment/analysis/`의 figk1_en·figk2_en·figk3_en(`figures_by_k.py`, 결과 탭 본문)과 fig2·fig3(예전 그림), 종류마다 이름순 마지막 것 |

## data/ 다시 만들기

원래 작업 폴더 안에서(이 폴더 옆에 `../experiment`와 `../lost-in-the-middle`이 있을 때):

```bash
python3 make_bundle.py
```

원본은 읽기만 하고, `data/`를 지운 뒤 위 표대로 다시 채운다. 표준 라이브러리만 쓴다.

## 출처와 라이선스

- 질문·문서 데이터와 prompt: [nelson-liu/lost-in-the-middle](https://github.com/nelson-liu/lost-in-the-middle) @ commit `29b8a6d`. 이 저장소는 MIT License(Copyright (c) 2023 Nelson Liu)이며, 그 전문을 `data/LICENSE_lost-in-the-middle`에 함께 넣었다. 질문은 NaturalQuestions-Open에서, 문서는 Wikipedia 문단에서 온 것이다.
- 논문: Nelson F. Liu et al. "Lost in the Middle: How Language Models Use Long Contexts." TACL, 2024.
- 모델 답: Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3으로 실험 때 생성한 것.

제출용으로 복사할 때 `.venv/`, `__pycache__/`, `streamlit.log`는 빼도 된다.
