# How Answer Document Count and Placement Affect Multi-Document QA

**앱:** https://litm-gold-copies.streamlit.app

인공지능특강 기말 프로젝트의 웹사이트. 문서 20장 중 정답 문서의 개수(1–3장)와 자리를 바꾸면 모델의 정확도가 어떻게 달라지는지 보여 준다.

## 실행 (명령 3개)

Python 3.11 이상. 이 폴더에서:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

브라우저에서 http://localhost:8501 을 연다. Windows에서는 `.venv\Scripts\pip`, `.venv\Scripts\streamlit`으로 바꿔 친다.

## 화면

- **직접 해 보기**: 실험에 쓴 질문 500개 중 하나와 정답 문서의 개수 · 자리(실험한 12가지)를 고르면, 문서 20장의 배치와 모델 답, 채점 결과가 나온다. 「다른 모델로 해 보기」를 펼치면 모델에 들어가는 prompt 전체가 나오고, 다른 모델의 답을 붙여 넣어 채점할 수 있다.
- **결과**: 두 모델(Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3)의 정확도 그림.

문서 배치, prompt, 채점은 앱이 그 자리에서 계산한다. 모델 답은 실험 때 저장한 Qwen 답이다(7B 모델은 이 서버에서 돌리지 못한다). 저장한 답 6,000개(12조건 × 500)를 앱의 채점 함수로 다시 채점하면 실험 점수와 모두 같다.

화면의 자리는 1부터, 파일 이름(`k2_pos0-19` 등)의 자리는 0부터 센다. 화면 글은 `texts.md`에서 고친다.

## data/

| 파일 | 내용 |
|---|---|
| `nq-open-20docs_500q.jsonl.gz` | 저자 데이터(2,655문제)에서 seed 0으로 뽑은 500문제와 문서 20장씩 |
| `question_ids_seed0_n500.json` | 500문제 목록 |
| `qa.prompt` | 저자 prompt 그대로 |
| `runs/qwen2.5-7b-instruct/` | 12조건 × 500문제의 Qwen 답 |
| `figures/` | 결과 그림 2장 |

`make_bundle.py`는 원래 작업 폴더에서 `data/`를 다시 만드는 스크립트다.

## 출처와 라이선스

- 데이터와 prompt, 채점 규칙: [nelson-liu/lost-in-the-middle](https://github.com/nelson-liu/lost-in-the-middle) @ `29b8a6d`, MIT License (Copyright (c) 2023 Nelson Liu). 전문은 `data/LICENSE_lost-in-the-middle`. 질문은 NaturalQuestions-Open, 문서는 Wikipedia 문단이다.
- 논문: Nelson F. Liu et al. "Lost in the Middle: How Language Models Use Long Contexts." TACL, 2024.
