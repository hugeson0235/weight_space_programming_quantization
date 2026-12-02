# Exp5 양자화 + Weight-Space Programming 실험 계획

질문: 양자화로 망가진 기존 정책 네트워크를, LLM이 정수 가중치를 직접 고쳐서 되살릴 수 있는가.

## 결정 (2026-12-01)

| 항목 | 결정 | 이유 |
|---|---|---|
| 대상 | 논문 Exp5, MinAtar Breakout·Seaquest·Asterix, 600→32→32→6 tanh (20,486개) | Exp1의 17k 네트워크는 게임 코드가 공개되지 않음. Exp5는 환경(`minatar==1.0.15`)과 가중치(`hand.npz`)가 공개됨 |
| 기준 | Astra가 쓴 `hand.npz` | PPO 체크포인트는 공개되지 않음 |
| 평가 | 1,000판, softmax 샘플링, sticky 0.1, 최대 10,000스텝, 시드 0 (숨은 평가) | 판 수·샘플링·sticky·스텝 상한은 논문 Exp5 채점과 같음. 평가 시드는 논문에 없어 우리가 정함 (논문의 "seed"는 PPO 기준선의 학습 시드) |
| 재현 판정 | \|우리 − 논문\| ≤ 2 × √(SE우리² + SE논문²) | |
| 양자화 | 텐서별 대칭 PTQ, 6개 텐서 전부. 스케일 = max\|w\|/qmax | |
| 비트 수 | int16~int2 스윕 뒤, 세 게임 모두 확실히 떨어지는 가장 높은 비트 수 → **int8** | |
| 편집 모델 | `gpt-6-astra`, Responses API | 논문과 같은 모델 |
| 편집 규칙 | 같은 int 격자와 스케일 안에서만. 원본 fp32와 논문 답변은 보여 주지 않음 | 원본 복원 편법 방지 |

## 두 가지 조건

**A. 원샷 (논문 Exp4·Exp5 조건).** 도구 없음, 피드백 없음, 답 한 번. effort `xhigh`. 프롬프트 = 게임 규칙·MinAtar 소스 + 정수와 스케일 + fp32 점수와 양자화 점수. 답의 `edits` 블록을 정수 격자에 적용.

**B. 세션 (논문 Exp8 조건, 기존 모델 가중치 수정).** 2026-12-01 사용자 결정.
- 하나의 대화를 이어감 (Responses API `previous_response_id`), 40턴마다 새 대화로 인계 (notes.md, pass 기록, 현재 편집 전달).
- effort `max`. 매 답에 설명 필수 (없으면 실행하지 않고 돌려보냄, 연속 2회까지).
- Python 샌드박스: `load`/`load_original`/`save_edit`, 최대 300회, 1회 900초. macOS `sandbox-exec`(Linux는 `bwrap`)로 네트워크 차단, 프로젝트 폴더(원본 fp32, `.env`) 읽기 차단, 작업 폴더만 쓰기 허용. 샌드박스 인터프리터에는 minatar가 없음.
- `save_edit` 거절: 텐서 전체를 상수배하는 수정만 (사용자 결정. 입력층·출력층 수정은 허용).
- forward pass: play (`original`/`edited`/`both`, both는 같은 에피소드로 짝 비교, 최대 256판) 또는 read (지정 입력의 logits·확률·은닉 활성값, 최대 1,024개). 연습 시드는 숨은 평가와 분리.
- **종료: 편집이 숨은 평가에서 fp32의 90% 이상에 닿으면 종료** (forward pass마다 편집이 바뀌었으면 검사). 상한은 pass 50, 실행당 $40.
- 5 pass마다 그 시점의 편집을 숨은 평가로 기록 (`checkpoints/pass_KK.json`).
- 최종 = 마지막에 저장된 편집 (최고 선택 없음).

## 실행

```
python3 -m venv .venv && .venv/bin/pip install --no-deps minatar==1.0.15 && .venv/bin/pip install numpy openai pytest
python3 -m venv ~/.cache/wsp_exp5/sandbox-venv && ~/.cache/wsp_exp5/sandbox-venv/bin/pip install numpy scipy sympy pandas networkx scikit-learn
.venv/bin/python scripts/exp5_fetch.py           # 공개 가중치·프롬프트·논문 점수 → data/exp5
.venv/bin/python scripts/exp5_reproduce.py       # 1단계: 논문 점수 재현
.venv/bin/python scripts/exp5_quant_sweep.py     # 2단계: 비트 수 스윕
.venv/bin/python scripts/exp5_recover.py --rounds 1   # 조건 A: 원샷
.venv/bin/python scripts/exp5_session.py --game seaquest   # 조건 B: Exp8식 세션
```

`OPENAI_API_KEY`는 환경 변수, 저장소의 `.env`(커밋 금지), Colab Secrets 순서로 찾는다. 샌드박스 인터프리터 경로는 `WSP_SANDBOX_PYTHON`으로 바꿀 수 있다.
코드는 `src/wsp_lab/quantwsp/`에 있다. 인터페이스는 `contracts.py`, 기본값은 `settings.py` 한 곳에 모여 있다.

## 논문과 다른 점

- Exp8의 Python 커널은 변수가 유지되는 커널이었다. 여기서는 실행마다 새 프로세스이고 작업 폴더의 파일만 유지된다.
- Exp8은 Codex CLI로 돌렸다. 여기서는 Responses API를 직접 부른다.
- 종료 조건(90% 도달 시 종료)은 우리 설계다. 논문은 pass를 다 쓸 때까지 진행했다.
