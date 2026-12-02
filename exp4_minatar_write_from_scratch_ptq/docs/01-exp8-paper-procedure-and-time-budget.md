# 논문 Experiment 8은 어떻게 돌았고, 우리는 얼마의 시간으로 해볼 수 있나

2026-11-24 조사. 출처는 저자 로그 저장소 [RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs)(`exp8_math/`)와 블로그, 각 도구 문서다. **[추정]** 표시는 우리가 계산하거나 추론한 값이다.

## 1. 한 줄 결론

- 논문 50 forward 런에서 **학생 모델 생성은 합계 약 9.1시간**이었다. 나머지 약 11시간은 편집 모델(Astra)의 턴과 4.7시간 무응답 대기다.
- **핵심 편집은 forward 30 무렵(시작 후 약 9시간)에 완성**됐고, 그 뒤 약 16 forward는 확인용이었다.
- 우리 계산의 1,464시간은 **HF `generate`, 한 번에 한 문제(batch 1), 초당 20토큰** 기준이다. 저자는 **vLLM으로 묶어 생성**했다. 병목은 GPU 종류보다 생성 방식이다.

## 2. 논문이 실제로 한 것 (50 forward 런, `runs/p50c`)

| 항목 | 값 | 출처 |
| --- | --- | --- |
| 학생 모델 추론 | vLLM, "rented GPU node". GPU 종류와 개수는 공개 안 됨 | `tool_calls.jsonl` 에러 트레이스, 저장소 README |
| 편집 커널 | CPU 전용, 실행 1회 최대 900초 | `message.txt` |
| forward 구성 | 생성 34번 + 읽기 16번. 실패 요청 19번은 예산에서 안 셈 | `tool_calls.jsonl` 집계 |
| 생성 forward 한 번 | 답 평균 176개(중앙값 128), 약 4.3M 토큰, **평균 약 16분**(최대 약 32분) | 같음 |
| 읽기 forward 한 번 | 0.2–1.8초. 실제로는 텍스트 2–14개만 읽음 | 같음 |
| 원본 답 길이 | 평균 약 29–31k 토큰, 88–93%가 32,768에서 잘림 | 같음 |
| forward 세는 법 | 크기와 무관하게 1회. 걸린 시간은 비용에 안 들어감 | `notices/001_pass_size.txt` |

**[추정]** 생성 forward 하나 = 4.3M 토큰 / 약 963초 ≈ 저자 노드에서 초당 약 4,500토큰.

### 언제 무엇을 찾았나

| 시점 | 일어난 일 | 연습 배치 정확도 (원본 → 편집본) |
| --- | --- | --- |
| forward 1 | 원본 96문제 진단 → "틀린 이유는 대부분 반복 루프" | 85/96이 한도에서 잘림 |
| 턴 26 (약 2시간) | 15·19번 레이어에서 루프 방향을 빼는 아이디어 | |
| forward 10 | 강도(alpha) 키우기 | 128문제에서 8.6% → 32.8% |
| forward 20 | 계속 조정 | 8.2% → 48.0% |
| forward 30 (약 9시간) | `down_proj` 열 64개 + alpha6. 사실상 최종 편집 | 64문제에서 10.9% → 54.7% |
| forward 34–50 | 동결한 편집을 반복 확인만 함 | 1,152문제 합산 10.6% → 60.4% |

- 따로 돌린 forward 10 런(`p10c`)의 최종 점수는 MATH-500 12.3%였다. 같은 시점의 50 런보다 낮으므로, 횟수만이 아니라 **편집 모델이 어떤 방향을 잡느냐**에 따라 결과가 갈린다.
- 저자는 문제 수나 출력 토큰 상한을 체계적으로 줄인 실험을 하지 않았다. Gemma 3 270M 후속 실험(8,192토큰, thinking 없음)은 6.8% → 최대 7.7%로 효과가 없었다.
- "H200에서 51분"은 저자 측정이 아니라 Hugging Face 쪽의 독립 재실행이다. 재실행 점수는 MATH-500 51.0%였다.

## 3. 우리가 쓸 수 있는 시간

생성 forward 하나를 논문 크기(약 4.3M 토큰)로 잡고, 경로별로 환산했다.

| 경로 | 생성 속도 | forward 1회 | 비용 | 확인 상태 |
| --- | --- | --- | --- | --- |
| 지금 코드 (T4, HF, batch 1) | 약 20 tok/s (실측) | 약 60시간 | 0 | 실측 |
| 무료 T4 + vLLM | **947 tok/s (실측, 출력 4,096)** | 약 1.3시간 | 0 | 2026-11-24 실측. 4절 참고 |
| Kaggle T4 ×2 | 위의 약 2배 **[추정]** | 약 45분–2시간 | 0, 주당 약 30시간 | 세션이 끊기면 이어서 돌릴 장치 필요 |
| 렌탈 H100 + vLLM | 약 14,000 tok/s (비슷한 모델 벤치마크) | 약 5분 | 시간당 약 $1.7–4 | 가장 확실함 |

**[추정]** 50 런의 생성 전체(약 34 × 4.3M ≈ 146M 토큰)는 H100에서 약 3시간이다. 다만 런 전체는 편집 모델의 턴 때문에 10시간 이상 걸린다. GPU를 그동안 계속 켜 두면 약 $20–40이고, forward가 올 때만 켜는 서버리스(Modal, 매월 무료 크레딧 $30, H100 $3.95/h)로 하면 약 $12다.

### 걸리는 점

- **T4와 Qwen3.5-0.8B의 궁합:**
  - 24층 중 18층이 Gated DeltaNet이라 전용 Triton 커널이 필요하다.
  - T4는 bf16이 없어 fp16으로 돌려야 한다.
  - Turing GPU에서 커널이 실패하거나 메모리가 부족했다는 이슈가 있다.
  - 지금 20 tok/s가 느린 이유도 HF가 전용 커널 없이 순수 PyTorch로 도는 탓일 가능성이 있다 **[추정]**.
- **다른 학생 모델의 길이 한도:**
  - Qwen2.5-0.5B는 최대 위치가 32,768이라 출력 32,768을 그대로 쓸 수 없다(프롬프트 길이를 빼야 한다).
  - SmolLM2-135M은 학습 길이가 8,192라 32k 실험에는 맞지 않는다.
- **동시에 돌릴 수 있는 답 수:** 32k 답 하나의 KV 캐시는 약 0.4GB다. T4 10GB면 동시에 약 23개다 **[추정]**.

## 4. 무료 T4 vLLM 실측 (2026-11-24)

`scripts/bench_vllm.py`를 Colab 무료 T4(15,360 MiB)에서 돌렸다. 결과 파일은 `runs/bench/Qwen--Qwen3.5-0.8B-4096.json`이다.

| 항목 | 값 |
| --- | --- |
| 환경 | vLLM 0.34.0, torch 2.14.0, fp16, Qwen3.5-0.8B 논문 revision |
| 조건 | GSM8K train 앞 64문제를 한꺼번에, 논문 샘플링, 출력 최대 4,096토큰 |
| 생성 | 255,987토큰 / 270초 = **947 tok/s** (한 문제씩의 약 47배) |
| 상한까지 간 답 | 64개 중 58개 |
| 엔진 준비 | 697초. Turing용 커널 컴파일 포함. 실행마다 한 번 든다 |
| KV 캐시 | 411,989토큰 (약 8 GiB) |

- Turing 커널 오류는 없었다. 경고는 두 가지였다. bf16 가중치를 fp16으로 불러온다는 것, FlashInfer 샘플러가 compute capability 7.5를 지원하지 않아 대체 구현으로 돈다는 것.
- 환산: 논문 생성 forward 1회 약 1.3시간, 12시간 세션에 약 9.5회. 논문 답 3,216개 × 32,768토큰이면 약 31시간이다.
- **[추정]** 위 환산은 낙관치다. 출력이 32,768이면 KV 캐시상 동시에 약 12개만 들어가 처리량이 떨어진다. 다음 측정은 출력 32,768, 16문제다.

## 5. 돈은 병목이 아니다

| 항목 | 금액 | 근거 |
| --- | --- | --- |
| 편집 모델 API (논문 50번 런 1회) | 약 15달러 | 로그 토큰 × `gpt-6-astra` 단가, 외부 계산. 한도 약 50달러 안 |
| 학생 모델 GPU (무료 T4) | 0원 | 이번 실측. 세션 12시간 제한만 있다 |
| 학생 모델 GPU (H100 렌탈) | 런 1회 약 12–40달러 **[추정]** | Modal 서버리스 또는 RunPod·Vast 시간당 약 $1.7–4 |

막힌 것은 생성 시간이었고, 그 시간도 생성 방식(한 문제씩 → 묶어서)에 따라 1,464시간에서 약 31시간으로 바뀐다.

## 6. 현실적인 선택지

| 안 | 내용 | 얻는 것 | 위험 |
| --- | --- | --- | --- |
| A. T4에서 vLLM 시험 | Colab T4에서 Qwen3.5-0.8B를 vLLM fp16으로 64개 동시 생성해 속도 측정 (약 30분) | 무료 경로가 되는지 판정 | 커널이 Turing에서 안 돌 수 있음 |
| B. 축소 런 on T4/Kaggle | forward 10–15, 회당 32–64문제, 출력 32,768 유지 | 논문의 루프 감소를 직접 관찰할 기회 | 세션 끊김, 편집 모델 운에 따라 결과가 달라짐 |
| C. 렌탈 GPU로 논문 규모 | H100 + vLLM, forward 50, 출력 32,768 | 논문과 같은 조건 | 비용 약 $12–40, 결제 수단 필요 |

**[추정]** 논문 로그로 보면 forward 10–20만으로도 연습 배치에서 큰 차이(8% → 33–48%)가 났다. 그러니 B도 "편집 효과가 보이는가"를 확인하기에는 의미가 있다.

## 출처

- 저자 로그 README: https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md
- 50 런 로그: https://github.com/RikiyaT/lm_understand-logs/tree/main/exp8_math/runs/p50c
- 평가 코드: https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/code/evaluate.py
- Gemma 후속 실험: https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/gemma_followup/README.md
- H200 재실행: https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming
- vLLM GPU 요구 사항: https://docs.vllm.ai/en/latest/getting_started/installation/gpu/
- vLLM Qwen3.5 레시피: https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html
- Turing 관련 이슈: https://github.com/vllm-project/vllm/issues/36598 , https://github.com/vllm-project/vllm/issues/57712
- 소형 모델 vLLM 처리량(H100): https://huggingface.co/spaces/HuggingFaceFW/finephrase
- Modal 가격: https://modal.com/pricing
- RunPod 가격: https://www.runpod.io/gpu-cloud/pricing

## 용어

- **vLLM:** 여러 답을 한꺼번에 생성해 처리량을 크게 높이는 추론 엔진.
- **batch 1:** 한 번에 한 문제씩 생성하는 방식. GPU 대부분이 놀아서 느리다.
- **KV 캐시:** 생성 중 앞 토큰 정보를 저장하는 메모리. 답이 길수록 커지고, 동시에 돌릴 답 수를 제한한다.
- **Gated DeltaNet:** 선형 어텐션의 한 종류. 전용 커널이 있어야 빠르다.
- **서버리스 GPU:** 요청이 올 때만 GPU를 켜고 쓴 시간만 내는 방식.
