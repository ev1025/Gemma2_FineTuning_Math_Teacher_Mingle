# Math Teacher Mingle with gemma2

구글의 언어 모델 Gemma 2(2B)를 한국어 문답과 직접 만든 수학 문답으로 추가 학습해, **초 · 중학생의 수학 질문에 답하는 챗봇**을 만든 팀 프로젝트다.
Colab T4 GPU 한 장으로 16분 45초 동안 학습해 모델을 Hugging Face에 올리고 채팅 화면까지 연결했다. **답변 품질은 쓸 만한 수준이 아니다.** 수열은 이어 쓰지만 최소공배수 같은 기본 개념을 틀리게 설명한다.

<img src="https://huggingface.co/blog/assets/gemma2/thumbnail.jpg" width="600" alt="Gemma 2">

## 1. 프로젝트 개요

**프로젝트 목적**
- langchain과 huggingface를 활용한 모델 파인튜닝
- Pretrain된 모델을 이용하여 초,중학생의 수학 선생님 만들기

**만든 것**
- **추가 학습한 모델**: [Envy1025/math_teachear_mingle](https://huggingface.co/Envy1025/math_teachear_mingle) (GGUF 형식, 개인 PC에서 돌릴 수 있는 파일)
- **수학 문답 데이터**: [Envy1025/mathdata](https://huggingface.co/datasets/Envy1025/mathdata) (자체 제작 75건)
- **채팅 화면**: Chainlit으로 만든 웹 챗봇

| 항목 | 내용 |
|---|---|
| Team Member | 이진우, 김지은, 이나영 |
| 기간 | 2024-09-15 ~ 2024-10-01 (16일). 채팅 화면 코드는 2025-01에 올렸다 (커밋 기준) |
| 이진우의 역할 | 프로젝트 기획 및 팀원 업무 분담, gemma2 모델 파인튜닝 및 대시보드 설계 전담 |

<br>

## 2. 시스템 아키텍처 및 파이프라인

![프로젝트 개요](https://github.com/user-attachments/assets/72c0d6b7-bc54-4382-ab78-d82f82aefe07)

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TD
    A["KoAlpaca 21,155건<br/>+ 수학 문답 75건"]
    B["프롬프트 형식으로 변환<br/>지침 / 응답"]
    C["Gemma 2 2B (4비트)에 LoRA 추가 학습<br/>UnslothTrainer, 120스텝"]
    D["GGUF로 변환<br/>F16, Q4_K_M"]
    E["Hugging Face 업로드"]
    F["app.py<br/>LangChain LlamaCpp로 모델 실행"]
    G["Chainlit 채팅 화면"]
    A --> B --> C --> D --> E
    E -- "F16 파일을 내려받아 둔다" --> F
    F <--> G
```

```
Gemma2_FineTuning_Math_Teacher_Mingle/
├─ Math_Teacher_Mingle.ipynb   # 데이터 준비, 학습, 응답 확인, GGUF 변환 · 업로드 (Colab)
├─ app.py                      # 채팅 서버
├─ chainlit.md                 # 채팅 화면의 소개 글
├─ .chainlit/                  # Chainlit 설정과 번역 파일 (자동 생성)
├─ __pycache__/                # 파이썬 캐시 (쓰지 않음)
└─ README.md
```

<br>

## 3. 기술 스택

**AI & Data**
- **모델**: [unsloth/gemma-2-2b-bnb-4bit](https://huggingface.co/unsloth/gemma-2-2b-bnb-4bit)
- **학습**: Unsloth 2024.9 (`UnslothTrainer`), Transformers 4.44.2, PyTorch 2.4.1, TRL, PEFT, bitsandbytes
- **데이터**: datasets 3.0.0, pandas 2.1.4
- **학습 환경**: Google Colab, Tesla T4 GPU (메모리 14.7GB)

**App**
- LangChain (`LLMChain`, `LlamaCpp`), [Chainlit](https://chainlit.io/) 2.0.5
- 의존성 목록 파일(requirements)은 없다

<br>

## 4. 데이터 전처리 및 모델링

### 4.1 데이터 소스

| 데이터 | 건수 | 용도 |
|---|---|---|
| [준범님의 koalpaca](https://huggingface.co/datasets/beomi/KoAlpaca-v1.1a) | 21,155 | 한국어 학습 |
| [수학 데이터(자체 제작)](https://huggingface.co/datasets/Envy1025/mathdata) | 75 | 수학 파인튜닝 |
| 합계 | 21,230 | 두 데이터를 합쳐 한 번에 학습 |

수학 문답은 전체의 0.35%(75 / 21,230)다.

<br>

### 4.2 전처리

- 수학 데이터의 열 이름을 `input`, `response`에서 `instruction`, `output`으로 바꾸고 빈 `url` 열을 더해 KoAlpaca와 형식을 맞췄다
- 질문과 답을 아래 틀에 끼워 넣고, 끝에 문장이 끝났음을 알리는 토큰을 붙였다

```
다음은 작업을 설명하는 명령입니다. 요청을 적절하게 완료하는 응답을 작성하세요.

### 지침:
{질문}

### 응답:
{답}<eos>
```

<br>

### 4.3 파인튜닝

- `Continued Pre-Training`은 사전 학습된 모델을 특정 도메인이나 태스크에 맞춰 추가 학습하는 방법
- 컴퓨팅 리소스에 맞게 다양한 파라미터 조정을 위해 [Unsloth의 UnslothTrainer](https://devocean.sk.com/blog/techBoardDetail.do?ID=166285&boardType=techBlog) 사용
- 컴퓨팅 리소스 한계로 본 프로젝트에서는 상대적으로 작은 크기의 모델 사용

모델 전체를 고치지 않고 작은 보정 행렬을 붙여 학습하는 LoRA(Low-Rank Adaptation) 방식이다. 다만 단어를 벡터로 바꾸는 `embed_tokens` 층은 보정 행렬이 아니라 층 전체를 학습했다. 이유는 노트북 주석에 적힌 것만 옮겼다.

| 설정 | 값 | 이유 |
|---|---|---|
| 4비트 양자화 | 사용 | 메모리 사용량을 줄인다 |
| LoRA 랭크 `r` | 16 | 클수록 표현력이 좋아지지만 메모리를 더 쓴다 |
| `lora_alpha` | 32 | 랭크의 2배로 두는 것이 좋다고 봤다 |
| 학습 대상 층 | 어텐션 4종, MLP 3종, `embed_tokens` | 이유 기록 없음. 학습하는 값은 전체의 16.0%(6억 1,059만 개)이고, 그중 약 97%가 `embed_tokens`다 |
| 학습률 | 5e-5, 임베딩은 1e-5 | 임베딩은 2 ~ 10배 작게 둔다 |
| 배치 | 2건씩 8번 모아 16건 | 메모리 사용량에 영향을 준다 |
| 학습 스텝 | 120 | 이유 기록 없음 |
| 최대 입력 길이 | 2,048 토큰 | 길면 메모리를 더 쓴다 |

실제로 학습한 양은 16건 × 120스텝 = **1,920건**으로 전체의 9.0%다. 무작위로 섞었다면 그 안에 든 수학 문답은 평균 7건 정도다 (1,920 × 75 / 21,230).

<br>

## 5. 성능 평가

**정량 평가는 하지 않았다.** 평가용 데이터를 따로 떼지 않아 정답률도, 원래 모델보다 나아졌는지도 알 수 없다. 남아 있는 것은 학습 손실과 응답 예시다.

<br>

### 5.1 지표와 측정 상태

| 지표 | 의미 | 상태 |
|---|---|---|
| 학습 손실 | 학습 데이터의 다음 글자를 틀리는 정도. 낮을수록 좋다 | 2.12 -> 1.67 |
| 수학 정답률 | 처음 보는 문제를 맞히는 비율 | 미측정 |
| 학습 전후 비교 | 원래 Gemma 2와 같은 질문으로 비교 | 미측정 |
| 응답 시간 | 질문부터 답까지 걸린 시간 | 미측정 |

손실은 처음 20스텝 평균 1.768에서 다음 20스텝 평균 1.681로 내려간 뒤, 마지막 20스텝도 1.645로 거의 그대로다.

<br>

### 5.2 학습 직후 한국어 응답 (노트북)

모델이 낸 답을 그대로 옮겼다. 두 번째 답은 뒷부분을 줄였다.

```
[질문] 피보나치 수열을 계속하세요: 1, 1, 2, 3, 5, 8,
[답]   피보나치 수열은 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610

[질문] 거듭제곱이 무엇인가요?
[답]   거듭제곱은 숫자를 곱해도 곱해도 같은 결과를 얻을 수 있는 방법입니다.
       예를 들어, 2^3 = 8, 2^4 = 16, 2^5 = 32, ... (길이 제한에 걸릴 때까지 되풀이)

[질문] 최소공배수가 무엇인가요?
[답]   최소공배수는 두 수의 최대공약수와 그 최대공약수의 배수를 합한 수입니다.
       예를 들어, 10과 15의 최소공배수는 30입니다. 10과 15의 최대공약수는 5입니다.
       따라서, 10과 15의 최소공배수는 5 x 30 = 150입니다.
```

| 질문 | 판정 |
|---|---|
| 피보나치 수열 | 맞음 |
| 거듭제곱 | 계산 예시는 맞고 **뜻풀이가 틀림** |
| 최소공배수 | **뜻풀이가 틀리고**, 30이라고 했다가 150으로 결론을 바꿈 (정답 30) |

<br>

### 5.3 채팅 화면 응답 - Chainlit

[<img src="https://github.com/user-attachments/assets/64ca578b-a4f0-4a4f-b876-bce21b5db1a6" width="600" alt="Chainlit">](https://chainlit.io/)

<img src="https://github.com/user-attachments/assets/9bcaee06-dbe6-4054-acc1-783dcdb987df" width="600" alt="피보나치 수열 설명 화면">
<img src="https://github.com/user-attachments/assets/8afcbf08-a187-471f-9b66-69c3c460cec0" width="600" alt="대수 설명 화면">

피보나치 수열은 바르게 설명했다. 대수(algebra)를 설명해 달라는 질문에는 개념 설명 없이 4x = 32를 푸는 예시만 답했다.

<br>

### 5.4 결과

- UI구현 단계에서 한국어 지원이 되지 않아서 영어로 구현하였다.
- 컴퓨팅 리소스 부족으로 유의미한 파인튜닝이 불가능했고 실제 모델 성능이 좋지 않았다.

<br>

## 6. 설치 및 실행 방법

**채팅 화면**

```bash
# 1. 받기와 설치 (Chainlit은 설정 파일의 버전, LangChain은 LLMChain이 남아 있는 1.0 미만으로 맞춘다)
git clone https://github.com/ev1025/Gemma2_FineTuning_Math_Teacher_Mingle.git
cd Gemma2_FineTuning_Math_Teacher_Mingle
pip install chainlit==2.0.5 "langchain<1.0" "langchain-community<0.4" llama-cpp-python huggingface_hub

# 2. 모델 파일(5.24GB)을 app.py 옆에 둔다
hf download Envy1025/math_teachear_mingle unsloth.F16.gguf --local-dir .

# 3. 실행
chainlit run app.py
```

**학습**: [Colab에서 노트북 열기](https://colab.research.google.com/github/ev1025/Gemma2_FineTuning_Math_Teacher_Mingle/blob/main/Math_Teacher_Mingle.ipynb)

1. 런타임을 T4 GPU로 바꾸고, Colab 보안 비밀에 `hf_token`이라는 이름으로 Hugging Face 토큰을 넣는다
2. Unsloth 설치 칸은 첫 줄의 주석(`#Unsloth 설치`)을 지우고 실행한다. `%%capture`가 칸의 첫 줄에 있어야 동작한다
3. `math_data.csv`를 읽어 올리는 칸 세 개는 건너뛴다. 이미 공개된 데이터를 바로 불러온다
4. 학습 칸은 `trainer.train()` 한 줄만 남긴다. 그대로 두면 드라이브에 `outputs` 폴더가 없을 때 없는 체크포인트를 찾다가 멈춘다
5. 마지막 업로드 칸의 저장소 이름은 본인 것으로 바꾼다

위 명령은 코드에 맞춰 적은 것으로, 이 문서를 쓰면서 다시 실행하지는 않았다.

<br>

## 7. 한계점 및 추후 개선 과제

**한계점**
- **기본 개념을 틀리게 설명한다**: 수학 선생님으로 쓰기 어렵다 (5.2)
- **수학을 거의 배우지 못했다**: 수학 문답이 75건뿐이고 전체의 9.0%만 학습했다
- **정량 평가가 없다**: 학습으로 나아졌는지 확인할 수 없다
- **학습과 화면의 프롬프트가 다르다**: 학습은 한국어 지침 / 응답 틀, `app.py`는 영어 수학 교사 틀을 쓴다
- **한국어 화면을 만들지 못했다**: 채팅 화면은 영어 질문으로만 확인했다. 원인은 기록이 없다
- **모델이 무겁다**: 화면은 1.71GB짜리 4비트 파일 대신 5.24GB짜리 F16 파일을 쓴다
- **노트북 코드에 고칠 곳이 있다**: 체크포인트가 있으면 이어서 학습하려던 조건이 거꾸로 되어 있다. 로컬 저장 경로가 `./content/drive/...`라 구글 드라이브가 아니라 실행 폴더 안에 저장된다
- **지금도 도는지 확인하지 않았다**: `app.py`가 쓰는 `LLMChain`은 LangChain 1.0에서 기본 패키지에서 빠졌고, 만들 당시의 버전은 기록이 없다

**추후 개선 과제**
- 초 · 중등 수학 문답을 늘리고, 한국어 학습과 수학 학습을 두 단계로 나눠 수학을 끝까지 학습시킨다
- 학습에 쓰지 않은 수학 문제로 평가셋을 만들어 학습 전후 정답률을 비교한다
- `app.py`의 프롬프트를 학습 때와 같은 틀로 맞춘 뒤 한국어 답변을 다시 확인한다
- 4비트 파일로 바꿔 품질과 속도를 비교한다
- 이어서 학습하는 조건과 저장 경로를 고치고 의존성 버전을 고정한다

<br>
