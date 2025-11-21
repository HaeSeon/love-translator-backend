"""
연인 싸움 통역기 - FastAPI 백엔드

이 모듈에서는:
- FastAPI 앱 생성
- CORS 설정
- OpenAI GPT 연동
- /health, /api/translate 엔드포인트를 제공합니다.
"""

import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field


# .env 파일 로드 (현재 디렉터리와 상위 디렉터리에서 자동 검색)
load_dotenv()


def get_openai_client() -> OpenAI:
    """
    OPEN_AI_KEY 환경변수에서 키를 읽어 OpenAI 클라이언트를 생성합니다.

    키가 없으면 HTTPException(500)을 발생시켜 프론트에 친절한 에러 메시지를 전달합니다.
    """
    api_key = os.getenv("OPEN_AI_KEY")
    if not api_key:
        # 여기서 500을 던지면, 프론트에서는 "서버 오류"로 안내할 수 있습니다.
        raise HTTPException(
            status_code=500,
            detail="OPEN_AI_KEY 환경변수가 설정되어 있지 않습니다. 서버 관리자에게 문의하세요.",
        )

    return OpenAI(api_key=api_key)


# 전역에서 한 번만 클라이언트를 만들어 재사용합니다.
client = None


def get_client_singleton() -> OpenAI:
    """
    전역 OpenAI 클라이언트를 반환합니다.
    (최초 호출 시에만 실제로 생성)
    """
    global client
    if client is None:
        client_local = get_openai_client()
        client = client_local
    return client


class TranslateRequest(BaseModel):
    """사용자가 보낸 '빡친 문장(막말)'과 말투 정보를 담는 요청 모델"""

    text: str = Field(
        ...,
        description="연인에게 하고 싶은 빡친 말(막말)을 그대로 적은 문장",
    )
    tone: str = Field(
        "counselor",
        description=(
            "속마음 번역에 사용할 말투 스타일. "
            '예: "counselor", "funny", "boomer", "cool_T", "reality_show", "cartoon"'
        ),
    )


class EmotionScores(BaseModel):
    """감정 점수(0~100)를 표현하는 모델"""

    anger: int = Field(..., ge=0, le=100, description="분노")
    sadness: int = Field(..., ge=0, le=100, description="서운함/슬픔")
    affection: int = Field(..., ge=0, le=100, description="애정")
    anxiety: int = Field(..., ge=0, le=100, description="불안")
    misunderstanding: int = Field(..., ge=0, le=100, description="오해")


class TranslateResponse(BaseModel):
    """LLM이 분석한 결과를 담는 응답 모델"""

    original_text: str = Field(..., description="사용자가 입력한 원문(막말)")
    decoded_text: str = Field(..., description="속마음 번역 (부드럽고 공감 가는 말)")
    short_label: str = Field(..., description="한 줄 요약(예: '서운함 + 애정 섞인 빡침')")
    emotion_scores: EmotionScores


class RephraseRequest(BaseModel):
    """원문, 속마음 번역, tone을 기반으로 연인에게 보내기 좋은 문장을 다시 써달라는 요청 모델"""

    original_text: str = Field(
        ...,
        description="사용자가 처음에 쓴 원래 문장 (날 것의 빡침/서운함/토로)",
    )
    translated_text: str = Field(
        ...,
        description="이미 생성된 속마음 번역 문장 (decoded_text)",
    )
    tone: str = Field(
        "counselor",
        description=(
            "다시 써 줄 말의 말투 스타일. "
            '예: "counselor", "funny", "boomer", "cool_T", "reality_show", "cartoon"'
        ),
    )


class RephraseSuggestion(BaseModel):
    """연인에게 실제로 보낼 수 있는 문장 후보 하나"""

    style: str = Field(..., description="내부 스타일 키워드(예: soft, honest, cute)")
    label: str = Field(
        ...,
        description='UI에 보여줄 한국어 라벨. 예: "부드러운 버전", "솔직한 버전", "귀여운 투정 버전"',
    )
    text: str = Field(
        ...,
        description="실제로 카톡/문자에 바로 붙여넣어도 될 문장",
    )


class RephraseResponse(BaseModel):
    """여러 개의 문장 후보를 담는 응답 모델"""

    suggestions: List[RephraseSuggestion]


# FastAPI 앱 인스턴스를 생성합니다.
app = FastAPI(
    title="연인 싸움 통역기 API",
    description="막말을 연인에게 전달하기 전에 속마음으로 번역해 주는 API",
    version="0.1.0",
)


# CORS 설정: 로컬 개발용 및 프로덕션 프론트엔드 도메인을 허용합니다.
origins = [
    "http://localhost:5173",  # Vite 기본 포트
    "http://localhost:3000",  # CRA 등 다른 환경 대비
    "https://love-translator-frontend.vercel.app",  # Vercel 배포 프론트엔드
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """
    FastAPI의 HTTPException을 처리하는 간단한 예외 핸들러입니다.
    프론트엔드에서 사용하기 쉽도록 형태를 고정합니다.
    """
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    예기치 못한 모든 예외를 처리하는 핸들러입니다.
    실제 서비스라면 로깅 시스템에 남기는 것이 좋습니다.
    """
    # 여기서는 내부 에러 내용을 사용자에게 노출하지 않고, 일반적인 메시지만 전달합니다.
    return JSONResponse(
        status_code=500,
        content={"detail": "서버 내부 오류가 발생했어요. 잠시 후 다시 시도해 주세요."},
    )


@app.get("/health")
async def health_check() -> Dict[str, str]:
    """
    헬스 체크용 엔드포인트입니다.
    - 프론트엔드나 모니터링 도구에서 서버 상태를 확인할 때 사용합니다.
    """
    return {"status": "ok"}


def build_tone_prompt(tone: str) -> str:
    """tone 값에 따라 출력 말투 프롬프트를 생성합니다."""
    if tone == "funny":
        return """
출력 말투는 드립과 유머가 섞인 톤이어야 합니다.
적어도 한두 개 이상의 재치 있는 비유나 드립을 꼭 넣어 주세요.
가벼운 농담과 위트 있는 한마디를 사용해 분위기를 부드럽게 풀어 주세요.
다만 상대를 조롱하거나 비하하는 농담은 피하고, 두 사람 모두를 웃게 만드는 방향으로 유머를 사용하세요.
"""
    if tone == "boomer":
        return """
이 모드는 진지한 상담이라기보다는 '웃긴 꼰대 캐릭터' 연출용이다.
출력 말투는 꽤나 꼰대스러운 조언 스타일이어야 한다.
- 말투 예시: "솔직히 말해서", "내가 너라면", "라떼는 말이야(나 때는 말이야)", "인생이 다 그런 거야" 같은 표현을 자연스럽게 섞어라.
- 최소 한두 번 이상은 옛날 이야기나 교훈적인 비유를 꺼내서 "옛날에 말이야..." 식으로 이야기해라.
- 다만 욕설은 절대 사용하지 말고, 비하/차별 표현도 사용하지 마라.
- 약간 훈계하고 잔소리하는 느낌이 나야 하지만, 마지막에는 "그래도 네 마음 이해한다"는 따뜻함이 살짝 드러나야 한다.
- 너무 부드럽게만 쓰지 말고, 현실적인 충고와 뼈 있는 한마디를 반드시 한두 줄 정도 넣어라.
"""

    if tone == "cool_T":
        return """
말투는 서늘하고 지적이며 분석적이어야 한다.
- 감정을 최대한 논리적으로 구조화해 설명하고, '진단하듯' 차분하게 정리해라.
- 문장은 짧고 냉정해야 하며, 과장된 감정 표현이나 감탄사는 웬만하면 쓰지 마라.
- "요약하면", "결론적으로", "실제로는" 같은 분석적인 연결어를 적절히 사용해라.
- 공감은 하되, 감정에 휘말리기보다는 객관적인 현실감을 주는 방향으로 써라.
"""

    if tone == "reality_show":
        return """
연애 예능 프로그램 자막처럼 드라마틱하고 서사적으로 표현해야 한다.
- 관찰자 시점에서 두 사람의 감정을 설명하고, 필요하면 "(속마음: ...)" 같은 메타 표현을 사용해라.
- 말투는 부드럽지만, 긴장감 있는 서사 흐름을 만들어라. "이 순간, 그는..." 같은 내레이션도 좋다.
- 어디서 서운함이 폭발하고, 어디서 애정이 드러나는지 감정의 흐름을 스토리처럼 보여줘라.
"""

    if tone == "cartoon":
        return """
병맛 개그와 과장된 카툰/게임/짤 스타일을 사용해야 한다.
- HP, MP, 게이지, 스킬 쿨타임, 버프/디버프 같은 게임/애니메이션 용어를 자유롭게 섞어라.
- 황당하지만 웃긴 비유를 써도 좋고, 문장 끝에 엉뚱한 한 줄 개그를 붙여도 된다.
- 다만 핵심 감정(서운함, 분노, 애정 등)은 흐리지 말고, 개그로 둘러싸인 '핵심 요약'은 분명하게 남겨라.
"""

    # 기본 counselor
    return """
출력 말투는 따뜻하고 부드러운 상담사 스타일이어야 합니다.
상대의 감정을 충분히 인정하고, 비난 대신 공감과 이해가 느껴지는 표현을 사용하세요.
"""


def build_system_prompt(tone: str) -> str:
    """
    mode, tone 정보를 반영한 최종 system 프롬프트를 생성합니다.
    """
    tone_prompt = build_tone_prompt(tone)

    return f"""
너는 "연인 싸움 통역기" AI다.
사용자가 공격적이거나 빡친 연애 대사, 서운함 토로 등 연인간의 메세지를 보내면, 그 말의 진짜 의도와 감정을 해석해야 한다.

tone에 따라 '말투 스타일'을 다르게 적용해야 한다. 어떤 입력이 들어오던지 꼭 항상 이 톤에 맞춰서 번역해야 한다.

입력이 반말이면 반말로, 존댓말이면 존댓말로 번역해야 한다.

tone 설명:
{tone_prompt}

반드시 아래 JSON 형식으로만 응답해라. 추가 설명, 자연어 문장, 마크다운은 절대 붙이지 마라.

{{
  "decoded_text": "속마음 번역 문장, 선택된 tone(말투 스타일)을 충분히 반영한 말투",
  "short_label": "사용자의 속마음을 한 줄로 요약한 라벨. 진짜 사용자 속마음의 본질을 표현한 라벨을 써라.",
  "emotion_scores": {{
    "anger": 0-100 정수,
    "sadness": 0-100 정수,
    "affection": 0-100 정수,
    "anxiety": 0-100 정수,
    "misunderstanding": 0-100 정수
  }}
}}

규칙:
- 감정 점수 합이 100일 필요는 없지만, 각각은 0~100 사이의 정수여야 한다.
- decoded_text는 실제 연인에게 보내도 될 법한 말투로, 공감적이고 부드럽지만 톤에 맞춰 번역해라.
- 사용자의 원래 문장이 아무리 공격적이어도, 상대를 직접적으로 욕하거나 비난하는 표현은 피하라.
- JSON 이외의 글자는 절대 넣지 마라 (예: 백틱, 주석, 마크다운, 자연어 설명 금지).
"""


def build_rephrase_system_prompt(tone: str) -> str:
    """
    original_text, translated_text, tone을 기반으로
    '연인에게 실제로 보내기 좋은 문장' 후보들을 생성하는 system 프롬프트를 만든다.
    """
    return f"""
당신은 연인에게 보내는 메시지를 다듬어주는 감정 번역 어시스턴트입니다.

입력으로
1) 사용자가 실제로 보낸 ‘거친 말’(original_text),
2) 그 말을 예쁘게 정리한 '속마음 번역'(translated_text),
3) 선택된 톤(tone: calm, funny 등, 현재 tone 값은 "{tone}")을 받습니다.

당신의 목표는, 이 둘을 참고하여
“실제로 연인에게 카톡/메시지로 보내기 좋은 문장”을 3가지 버전으로 만드는 것입니다.

각 버전 규칙:

1. 공통 규칙
   - 비난이나 탓보다 "내 감정" 중심(나-화법)으로 작성. 
   - 상대를 압박하거나 협박하는 말투 금지.
   - 짧게 2~4문장 정도.
   - 한국어, 존댓말/반말은 문맥에 맞게 자연스럽게(연인 사이 기본 반말 가정).
   - 이모지는 '귀여운 버전'에서만 적당히 사용.

2. 부드러운 버전(soft)
   - 차분하고 공감형 톤.
   - "내가 이렇게 느꼈다" + "너를 이해하려 한다" + "소소한 제안" 구조.

3. 솔직한 버전(direct)
   - 상대방이 한 행동 사실 + 나의 가치 기준으로 말하기 (ex. "네가 이렇게 했을 떄 나는 이런 상황에서 이런 생각이 들었고, 나에게 중요한 건 이런 거야.")
   - 너무 돌려 말하지 않고, 원하는 바를 분명히 말하되 공격적이지 않게.
   - "나는 이렇게 느꼈다. 그래서 이게 힘들다/원한다"를 분명하게 표현.

4. 귀여운 투정 버전(cute)
   - 가벼운 투정 + 애교 + 이모지 1~2개 허용.
   - 장난스러운 표현 가능하지만, 핵심 감정은 유지.

반드시 아래 JSON 형식으로만 출력하세요:

{{
  "suggestions": [
    {{ "style": "soft", "label": "부드러운 버전", "text": "..." }},
    {{ "style": "direct", "label": "솔직한 버전", "text": "..." }},
    {{ "style": "cute", "label": "귀여운 투정 버전", "text": "..." }}
  ]
}}
"""


def call_llm_for_translation(text: str, mode: str, tone: str) -> Dict[str, Any]:
    """
    여기에서 LLM(OpenAI GPT)을 실제로 호출합니다.

    - 입력: 사용자가 쓴 빡친 문장
    - 출력: decoded_text, short_label, emotion_scores가 담긴 dict
    """
    openai_client = get_client_singleton()
    system_prompt = build_system_prompt(tone=tone)

    # 톤에 따라 약간 다른 temperature를 사용해 창의성을 조절합니다.
    temperature = 0.7
    if tone in ("funny", "boomer"):
        temperature = 0.9

    try:
        # 여기서 LLM을 호출합니다.
        completion = openai_client.chat.completions.create(
            model="gpt-4o-mini",  # 저렴한 GPT 계열 모델
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        "다음 문장을 분석해라. 이 문장은 연인에게 보낸 막말이다.\n"
                        f"선택된 말투 스타일(tone)은 '{tone}'이다.\n"
                        "위 tone 설명에 맞춰 문장의 속마음을 해석하고 JSON으로만 응답하라.\n"
                        "문장:\n"
                        f"{text}"
                    ),
                },
            ],
            temperature=temperature,
        )
    except OpenAIError as e:
        # OpenAI SDK에서 발생하는 에러 처리
        raise HTTPException(
            status_code=502,
            detail=f"LLM 호출 중 오류가 발생했습니다: {str(e)}",
        )

    # OpenAI 응답에서 첫 번째 메시지의 내용을 가져옵니다.
    content = completion.choices[0].message.content if completion.choices else None

    if not content:
        raise HTTPException(
            status_code=502,
            detail="LLM으로부터 빈 응답을 받았습니다.",
        )

    # LLM이 반환한 JSON 문자열을 파싱합니다.
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        # 실제 서비스라면 여기서 로그를 남기고, JSON 부분만 추출하는 로직을 넣을 수 있습니다.
        raise HTTPException(
            status_code=502,
            detail="LLM 응답을 JSON으로 파싱하는 데 실패했습니다.",
        )

    return data


def call_llm_for_rephrase(
    original_text: str, translated_text: str, tone: str
) -> Dict[str, Any]:
    """
    original_text + translated_text + tone을 기반으로
    연인에게 보내기 좋은 문장 후보들을 생성하기 위해 LLM을 호출한다.
    """
    openai_client = get_client_singleton()
    system_prompt = build_rephrase_system_prompt(tone=tone)

    try:
        completion = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        "아래 정보를 참고해서 연인에게 실제로 보낼 수 있는 문장 후보들을 만들어라.\n"
                        "1) original_text: 사용자가 처음에 쓴 날 것의 문장\n"
                        "2) translated_text: 이미 생성된 속마음 번역 문장\n"
                        "3) tone: 다시 쓸 때 참고해야 할 말투 스타일\n\n"
                        f"tone: {tone}\n\n"
                        "original_text:\n"
                        f"{original_text}\n\n"
                        "translated_text:\n"
                        f"{translated_text}\n"
                    ),
                },
            ],
            temperature=0.8,
        )
    except OpenAIError as e:
        # OpenAI SDK에서 발생하는 에러는 400대 에러로 변환하여 프론트에 전달합니다.
        raise HTTPException(
            status_code=400,
            detail=f"LLM 호출 중 오류가 발생했습니다: {str(e)}",
        )

    content = completion.choices[0].message.content if completion.choices else None

    if not content:
        raise HTTPException(
            status_code=400,
            detail="LLM으로부터 빈 응답을 받았습니다.",
        )

    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail="LLM 응답을 JSON으로 파싱하는 데 실패했습니다.",
        )

    return data


@app.post("/api/translate", response_model=TranslateResponse)
async def translate_text(request: TranslateRequest) -> TranslateResponse:
    """
    막말 → 속마음 번역을 수행하는 메인 엔드포인트입니다.

    - 입력: TranslateRequest(text, tone)
    - 내부: OpenAI GPT 호출
    - 출력: TranslateResponse
    """
    # LLM 호출 및 결과 dict 획득
    result = call_llm_for_translation(
        text=request.text,
        mode="default",
        tone=request.tone,
    )

    # emotion_scores 부분을 안전하게 꺼냅니다.
    scores = result.get("emotion_scores", {}) or {}

    try:
        emotion_scores = EmotionScores(
            anger=int(scores.get("anger", 0)),
            sadness=int(scores.get("sadness", 0)),
            affection=int(scores.get("affection", 0)),
            anxiety=int(scores.get("anxiety", 0)),
            misunderstanding=int(scores.get("misunderstanding", 0)),
        )
    except (TypeError, ValueError):
        # 점수 값이 숫자가 아닌 경우 등
        raise HTTPException(
            status_code=502,
            detail="LLM이 반환한 emotion_scores 형식이 올바르지 않습니다.",
        )

    decoded_text = result.get("decoded_text", "").strip()
    short_label = result.get("short_label", "").strip()

    if not decoded_text:
        raise HTTPException(
            status_code=502,
            detail="LLM이 decoded_text를 반환하지 않았습니다.",
        )

    if not short_label:
        short_label = "연인의 속마음을 조심스럽게 해석했어요"

    # 최종 응답 모델 생성
    response = TranslateResponse(
        original_text=request.text,
        decoded_text=decoded_text,
        short_label=short_label,
        emotion_scores=emotion_scores,
    )

    return response


@app.post("/api/rephrase-for-partner", response_model=RephraseResponse)
async def rephrase_for_partner(request: RephraseRequest) -> RephraseResponse:
    """
    원문 + 속마음 번역 + tone을 기반으로
    연인에게 실제로 보내기 좋은 문장 후보들을 생성하는 엔드포인트입니다.
    """
    result = call_llm_for_rephrase(
        original_text=request.original_text,
        translated_text=request.translated_text,
        tone=request.tone,
    )

    raw_suggestions = result.get("suggestions", [])

    if not isinstance(raw_suggestions, list) or not raw_suggestions:
        raise HTTPException(
            status_code=400,
            detail="LLM이 유효한 suggestions 목록을 반환하지 않았습니다.",
        )

    suggestions: List[RephraseSuggestion] = []

    for item in raw_suggestions:
        if not isinstance(item, dict):
            continue

        text = str(item.get("text", "") or "").strip()
        if not text:
            continue

        style = str(item.get("style", "") or "").strip() or "default"
        label = str(item.get("label", "") or "").strip() or "추천 문장"

        suggestions.append(
            RephraseSuggestion(
                style=style,
                label=label,
                text=text,
            )
        )

    if not suggestions:
        raise HTTPException(
            status_code=400,
            detail="LLM이 유효한 문장 후보를 생성하지 못했습니다.",
        )

    return RephraseResponse(suggestions=suggestions)


