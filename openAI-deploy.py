# OpenAI API 기반 Single-turn / Multi-turn 채팅 Streamlit 앱
#
# 실행 방법:
#   pip install streamlit openai python-dotenv
#   streamlit run openAI-chat-streamlit.py
#
# .env 파일에 OPENAI_API_KEY 를 설정해야 합니다.

import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, BadRequestError

# ---------------------------------------------------------------------------
# 기본 설정
# ---------------------------------------------------------------------------
load_dotenv()  # 로컬 .env가 없어도 오류 없음

def get_setting(name: str, default: str | None = None) -> str | None:
    """st.secrets 우선, 없으면 환경변수(.env), 없으면 기본값"""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # secrets.toml이 아예 없는 로컬 환경
        pass
    return os.environ.get(name, default)


API_KEY = get_setting("OPENAI_API_KEY")
BASE_URL = get_setting("OPENAI_BASE_URL", "https://factchat-cloud.mindlogic.ai/v1/gateway")


DEFAULT_MODEL = "gpt-5.5"
MODEL_OPTIONS = [DEFAULT_MODEL, "gpt-5", "gpt-4.1", "gpt-4o", "gpt-4o-mini", "직접 입력"]

MODE_SINGLE = "Single turn"
MODE_MULTI = "Multi turn"

st.set_page_config(page_title="OpenAI Chat", page_icon="💬", layout="wide")

if not API_KEY:
    st.error("OPENAI_API_KEY 환경 변수가 설정되지 않았습니다. .env 파일을 확인하세요.")
    st.stop()


@st.cache_resource
def get_client(api_key: str, base_url: str) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=base_url)


client = get_client(API_KEY, BASE_URL)

# ---------------------------------------------------------------------------
# Session state
#   - display_log : 화면 표시용 전체 대화 기록 (두 모드 공통)
#   - 실제 API 전송 메시지는 모드에 따라 매 요청마다 새로 구성
# ---------------------------------------------------------------------------
if "display_log" not in st.session_state:
    st.session_state.display_log = []  # [{"role":..., "content":..., "sent": [...]}]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 설정")

    mode = st.radio(
        "대화 모드",
        [MODE_SINGLE, MODE_MULTI],
        index=1,
        horizontal=True,
        help="Single turn: 매 질문을 독립적으로 전송 / Multi turn: 이전 대화를 누적하여 맥락 유지",
    )

    st.subheader("시스템 프롬프트")
    system_prompt = st.text_area(
        "System prompt",
        value="당신은 친절하고 정확하게 답변하는 AI 어시스턴트입니다.",
        height=140,
        label_visibility="collapsed",
    )

    st.subheader("모델")
    model_choice = st.selectbox("Model", MODEL_OPTIONS, index=0)
    if model_choice == "직접 입력":
        model_name = st.text_input("모델명 직접 입력", value=DEFAULT_MODEL).strip() or DEFAULT_MODEL
    else:
        model_name = model_choice

    st.subheader("생성 파라미터")
    use_params = st.checkbox(
        "아래 파라미터 적용",
        value=False,
        help="일부 모델(예: gpt-5 계열 reasoning 모델)은 temperature 등을 지원하지 않습니다. "
             "오류가 나면 체크를 해제하세요. (오류 시 자동으로 기본값으로 재시도도 합니다)",
    )
    temperature = st.slider("temperature", 0.0, 2.0, 1.0, 0.1, disabled=not use_params)
    top_p = st.slider("top_p", 0.0, 1.0, 1.0, 0.05, disabled=not use_params)
    presence_penalty = st.slider("presence_penalty", -2.0, 2.0, 0.0, 0.1, disabled=not use_params)
    frequency_penalty = st.slider("frequency_penalty", -2.0, 2.0, 0.0, 0.1, disabled=not use_params)
    max_tokens = st.number_input(
        "max_tokens (0 = 제한 없음)", min_value=0, max_value=32000, value=0, step=100,
        disabled=not use_params,
    )

    st.subheader("출력 옵션")
    use_stream = st.checkbox("스트리밍 출력", value=True)
    show_prompt = st.checkbox("실제 전송 프롬프트 보기", value=False)

    st.divider()
    if st.button("🗑️ 대화 초기화", use_container_width=True):
        st.session_state.display_log = []
        st.rerun()


# ---------------------------------------------------------------------------
# 유틸 함수
# ---------------------------------------------------------------------------
def build_messages(user_input: str) -> list[dict]:
    """모드에 따라 API로 전송할 messages 구성"""
    msgs = []
    if system_prompt.strip():
        msgs.append({"role": "system", "content": system_prompt.strip()})

    if mode == MODE_MULTI:
        # 이전 대화를 모두 누적해서 전송
        for m in st.session_state.display_log:
            msgs.append({"role": m["role"], "content": m["content"]})
    # Single turn 이면 이전 대화는 포함하지 않음

    msgs.append({"role": "user", "content": user_input})
    return msgs


def build_params() -> dict:
    """사이드바 파라미터를 API 호출 인자로 변환"""
    if not use_params:
        return {}
    params = {
        "temperature": temperature,
        "top_p": top_p,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
    }
    if max_tokens > 0:
        params["max_tokens"] = int(max_tokens)
    return params


def stream_chunks(response):
    """스트리밍 응답에서 텍스트 조각만 추출 (st.write_stream 용 generator)"""
    for chunk in response:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def call_api(messages: list[dict], extra: dict, stream: bool):
    return client.chat.completions.create(
        model=model_name,
        messages=messages,
        stream=stream,
        **extra,
    )


def generate_reply(messages: list[dict]) -> str:
    """API 호출 + 출력. 파라미터 미지원 시 기본값으로 1회 재시도"""
    extra = build_params()
    try:
        response = call_api(messages, extra, use_stream)
    except BadRequestError as e:
        if not extra:
            raise
        st.warning(f"파라미터 오류로 기본값으로 재시도합니다: {e}")
        response = call_api(messages, {}, use_stream)

    if use_stream:
        return st.write_stream(stream_chunks(response))

    reply = response.choices[0].message.content or ""
    st.markdown(reply)
    return reply


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("💬 OpenAI Chat")
mode_desc = (
    "매 질문을 **독립적으로** 전송합니다 (이전 대화 맥락 없음)."
    if mode == MODE_SINGLE
    else "이전 대화를 **누적**하여 맥락을 유지합니다."
)
st.caption(f"모드: **{mode}** · 모델: **{model_name}** · {mode_desc}")

# 이전 대화 렌더링
for m in st.session_state.display_log:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if show_prompt and m["role"] == "assistant" and m.get("sent"):
            with st.expander("실제 전송된 프롬프트"):
                st.json(m["sent"])

# 입력 처리
if user_input := st.chat_input("메시지를 입력하세요"):
    messages = build_messages(user_input)

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        if show_prompt:
            with st.expander("실제 전송되는 프롬프트", expanded=True):
                st.json(messages)
        try:
            reply = generate_reply(messages)
        except Exception as e:  # 네트워크/인증/모델명 오류 등
            st.error(f"API 호출 실패: {e}")
            st.stop()

    # 성공 시에만 기록에 추가 (실패한 질문이 히스토리를 오염시키지 않도록)
    st.session_state.display_log.append({"role": "user", "content": user_input})
    st.session_state.display_log.append(
        {"role": "assistant", "content": reply, "sent": messages}
    )
