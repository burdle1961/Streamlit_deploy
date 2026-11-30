# [STREAMLIT 추가] streamlit 라이브러리 import
import streamlit as st

print("ChromaDB + OpenAI API RAG Example")
print("Loading Libraries.... take some time...")

import os
import torch
import chromadb
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv
from openai import OpenAI

# =========================
# 0) 설정
# =========================
load_dotenv()

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
PERSIST_DIR      = "./mychroma"  # chromadb PersistentClient 경로
COLLECTION_NAME  = "HYWU-RuleDocuments"     # 기존 컬렉션 이름
TOP_K            = 3
LLM_MODEL        = "gpt-5.5"

SYSTEM_PROMPT = (
    "한양여자대학교의 학칙 규정에 대한 내용입니다. "
    "질문과 관련되어 제공된 아래 내용을 참고해서 답변해 주세요."
    # "If unsure, say '모르겠습니다'. 간결하게 요약을 먼저 말해주고, 조건이 있다면 조건별로 설명해 주세요."
)

# [STREAMLIT 추가] 페이지 기본 설정 (st 명령 중 가장 먼저 호출해야 함)
st.set_page_config(page_title="한양여자대학교 규정 RAG", page_icon="📘", layout="wide")

# =========================
# 1) HuggingFace 임베딩 모델 로드
#    (기존 인덱스 생성 시 사용한 모델과 반드시 동일해야 함)
# =========================
# [STREAMLIT 수정] 기존에는 모듈 최상단에서 매번 로드했음.
#   Streamlit은 입력할 때마다 스크립트 전체를 재실행하므로
#   @st.cache_resource 함수로 감싸 최초 1회만 로드하도록 변경
@st.cache_resource(show_spinner="임베딩 모델 로딩 중...")
def load_embed_model():
    print("VectorDB embedding model Loading...")
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
    embed_model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
    embed_model.eval()
    return tokenizer, embed_model

# [STREAMLIT 수정] 캐시된 객체를 받아서 기존과 동일한 변수명으로 사용
tokenizer, embed_model = load_embed_model()


def embed_text(text: str) -> list[float]:
    """텍스트 1개 -> 임베딩 벡터 (기존 방식 그대로: last_hidden_state mean pooling)"""
    with torch.no_grad():
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        outputs = embed_model(**tokens)
        vec = outputs.last_hidden_state.mean(dim=1).squeeze()
    return vec.tolist()          # chromadb는 list[float]를 받음


# =========================
# 2) 기존 ChromaDB 컬렉션 로드 (langchain 없이 chromadb 직접 사용)
# =========================
# [STREAMLIT 수정] 마찬가지로 @st.cache_resource로 감싸 재실행 시 재연결 방지
@st.cache_resource(show_spinner="ChromaDB 로딩 중...")
def load_collection():
    print("ChromaDB Loading...")
    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
    col = chroma_client.get_collection(name=COLLECTION_NAME)
    print(f"  collection '{COLLECTION_NAME}' : {col.count()} documents")
    return col

collection = load_collection()


# =========================
# 3) Retriever 함수
# =========================
def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    result = collection.query(
        query_embeddings=[embed_text(question)],   # 직접 임베딩해서 전달
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    # result의 각 값은 "쿼리 개수" 만큼의 이중 리스트 -> [0]만 사용
    docs = []
    for doc_id, text, meta, dist in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        docs.append({"id": doc_id, "content": text, "metadata": meta, "distance": dist})
    return docs


# =========================
# 4) OpenAI 클라이언트
# =========================
# client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
client = OpenAI(base_url="https://factchat-cloud.mindlogic.ai/v1/gateway")


# =========================
# 5) RAG 실행 함수
# =========================
# [STREAMLIT 수정] 반환값을 str -> (답변, 검색문서, 토큰사용량) 튜플로 변경.
#   기존 print()로 출력하던 검색결과/토큰 정보를 화면(UI)에 표시하기 위함
def rag_chain(question: str, k: int = TOP_K):
    # (1) 유사 문서 검색
    docs = retrieve(question, k)  # [STREAMLIT 수정] 사이드바의 top_k 값을 전달
    context = "\n".join(d["content"] for d in docs)

    print("=" * 20, "RAG 검색 결과", "=" * 20)  # (기존 유지) 콘솔 로그
    print(context)
    # 필요하면 id / metadata / distance 확인
    # for d in docs: print(d["id"], d["metadata"], d["distance"])

    # (2) 프롬프트 구성 : system(지침) + user(질문/컨텍스트)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}\nContext:\n{context}\nAnswer:"},
    ]

    print("------------")
    # (3) LLM 호출
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0,
    )

    usage = response.usage
    print(f"input_tokens={usage.prompt_tokens}, "
          f"output_tokens={usage.completion_tokens}, "
          f"total_tokens={usage.total_tokens}")
    print("------------")

    # [STREAMLIT 수정] 기존: return response.choices[0].message.content
    return response.choices[0].message.content, docs, usage


# =========================
# 6) 실행
# =========================
# [STREAMLIT 삭제] 기존 콘솔 입력 루프 (while True / input("질문을 입력하세요 : ") / "quit")
#   -> 아래 Streamlit UI 코드로 대체
# if __name__ == "__main__":
#     while True:
#         q = input("질문을 입력하세요 : ")
#         if q == "quit":
#             break
#         print(rag_chain(q))

# [STREAMLIT 추가] ---------- 이하 전부 신규 UI 코드 ----------

# [STREAMLIT 추가] 제목
st.title("📘 한양여자대학교 규정 상담 (RAG)")
st.caption(f"Collection: {COLLECTION_NAME} · 문서 수: {collection.count()} · LLM: {LLM_MODEL}")

# [STREAMLIT 추가] 사이드바: 검색 문서 수 조절 및 대화 초기화
with st.sidebar:
    st.header("설정")
    top_k = st.slider("검색 문서 수 (TOP_K)", min_value=1, max_value=10, value=TOP_K)
    show_context = st.checkbox("검색된 규정 원문 표시", value=True)
    if st.button("대화 초기화"):
        st.session_state.messages = []
        st.rerun()

# [STREAMLIT 추가] 대화 기록을 session_state에 보관 (재실행되어도 유지)
if "messages" not in st.session_state:
    st.session_state.messages = []

# [STREAMLIT 추가] 이전 대화 렌더링
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        # 검색 근거와 토큰 정보도 함께 복원
        if m["role"] == "assistant" and show_context and m.get("docs"):
            with st.expander("🔍 RAG 검색 결과"):
                for i, d in enumerate(m["docs"], 1):
                    st.markdown(f"**[{i}] id={d['id']}** (distance={d['distance']:.4f})")
                    st.caption(str(d["metadata"]))
                    st.text(d["content"])
        if m["role"] == "assistant" and m.get("usage"):
            st.caption(m["usage"])

# [STREAMLIT 추가] 채팅 입력창 (기존 input() 대체)
if q := st.chat_input("질문을 입력하세요"):
    # 사용자 메시지 표시 및 저장
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    # 답변 생성 및 표시
    with st.chat_message("assistant"):
        with st.spinner("규정 검색 및 답변 생성 중..."):
            answer, docs, usage = rag_chain(q, top_k)
        st.markdown(answer)

        # 기존 print()로 출력하던 검색결과를 expander로 표시
        if show_context:
            with st.expander("🔍 RAG 검색 결과"):
                for i, d in enumerate(docs, 1):
                    st.markdown(f"**[{i}] id={d['id']}** (distance={d['distance']:.4f})")
                    st.caption(str(d["metadata"]))
                    st.text(d["content"])

        # 기존 print()로 출력하던 토큰 사용량을 caption으로 표시
        usage_text = (f"input_tokens={usage.prompt_tokens}, "
                      f"output_tokens={usage.completion_tokens}, "
                      f"total_tokens={usage.total_tokens}")
        st.caption(usage_text)

    # 답변을 대화 기록에 저장
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "docs": docs, "usage": usage_text}
    )
