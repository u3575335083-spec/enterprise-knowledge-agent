
import streamlit as st
import requests


# =========================
# 1. 页面配置
# =========================

st.set_page_config(
    page_title="企业知识库 Agent",
    page_icon="🤖",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/chat"


# =========================
# 2. 页面标题
# =========================

st.title("🤖 企业知识库 Agent")

st.caption(
    "基于 Streamlit + FastAPI + LangGraph + RAG 构建"
)


# =========================
# 3. 初始化会话状态
# =========================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================
# 4. 侧边栏
# =========================

with st.sidebar:

    st.header("控制面板")

    st.write("知识库问答系统")

    st.divider()

    st.subheader("检索策略")

    retrieval_mode = st.selectbox(
        "选择检索模式",
        options=["hybrid", "evidence_aware"],
        format_func=lambda x: (
            "Hybrid Search（默认模式）"
            if x == "hybrid"
            else "Evidence-aware Retrieval（多证据检索）"
        ),
        index=0
    )

    if st.button("清空当前对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.subheader("当前技术组件")

    st.write("- BGE Embedding")
    st.write("- ChromaDB")
    st.write("- Qwen API")
    st.write("- LangGraph")
    st.write("- FastAPI")
    st.write("- Streamlit")

    st.divider()

    st.metric(
        "当前对话轮数",
        len(st.session_state.messages) // 2
    )

    st.caption("对话历史保存在当前浏览器会话中。")


# =========================
# 5. 展示历史消息
# =========================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # 展示参考来源
        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("查看参考来源"):

                    for index, source in enumerate(sources, 1):

                        st.markdown(f"**资料 {index}**")

                        if isinstance(source, dict):

                            st.write(
                                "文件：",
                                source.get(
                                    "source",
                                    source.get(
                                        "filename",
                                        "未知文件"
                                    )
                                )
                            )

                            if "chunk_id" in source:
                                st.write(
                                    "文本块：",
                                    source["chunk_id"]
                                )

                            if "distance" in source:
                                st.write(
                                    "检索距离：",
                                    source["distance"]
                                )

                        else:
                            st.write(source)


# =========================
# 6. 用户输入问题
# =========================

prompt = st.chat_input(
    "请输入你的企业知识库问题..."
)


# =========================
# 7. 调用 FastAPI
# =========================

if prompt:

    # 先保存用户问题之前的历史
    previous_history = [
        {
            "role": message["role"],
            "content": message["content"]
        }
        for message in st.session_state.messages
    ]

    # 展示用户问题
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # 调用后端
    with st.chat_message("assistant"):

        with st.spinner("Agent 正在思考，请稍候..."):

            try:

                payload = {
                    "question": prompt,
                    "chat_history": previous_history,
                    "top_k": 3,
                    "retrieval_mode": retrieval_mode
                }

                response = requests.post(
                    API_URL,
                    json=payload,
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()

                answer = result.get(
                    "answer",
                    "后端没有返回 answer 字段。"
                )

                sources = result.get(
                    "sources",
                    []
                )

                st.markdown(answer)

                if sources:

                    with st.expander("查看参考来源"):

                        for index, source in enumerate(sources, 1):

                            st.markdown(f"**资料 {index}**")

                            if isinstance(source, dict):

                                st.write(
                                    source.get(
                                        "source",
                                        source.get(
                                            "filename",
                                            "未知文件"
                                        )
                                    )
                                )

                                if "chunk_id" in source:
                                    st.write(
                                        "文本块：",
                                        source["chunk_id"]
                                    )

                                if "distance" in source:
                                    st.write(
                                        "检索距离：",
                                        source["distance"]
                                    )

                            else:
                                st.write(source)

                # 保存 AI 回答
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    }
                )

            except requests.exceptions.ConnectionError:

                error_message = (
                    "无法连接 FastAPI 后端。"
                    "请确认后端已经启动，"
                    "并检查 http://127.0.0.1:8000"
                )

                st.error(error_message)

            except requests.exceptions.Timeout:

                st.error(
                    "请求超时，请检查模型调用或后端运行状态。"
                )

            except requests.exceptions.RequestException as e:

                st.error(f"HTTP 请求失败：{e}")

            except Exception as e:

                st.error(f"发生未知错误：{e}")
