
import streamlit as st

from api_client import (
    check_backend,
    send_chat_request
)


# =========================
# 1. 页面配置
# =========================

st.set_page_config(
    page_title="企业知识库 Agent",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 企业知识库 Agent")

st.caption(
    "基于 Streamlit + FastAPI + LangGraph + RAG 构建"
)


# =========================
# 2. 初始化对话历史
# =========================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================
# 3. 侧边栏
# =========================

with st.sidebar:

    st.header("控制面板")

    st.write("企业知识库问答系统")

    if st.button("清空当前对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.subheader("后端状态")

    is_online, backend_info = check_backend()

    if is_online:
        st.success("FastAPI 后端连接正常")
    else:
        st.error("FastAPI 后端未连接")
        st.caption(str(backend_info))

    st.divider()

    top_k = st.slider(
        "检索文本块数量",
        min_value=1,
        max_value=10,
        value=3
    )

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


# =========================
# 4. 展示历史消息
# =========================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("查看参考来源"):

                    for index, source in enumerate(sources, 1):

                        st.write(f"资料 {index}")

                        if isinstance(source, dict):

                            st.write(
                                "文件：",
                                source.get(
                                    "source",
                                    source.get("file_name", "未知")
                                )
                            )

                            st.write(
                                "文本块：",
                                source.get("chunk_index", source.get("chunk", "未知"))
                            )

                            st.write(
                                "检索距离：",
                                source.get("distance", "未知")
                            )

                        else:
                            st.write(source)


# =========================
# 5. 接收用户问题
# =========================

question = st.chat_input(
    "请输入你的企业知识库问题..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    chat_history = [
        {
            "role": message["role"],
            "content": message["content"]
        }
        for message in st.session_state.messages[:-1]
    ]

    # 调用 FastAPI
    with st.chat_message("assistant"):

        with st.spinner("Agent 正在思考，请稍候..."):

            try:

                result = send_chat_request(
                    question=question,
                    chat_history=chat_history,
                    top_k=top_k,
                    retrieval_mode=retrieval_mode
                )

                answer = result.get(
                    "answer",
                    "后端没有返回 answer 字段。"
                )

                sources = result.get("sources", [])

                st.markdown(answer)

                if sources:

                    with st.expander("查看参考来源"):

                        for index, source in enumerate(sources, 1):

                            st.write(f"资料 {index}")

                            if isinstance(source, dict):
                                st.json(source)
                            else:
                                st.write(source)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(f"请求失败：{e}")

    st.rerun()
