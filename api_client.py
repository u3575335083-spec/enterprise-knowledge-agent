
import os
import requests

# FastAPI 后端地址，可通过环境变量切换本地和 Docker 环境
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def check_backend():
    """
    检查 FastAPI 后端是否正常运行
    """
    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=5
        )

        response.raise_for_status()
        return True, response.json()

    except requests.exceptions.RequestException as e:
        return False, str(e)


def send_chat_request(
    question,
    chat_history=None,
    top_k=3,
    retrieval_mode="hybrid"
):
    """
    向 FastAPI 发送聊天请求

    参数：
        question: 用户问题
        chat_history: 历史对话
        top_k: 检索文本块数量
        retrieval_mode: 检索模式
    """

    if chat_history is None:
        chat_history = []

    payload = {
        "question": question,
        "chat_history": chat_history,
        "top_k": top_k,
        "retrieval_mode": retrieval_mode
    }

    try:
        response = requests.post(
            f"{API_BASE_URL}/chat",
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.Timeout:
        raise RuntimeError("请求超时，请检查后端或模型服务。")

    except requests.exceptions.ConnectionError:
        raise RuntimeError("无法连接 FastAPI，请确认后端已经启动。")

    except requests.exceptions.HTTPError as e:
        detail = response.text
        raise RuntimeError(
            f"后端请求失败：{e}\n详细信息：{detail}"
        )

    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"请求异常：{e}")
