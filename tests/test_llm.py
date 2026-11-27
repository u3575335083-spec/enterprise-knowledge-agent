import pytest
from unittest.mock import MagicMock

import rag.llm as llm_module


class FakeAPIStatusError(Exception):
    """模拟 OpenAI API 状态错误。"""

    def __init__(self):
        self.status_code = 401
        self.response = MagicMock()
        self.response.text = "Unauthorized"
        self.request_id = "req-test-123"


def create_llm(monkeypatch, model_name=None):
    """创建使用 Mock 客户端的 QwenLLM。"""

    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-api-key")
    monkeypatch.setenv(
        "QWEN_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1///"
    )

    if model_name is None:
        monkeypatch.delenv("QWEN_MODEL", raising=False)
    else:
        monkeypatch.setenv("QWEN_MODEL", model_name)

    fake_client = MagicMock()
    captured_kwargs = {}

    def fake_openai(**kwargs):
        captured_kwargs.update(kwargs)
        return fake_client

    monkeypatch.setattr(
        llm_module,
        "OpenAI",
        fake_openai
    )

    llm = llm_module.QwenLLM()

    return llm, fake_client, captured_kwargs


def test_init_missing_api_key(monkeypatch):
    """缺少 API Key 时应抛出 ValueError。"""

    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setenv(
        "QWEN_BASE_URL",
        "https://example.com/v1"
    )

    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        llm_module.QwenLLM()


def test_init_missing_base_url(monkeypatch):
    """缺少 Base URL 时应抛出 ValueError。"""

    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-api-key")
    monkeypatch.delenv("QWEN_BASE_URL", raising=False)

    with pytest.raises(ValueError, match="QWEN_BASE_URL"):
        llm_module.QwenLLM()


def test_init_uses_default_model(monkeypatch):
    """未配置模型名称时应使用默认模型。"""

    llm, _, captured = create_llm(monkeypatch)

    assert llm.model_name == "qwen3.8-flash"
    assert captured["api_key"] == "test-api-key"
    assert captured["base_url"] == (
        "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )


def test_init_uses_custom_model(monkeypatch):
    """支持通过环境变量配置模型名称。"""

    llm, _, _ = create_llm(
        monkeypatch,
        model_name="qwen-plus"
    )

    assert llm.model_name == "qwen-plus"


def test_chat_success(monkeypatch):
    """正常调用 API 时应返回模型回答。"""

    llm, fake_client, _ = create_llm(monkeypatch)

    messages = [
        {"role": "user", "content": "你好"}
    ]

    fake_client.chat.completions.create.return_value = (
        MagicMock(
            choices=[
                MagicMock(
                    message=MagicMock(content="你好，有什么可以帮你？")
                )
            ]
        )
    )

    result = llm.chat(messages)

    assert result == "你好，有什么可以帮你？"

    fake_client.chat.completions.create.assert_called_once_with(
        model="qwen3.8-flash",
        messages=messages,
        temperature=0.2
    )


def test_chat_api_status_error_should_propagate(monkeypatch):
    """API 状态错误应记录信息并向上层抛出。"""

    llm, fake_client, _ = create_llm(monkeypatch)

    monkeypatch.setattr(
        llm_module,
        "APIStatusError",
        FakeAPIStatusError
    )

    fake_client.chat.completions.create.side_effect = (
        FakeAPIStatusError()
    )

    with pytest.raises(FakeAPIStatusError):
        llm.chat([
            {"role": "user", "content": "测试"}
        ])


def test_chat_other_exception_propagates(monkeypatch):
    """其他异常应正常向上层传播。"""

    llm, fake_client, _ = create_llm(monkeypatch)

    fake_client.chat.completions.create.side_effect = (
        RuntimeError("模拟网络连接失败")
    )

    with pytest.raises(RuntimeError, match="模拟网络连接失败"):
        llm.chat([
            {"role": "user", "content": "测试"}
        ])