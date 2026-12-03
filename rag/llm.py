
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, APIStatusError


# 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 加载项目根目录的 .env
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=False)


class QwenLLM:

    def __init__(self):

        # 读取环境变量
        api_key = os.getenv("DASHSCOPE_API_KEY")
        base_url = os.getenv("QWEN_BASE_URL")

        self.model_name = os.getenv(
            "QWEN_MODEL",
            "qwen3.8-flash"
        )

        # 检查配置
        if not api_key:
            raise ValueError(
                "没有读取到 DASHSCOPE_API_KEY"
            )

        if not base_url:
            raise ValueError(
                "没有读取到 QWEN_BASE_URL"
            )

        print("Qwen 模型：", self.model_name)
        print("API Key 已读取：", bool(api_key))
        print("Base URL：", base_url)

        # 初始化客户端
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url.rstrip("/")
        )

        print("Qwen API 客户端初始化成功！")

    def chat(self, messages):

        try:

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.2
            )

            return response.choices[0].message.content

        except APIStatusError as error:

            print("\n========== API 错误详情 ==========")

            print("HTTP 状态码：", error.status_code)
            print("错误响应：", error.response.text)
            print("Request ID：", error.request_id)

            print("==================================")

            raise

        except Exception as error:

            print("其他错误：", repr(error))

            raise
