
from rag.llm import QwenLLM


def main():

    llm = QwenLLM()

    messages = [
        {
            "role": "system",
            "content": "你是一个专业的中文 AI 助手。"
        },
        {
            "role": "user",
            "content": "请用简单的语言解释什么是 RAG。"
        }
    ]

    answer = llm.chat(messages)

    print("\nQwen 回答：")
    print(answer)


if __name__ == "__main__":
    main()
