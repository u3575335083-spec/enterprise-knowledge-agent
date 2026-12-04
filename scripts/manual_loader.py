
from pathlib import Path

from loaders.document_loader import load_directory


def main():
    data_dir = Path("data/raw")

    documents = load_directory(data_dir)

    print("=" * 50)
    print("企业知识库文档读取测试")
    print("=" * 50)

    print(f"读取到 {len(documents)} 个文档内容单元")

    for index, document in enumerate(documents):
        print(f"\n第 {index + 1} 个内容单元")

        print("来源：", document["metadata"]["source"])
        print("类型：", document["metadata"]["file_type"])
        print("页码：", document["metadata"]["page"])

        print("文本内容：")
        print(document["text"][:300])

        print("-" * 50)


if __name__ == "__main__":
    main()
