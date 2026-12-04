
from pathlib import Path

from loaders.document_loader import load_directory
from rag.text_splitter import split_documents


def main():

    # 第一步：读取文档
    data_dir = Path("data/raw")

    documents = load_directory(data_dir)

    print(f"成功读取 {len(documents)} 个文档内容单元")

    # 第二步：切分文档
    chunks = split_documents(
        documents,
        chunk_size=50,
        overlap=10
    )

    print(f"总共生成 {len(chunks)} 个文本块")

    # 第三步：输出结果
    for index, chunk in enumerate(chunks):

        print("\n" + "=" * 50)

        print(f"Chunk 编号：{index}")

        print("文本内容：")
        print(chunk["text"])

        print("元数据信息：")
        print(chunk["metadata"])


if __name__ == "__main__":
    main()
