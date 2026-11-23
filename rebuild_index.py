
from pathlib import Path

from loaders.document_loader import load_directory
from rag.text_splitter import split_documents
from rag.embeddings import LocalEmbedding
from rag.vector_store import ChromaVectorStore


def main():

    # 1. 读取企业文档
    documents = load_directory(
        Path("data/raw")
    )

    print("读取的内容单元数量：", len(documents))

    if not documents:
        print("没有找到可读取的文档。")
        return

    # 2. 重新切分文档
    chunks = split_documents(
        documents,
        chunk_size=120,
        overlap=20
    )

    print("重新生成的 Chunk 数量：", len(chunks))

    if not chunks:
        print("没有生成有效文本块。")
        return

    # 3. 加载 BGE 模型
    embedding_model = LocalEmbedding()

    # 4. 生成向量
    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_model.embed_documents(
        texts
    )

    # 5. 初始化向量数据库
    vector_store = ChromaVectorStore()

    # 6. 清空旧集合并重新入库
    vector_store.reset()

    vector_store.add_chunks(
        chunks,
        embeddings
    )

    print("\n知识库重建完成！")
    print("当前数据库 Chunk 数量：", vector_store.count())

    # 7. 展示 Chunk 内容及来源
    for index, chunk in enumerate(chunks):

        print("\n" + "=" * 50)

        print("Chunk 编号：", index)

        print("内容：")
        print(chunk["text"])

        print("Metadata：")
        print(chunk["metadata"])


if __name__ == "__main__":
    main()
