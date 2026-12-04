
from pathlib import Path

from loaders.document_loader import load_directory
from rag.text_splitter import split_documents
from rag.embeddings import LocalEmbedding
from rag.vector_store import ChromaVectorStore


def main():

    # 1. 读取企业文档
    documents = load_directory(Path("data/raw"))

    print("读取文档数量：", len(documents))

    # 2. 切分文档
    chunks = split_documents(
        documents,
        chunk_size=120,
        overlap=20
    )

    print("文本块数量：", len(chunks))

    if not chunks:
        print("没有可入库的文本块")
        return

    # 3. 加载 BGE 模型
    embedding_model = LocalEmbedding()

    # 4. 生成文档向量
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.embed_documents(texts)

    # 5. 初始化 ChromaDB
    vector_store = ChromaVectorStore()

    # 6. 保存文本、向量和元数据
    vector_store.add_chunks(chunks, embeddings)

    print("数据库当前文本块数量：", vector_store.count())

    # 7. 测试用户问题
    query = "公司的工作时间是什么？"

    query_embedding = embedding_model.embed_query(query)

    results = vector_store.search(
        query_embedding,
        top_k=3
    )

    # 8. 输出检索结果
    print("\n用户问题：", query)
    print("\n检索结果：")

    for i in range(len(results["ids"][0])):

        print("\n排名：", i + 1)

        print("文本：", results["documents"][0][i])

        print("来源：", results["metadatas"][0][i])

        print(
            "距离：",
            round(results["distances"][0][i], 4)
        )


if __name__ == "__main__":
    main()
