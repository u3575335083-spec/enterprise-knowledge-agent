
from rag.text_splitter import split_documents


class DocumentIngestionService:
    """
    企业知识库文档入库服务。

    复用 RAGService 已初始化的 Embedding 和 Vector Store，
    不单独加载 BGE，也不创建新的 ChromaDB。
    """

    def __init__(self, rag_service):
        self.rag_service = rag_service

    def ingest_documents(
        self,
        documents,
        document_id=None,
        file_hash=None,
        version=1
    ):
        """
        接收 Loader 解析后的文档，完成切分、编码和入库。

        参数：
            documents: Loader 解析后的文档列表
            document_id: 文档唯一标识
            file_hash: 原始文件内容的 SHA256
            version: 文档版本号，默认为 1
        """

        # 1. 检查文档
        if not documents:
            return {
                "success": False,
                "message": "没有读取到有效文档内容",
                "chunks": 0
            }

        # 2. 文档切分
        chunks = split_documents(
            documents,
            chunk_size=300,
            overlap=50
        )

        if not chunks:
            return {
                "success": False,
                "message": "文档切分后没有生成有效文本块",
                "chunks": 0
            }

        # 3. 提取文本
        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        # 4. 使用现有 BGE 模型生成向量
        embeddings = self.rag_service.embedding_model.embed_documents(
            texts
        )

        # 5. 添加文档管理元数据
        for chunk in chunks:
            metadata = chunk["metadata"]

            if document_id is not None:
                metadata["document_id"] = document_id
                metadata["version"] = version

            if file_hash is not None:
                metadata["file_hash"] = file_hash

        # 6. 写入当前 RAG 使用的 ChromaDB
        self.rag_service.vector_store.add_chunks(
            chunks,
            embeddings
        )

        # 7. 返回入库结果
        return {
            "success": True,
            "message": "文档入库成功",
            "document_id": document_id,
            "version": version,
            "chunks": len(chunks),
            "collection_count": self.rag_service.vector_store.count()
        }
