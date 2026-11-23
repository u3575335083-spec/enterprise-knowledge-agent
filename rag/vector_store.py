
import hashlib
import re

import chromadb
import jieba
from rank_bm25 import BM25Okapi


class ChromaVectorStore:
    """
    ChromaDB 向量数据库管理类。

    负责：
    1. 文本块向量入库
    2. 向量相似度检索
    3. BM25 中文关键词检索
    4. Hybrid Search 混合检索
    5. RRF 排名融合
    6. 文档文本块查询
    7. 文档及指定文本块删除
    8. 文档列表管理
    """

    def __init__(self, persist_directory="./data/chroma_db"):
        # 创建持久化数据库
        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        # 创建或获取知识库集合
        self.collection = self.client.get_or_create_collection(
            name="enterprise_knowledge",
            metadata={"hnsw:space": "cosine"}
        )

        print("ChromaDB 向量数据库初始化成功！")

    def add_chunks(self, chunks, embeddings):
        """
        将文本块及其 Embedding 写入 ChromaDB。
        """

        if len(chunks) != len(embeddings):
            raise ValueError("文本块数量与向量数量不一致")

        if not chunks:
            return

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            text = chunk["text"]
            metadata = chunk["metadata"]

            # 使用文档身份、版本和文本内容生成稳定 ID
            raw_id = (
                str(metadata.get("source", "unknown"))
                + str(metadata.get("document_id", "legacy"))
                + str(metadata.get("version", 1))
                + str(metadata.get("page", ""))
                + str(metadata.get("chunk_index", ""))
                + text
            )

            chunk_id = hashlib.sha256(
                raw_id.encode("utf-8")
            ).hexdigest()

            ids.append(chunk_id)
            documents.append(text)

            # ChromaDB metadata 不接受 None
            clean_metadata = {
                key: value
                for key, value in metadata.items()
                if value is not None
                and isinstance(value, (str, int, float, bool))
            }

            metadatas.append(clean_metadata)

        # 转换 Embedding 为普通 Python 列表
        embedding_list = (
            embeddings.tolist()
            if hasattr(embeddings, "tolist")
            else embeddings
        )

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embedding_list
        )

        print(f"成功保存 {len(chunks)} 个文本块")

    def search(self, query_embedding, top_k=3):
        """
        根据查询向量检索相似文本块。

        返回 ChromaDB 原始检索结果。
        """

        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        collection_count = self.collection.count()

        if collection_count == 0:
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]]
            }

        query_vector = (
            query_embedding.tolist()
            if hasattr(query_embedding, "tolist")
            else query_embedding
        )

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, collection_count)
        )

        return results

    @staticmethod
    def _tokenize(text):
        """
        使用 jieba 对中文文本进行分词。

        过滤空白字符和纯标点符号。
        保留中文、英文和数字。
        """

        if not isinstance(text, str) or not text.strip():
            return []

        tokens = jieba.lcut(text.strip())

        return [
            token.strip().lower()
            for token in tokens
            if token.strip()
            and re.search(
                r"[\u4e00-\u9fffA-Za-z0-9]",
                token
            )
        ]

    def keyword_search(self, query, top_k=3):
        """
        使用 BM25 进行中文关键词检索。

        每次检索都从 ChromaDB 获取当前文档，
        保证文档上传、更新和删除后检索数据保持同步。

        返回：
            [
                {
                    "id": 文本块ID,
                    "text": 文本内容,
                    "metadata": 文档元数据,
                    "score": BM25分数
                }
            ]
        """

        if not isinstance(query, str) or not query.strip():
            return []

        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        # 1. 获取当前知识库中的所有文本块
        collection_data = self.collection.get(
            include=["documents", "metadatas"]
        )

        ids = collection_data.get("ids", [])
        documents = collection_data.get("documents", [])
        metadatas = collection_data.get("metadatas", [])

        if not documents:
            print("BM25 检索：知识库为空。")
            return []

        # 2. 对查询进行中文分词
        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        # 3. 对知识库文本块进行分词
        tokenized_corpus = [
            self._tokenize(document or "")
            for document in documents
        ]

        # 4. 排除空文本块
        valid_items = [
            {
                "id": ids[index],
                "text": documents[index],
                "metadata": (
                    metadatas[index]
                    if metadatas and metadatas[index]
                    else {}
                ),
                "tokens": tokens
            }
            for index, tokens in enumerate(tokenized_corpus)
            if tokens
        ]

        if not valid_items:
            return []

        tokenized_corpus = [
            item["tokens"]
            for item in valid_items
        ]

        # 5. 构建 BM25 索引
        bm25 = BM25Okapi(tokenized_corpus)

        # 6. 计算每个文本块的 BM25 分数
        scores = bm25.get_scores(query_tokens)

        query_token_set = set(query_tokens)

        results = []

        for index, score in enumerate(scores):
            item = valid_items[index]

            # 至少有一个查询关键词命中才保留
            if not query_token_set.intersection(item["tokens"]):
                continue

            results.append({
                "id": item["id"],
                "text": item["text"],
                "metadata": item["metadata"],
                "score": float(score)
            })

        # 7. 按 BM25 分数从高到低排序
        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        # 8. 返回 Top-K 结果
        final_results = results[:top_k]

        print(
            f"BM25 检索完成："
            f"知识库 {len(documents)} 个文本块，"
            f"命中 {len(results)} 个，"
            f"返回 {len(final_results)} 个。"
        )

        return final_results

    def hybrid_search(
        self,
        query,
        query_embedding,
        top_k=3,
        candidate_k=10,
        rrf_k=60
    ):
        """
        混合检索：结合向量检索与 BM25 关键词检索。

        参数：
            query: 用户检索问题
            query_embedding: BGE 生成的查询向量
            top_k: 最终返回的文本块数量
            candidate_k: 两路检索各自召回的候选数量
            rrf_k: RRF 平滑参数

        返回：
            按 RRF 分数排序的文本块列表。
        """

        if not isinstance(query, str) or not query.strip():
            return []

        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        if candidate_k <= 0:
            raise ValueError("candidate_k 必须大于 0")

        if rrf_k <= 0:
            raise ValueError("rrf_k 必须大于 0")

        # 1. 执行向量检索
        vector_results = self.search(
            query_embedding=query_embedding,
            top_k=candidate_k
        )

        # 2. 执行 BM25 关键词检索
        keyword_results = self.keyword_search(
            query=query,
            top_k=candidate_k
        )

        # 3. 初始化融合结果字典
        fused_results = {}

        # 4. 获取向量检索结果
        vector_ids = vector_results.get("ids", [[]])[0]
        vector_documents = vector_results.get("documents", [[]])[0]
        vector_metadatas = vector_results.get("metadatas", [[]])[0]
        vector_distances = vector_results.get("distances", [[]])[0]

        # 5. 融合向量检索排名
        for rank, chunk_id in enumerate(vector_ids, start=1):

            index = rank - 1

            fused_results[chunk_id] = {
                "id": chunk_id,
                "text": vector_documents[index],
                "metadata": (
                    vector_metadatas[index]
                    if vector_metadatas[index]
                    else {}
                ),
                "rrf_score": 1.0 / (rrf_k + rank),
                "vector_rank": rank,
                "keyword_rank": None,
                "distance": float(vector_distances[index]),
                "bm25_score": None
            }

        # 6. 融合 BM25 检索排名
        for rank, item in enumerate(keyword_results, start=1):

            chunk_id = item["id"]

            if chunk_id not in fused_results:

                fused_results[chunk_id] = {
                    "id": chunk_id,
                    "text": item["text"],
                    "metadata": item["metadata"],
                    "rrf_score": 0.0,
                    "vector_rank": None,
                    "keyword_rank": None,
                    "distance": None,
                    "bm25_score": None
                }

            fused_results[chunk_id]["rrf_score"] += (
                1.0 / (rrf_k + rank)
            )

            fused_results[chunk_id]["keyword_rank"] = rank
            fused_results[chunk_id]["bm25_score"] = item["score"]

        # 7. 按融合分数从高到低排序
        results = sorted(
            fused_results.values(),
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        # 8. 返回最终 Top-K
        final_results = results[:top_k]

        print(
            f"混合检索完成："
            f"向量候选 {len(vector_ids)} 个，"
            f"BM25 候选 {len(keyword_results)} 个，"
            f"融合候选 {len(results)} 个，"
            f"最终返回 {len(final_results)} 个。"
        )

        return final_results

    def count(self):
        """
        返回知识库中的文本块总数。
        """

        return self.collection.count()

    def get_document_chunks(self, document_id):
        """
        查询指定 document_id 的全部文本块。
        """

        result = self.collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"]
        )

        return result

    def delete_chunks_by_ids(self, chunk_ids):
        """
        根据文本块 ID 删除指定文本块。

        只删除传入的 ID，不影响其他文档和历史数据。
        """

        if not chunk_ids:
            return 0

        self.collection.delete(
            ids=chunk_ids
        )

        return len(chunk_ids)

    def delete_document(self, document_id):
        """
        删除指定 document_id 对应的全部文本块。
        """

        result = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"]
        )

        ids = result.get("ids", [])

        return self.delete_chunks_by_ids(ids)

    def list_documents(self):
        """
        根据文本块 metadata 汇总文档列表。
        """

        result = self.collection.get(
            include=["metadatas"]
        )

        documents = {}

        for metadata in result.get("metadatas", []):
            if not metadata:
                continue

            document_id = metadata.get("document_id")

            # 暂时跳过没有 document_id 的历史文档
            if not document_id:
                continue

            if document_id not in documents:
                documents[document_id] = {
                    "document_id": document_id,
                    "source": metadata.get("source"),
                    "file_type": metadata.get("file_type"),
                    "file_hash": metadata.get("file_hash"),
                    "version": metadata.get("version", 1),
                    "chunks": 0
                }

            documents[document_id]["chunks"] += 1

        return list(documents.values())

    def reset(self):
        """
        删除并重新创建知识库集合。

        仅用于明确要求完整重建知识库时。
        """

        self.client.delete_collection(
            name="enterprise_knowledge"
        )

        self.collection = self.client.get_or_create_collection(
            name="enterprise_knowledge",
            metadata={"hnsw:space": "cosine"}
        )

        print("知识库集合已经清空并重新创建！")
