
from sentence_transformers import CrossEncoder


class BGEReranker:
    """
    BGE Reranker 重排序模块。

    输入：
        用户问题 + Hybrid Search 检索到的候选文本块

    输出：
        按相关性分数从高到低排序的文本块
    """

    def __init__(
        self,
        model_name="BAAI/bge-reranker-base",
        device="cpu",
        max_length=512
    ):
        self.model_name = model_name
        self.device = device

        print("正在加载 BGE Reranker 模型...")

        self.model = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length
        )

        print("BGE Reranker 模型加载成功！")

    def rerank(
        self,
        query,
        documents,
        top_k=None,
        batch_size=8
    ):
        """
        对候选文本进行重排序。

        参数：
            query: 用户问题
            documents: Hybrid Search 返回的候选文本列表
            top_k: 最终返回数量，None 表示返回全部
            batch_size: 每批处理数量

        返回：
            按 rerank_score 降序排列的结果列表。
            原有字段会保留，并增加 rerank_score。
        """

        if not isinstance(query, str) or not query.strip():
            return []

        if not documents:
            return []

        if top_k is not None and top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        if batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")

        # 1. 构造 Query-Passage 文本对
        pairs = []

        for item in documents:
            text = item.get("text")

            if not isinstance(text, str) or not text.strip():
                pairs.append((query, ""))
            else:
                pairs.append((query, text))

        # 2. 使用 CrossEncoder 计算相关性分数
        scores = self.model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        # 检查模型返回的分数数量是否与候选文档数量一致
        if len(scores) != len(documents):
            raise ValueError(
                f"Reranker 返回的分数数量 ({len(scores)}) "
                f"与候选文档数量 ({len(documents)}) 不一致"
            )
        # 3. 将分数添加到原始检索结果
        reranked_results = []

        for item, score in zip(documents, scores):
            result = item.copy()
            result["rerank_score"] = float(score)
            reranked_results.append(result)

        # 4. 按 Reranker 分数从高到低排序
        reranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        # 5. 返回最终 Top-K
        if top_k is not None:
            reranked_results = reranked_results[:top_k]

        print(
            f"Reranker 重排序完成："
            f"输入 {len(documents)} 个候选，"
            f"输出 {len(reranked_results)} 个结果。"
        )

        return reranked_results
