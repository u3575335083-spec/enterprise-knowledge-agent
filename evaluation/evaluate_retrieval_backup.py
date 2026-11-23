
"""
RAG 检索质量评估

对比三种检索方案：
1. Vector Search
2. Hybrid Search（Vector + BM25 + RRF）
3. Hybrid Search + BGE Reranker

评估指标：
- Recall@1
- Recall@3
- Recall@5
- MRR

Day 09-8：
针对 Q6、Q9、Q13、Q15、Q20 打印 Reranker 候选文本，
用于分析重排序退化原因。
"""

import sys

# Windows 控制台和文件重定向统一使用 UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="replace"
    )

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(
        encoding="utf-8",
        errors="replace"
    )


from rag.embeddings import LocalEmbedding
from rag.vector_store import ChromaVectorStore
from rag.reranker import BGEReranker

from evaluation.eval_dataset import EVAL_DATASET
from evaluation.metrics import evaluate_metrics


# ============================================================
# 1. 全局配置
# ============================================================

TOP_K = 5
CANDIDATE_K = 10

# 需要打印候选文本的问题编号
DIAGNOSTIC_QUESTIONS = {6, 9, 13, 15, 20}


# ============================================================
# 2. 提取 Vector Search 的文档 ID
# ============================================================

def extract_vector_ids(results, top_k=TOP_K):
    """
    从 ChromaDB 向量检索结果中提取文本块 ID。

    ChromaDB 返回结构：
    {
        "ids": [[...]],
        "documents": [[...]],
        "metadatas": [[...]],
        "distances": [[...]]
    }
    """

    if not results:
        return []

    ids = results.get("ids", [])

    if not ids:
        return []

    # ChromaDB query 返回二维列表
    if isinstance(ids[0], list):
        ids = ids[0]

    return ids[:top_k]


# ============================================================
# 3. 提取 Hybrid Search 的文档 ID
# ============================================================

def extract_hybrid_ids(results, top_k=TOP_K):
    """
    从 Hybrid Search 结果中提取文本块 ID。

    Hybrid Search 返回：
    [
        {
            "id": "...",
            "text": "...",
            "metadata": {...},
            "rrf_score": ...
        }
    ]
    """

    if not results:
        return []

    return [
        item["id"]
        for item in results[:top_k]
        if item.get("id")
    ]


# ============================================================
# 4. 打印评估指标
# ============================================================

def print_metrics(title, metrics):
    """
    打印 Recall@K 和 MRR。
    """

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    print(
        f"Recall@1: {metrics['Recall@1']:.4f}"
    )

    print(
        f"Recall@3: {metrics['Recall@3']:.4f}"
    )

    print(
        f"Recall@5: {metrics['Recall@5']:.4f}"
    )

    print(
        f"MRR:      {metrics['MRR']:.4f}"
    )


# ============================================================
# 5. 打印 Reranker 候选文本
# ============================================================

def print_reranker_diagnostics(
    index,
    reranked_results,
    relevant_ids
):
    """
    打印指定问题的 Reranker Top-K 候选。

    输出：
    - 排名
    - Chunk ID
    - Reranker Score
    - Source
    - Text
    """

    print("\nHybrid + Reranker 排名：")

    for rank, result in enumerate(
        reranked_results[:TOP_K],
        start=1
    ):

        chunk_id = result["id"]

        rerank_score = result.get(
            "rerank_score"
        )

        marker = (
            " [正确]"
            if chunk_id in relevant_ids
            else ""
        )

        if rerank_score is None:
            score_text = "N/A"
        else:
            score_text = f"{rerank_score:.6f}"

        print(
            f"  {rank}. "
            f"ID: {chunk_id} | "
            f"Rerank Score: {score_text}"
            f"{marker}"
        )

        # 只针对指定问题打印候选文本
        if index in DIAGNOSTIC_QUESTIONS:

            metadata = result.get("metadata") or {}

            # 获取文档来源
            source = (
                metadata.get("source")
                or metadata.get("filename")
                or metadata.get("file_name")
                or "未知"
            )

            # 获取文本
            passage = result.get("text") or ""

            # 清理 BOM 和特殊控制字符
            passage = (
                passage
                .replace("\ufeff", "")
                .replace("\ufffd", "")
                .replace("\x00", "")
            )

            # 清理换行，避免日志过于分散
            safe_passage = (
                passage[:500]
                .replace("\n", " ")
                .replace("\r", " ")
            )

            print(f"      Source: {source}")
            print(f"      Text: {safe_passage}")


# ============================================================
# 6. 主评估流程
# ============================================================

def main():

    print("=" * 60)
    print("RAG 检索质量评估开始")
    print("=" * 60)

    print(f"\n评估问题数量：{len(EVAL_DATASET)}")
    print(f"Top K：{TOP_K}")
    print(f"Candidate K：{CANDIDATE_K}")

    # --------------------------------------------------------
    # 6.1 初始化模型和数据库
    # --------------------------------------------------------

    print("\n正在初始化 Embedding 模型...")

    embedding = LocalEmbedding()

    print("\n正在初始化 ChromaDB...")

    vector_store = ChromaVectorStore()

    print("\n正在初始化 BGE Reranker...")

    reranker = BGEReranker()

    print("\n所有组件初始化完成。")

    # --------------------------------------------------------
    # 6.2 保存三种检索方案的评估结果
    # --------------------------------------------------------

    vector_all_results = []
    hybrid_all_results = []
    rerank_all_results = []

    all_relevant_ids = []

    # --------------------------------------------------------
    # 6.3 遍历评估数据集
    # --------------------------------------------------------

    for index, item in enumerate(
        EVAL_DATASET,
        start=1
    ):

        question = item["question"]

        relevant_ids = set(
            item["relevant_chunk_ids"]
        )

        print("\n" + "=" * 60)
        print(f"测试问题 {index}/{len(EVAL_DATASET)}")
        print(f"问题：{question}")
        print("=" * 60)

        print("\n正确文本块 ID：")

        for chunk_id in relevant_ids:
            print(f"  {chunk_id}")

        # ====================================================
        # A. Vector Search
        # ====================================================

        query_embedding = embedding.embed_query(
            question
        )

        vector_results = vector_store.search(
            query_embedding=query_embedding,
            top_k=CANDIDATE_K
        )

        vector_ids = extract_vector_ids(
            vector_results,
            top_k=TOP_K
        )

        print("\nVector Search 排名：")

        for rank, chunk_id in enumerate(
            vector_ids,
            start=1
        ):

            marker = (
                " [正确]"
                if chunk_id in relevant_ids
                else ""
            )

            print(
                f"  {rank}. {chunk_id}{marker}"
            )

        # ====================================================
        # B. Hybrid Search
        # ====================================================

        hybrid_results = vector_store.hybrid_search(
            query=question,
            query_embedding=query_embedding,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K
        )

        hybrid_ids = extract_hybrid_ids(
            hybrid_results,
            top_k=TOP_K
        )

        print("\nHybrid Search 排名：")

        for rank, chunk_id in enumerate(
            hybrid_ids,
            start=1
        ):

            marker = (
                " [正确]"
                if chunk_id in relevant_ids
                else ""
            )

            print(
                f"  {rank}. {chunk_id}{marker}"
            )

        # ====================================================
        # C. Hybrid Search + BGE Reranker
        # ====================================================

        reranked_results = reranker.rerank(
            query=question,
            documents=hybrid_results,
            top_k=TOP_K
        )

        # 打印 Reranker 排名
        print_reranker_diagnostics(
            index=index,
            reranked_results=reranked_results,
            relevant_ids=relevant_ids
        )

        # ====================================================
        # D. 保存评估结果
        # ====================================================

        vector_all_results.append(
            vector_ids
        )

        hybrid_all_results.append(
            hybrid_ids
        )

        rerank_ids = [
            result["id"]
            for result in reranked_results
            if result.get("id")
        ]

        rerank_all_results.append(
            rerank_ids
        )

        all_relevant_ids.append(
            relevant_ids
        )

    # ========================================================
    # 7. 计算评估指标
    # ========================================================

    print("\n\n")
    print("=" * 60)
    print("全部问题检索完成，开始计算评估指标")
    print("=" * 60)

    vector_metrics = evaluate_metrics(
        vector_all_results,
        all_relevant_ids
    )

    hybrid_metrics = evaluate_metrics(
        hybrid_all_results,
        all_relevant_ids
    )

    rerank_metrics = evaluate_metrics(
        rerank_all_results,
        all_relevant_ids
    )

    # ========================================================
    # 8. 输出最终对比结果
    # ========================================================

    print_metrics(
        "1. Vector Search",
        vector_metrics
    )

    print_metrics(
        "2. Hybrid Search",
        hybrid_metrics
    )

    print_metrics(
        "3. Hybrid Search + BGE Reranker",
        rerank_metrics
    )

    # ========================================================
    # 9. 实验总结
    # ========================================================

    print("\n" + "=" * 60)
    print("实验完成")
    print("=" * 60)

    print(f"评估问题总数：{len(EVAL_DATASET)}")

    print("\n三种检索方案的 MRR 对比：")

    print(
        f"Vector Search: "
        f"{vector_metrics['MRR']:.4f}"
    )

    print(
        f"Hybrid Search: "
        f"{hybrid_metrics['MRR']:.4f}"
    )

    print(
        f"Hybrid + Reranker: "
        f"{rerank_metrics['MRR']:.4f}"
    )

    print("\n检索质量评估结束。")


# ============================================================
# 10. 程序入口
# ============================================================

if __name__ == "__main__":
    main()
