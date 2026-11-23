
"""
RAG 检索质量评估

对比三种检索方案：
1. Vector Search
2. Hybrid Search（Vector + BM25 + RRF）
3. Hybrid Search + BGE Reranker

原有评估指标：
- Recall@1
- Recall@3
- Recall@5
- MRR

Day 09-13 新增：
- Complete Evidence@1
- Complete Evidence@3
- Complete Evidence@5
- Mean Gold Evidence Rank

多证据诊断：
- 针对存在多个 Gold Evidence 的问题，
  分别打印三种检索方案的证据排名。
- 当前重点分析 Q15。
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

# 需要打印 Reranker 候选文本的问题编号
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
    """

    if not results:
        return []

    return [
        item["id"]
        for item in results[:top_k]
        if item.get("id")
    ]


# ============================================================
# 4. 打印全部评估指标
# ============================================================

def print_metrics(title, metrics):
    """
    打印原有指标和 Day 09-13 新增指标。
    """

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    print("\n一、普通检索指标")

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

    print("\n二、多证据检索指标")

    print(
        f"Complete Evidence@1: "
        f"{metrics['Complete Evidence@1']:.4f}"
    )

    print(
        f"Complete Evidence@3: "
        f"{metrics['Complete Evidence@3']:.4f}"
    )

    print(
        f"Complete Evidence@5: "
        f"{metrics['Complete Evidence@5']:.4f}"
    )

    print(
        f"Mean Gold Evidence Rank: "
        f"{metrics['Mean Gold Evidence Rank']:.4f}"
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

            source = (
                metadata.get("source")
                or metadata.get("filename")
                or metadata.get("file_name")
                or "未知"
            )

            passage = result.get("text") or ""

            # 清理 BOM 和特殊控制字符
            passage = (
                passage
                .replace("\ufeff", "")
                .replace("\ufffd", "")
                .replace("\x00", "")
            )

            safe_passage = (
                passage[:500]
                .replace("\n", " ")
                .replace("\r", " ")
            )

            print(f"      Source: {source}")
            print(f"      Text: {safe_passage}")


# ============================================================
# 6. 多证据排名诊断
# ============================================================

def print_multi_evidence_diagnostics(
    index,
    question,
    relevant_ids,
    vector_ids,
    hybrid_ids,
    rerank_ids
):
    """
    对具有多个 Gold Evidence 的问题进行专项诊断。

    输出：
    - 每个 Gold Evidence 的排名
    - 未命中证据的惩罚排名
    - Top-3 是否包含全部证据
    - Top-5 是否包含全部证据
    """

    # 单证据问题不需要执行多证据专项分析
    if len(relevant_ids) <= 1:
        return

    print("\n" + "=" * 65)
    print(f"多证据专项诊断：Q{index}")
    print(f"问题：{question}")
    print("=" * 65)

    methods = {
        "Vector Search": vector_ids,
        "Hybrid Search": hybrid_ids,
        "Hybrid + BGE Reranker": rerank_ids,
    }

    for method_name, retrieved_ids in methods.items():

        rank_map = {
            chunk_id: rank
            for rank, chunk_id in enumerate(
                retrieved_ids,
                start=1
            )
        }

        missing_rank = len(retrieved_ids) + 1

        gold_ranks = [
            rank_map.get(chunk_id, missing_rank)
            for chunk_id in relevant_ids
        ]

        top_3 = set(retrieved_ids[:3])
        top_5 = set(retrieved_ids[:5])

        complete_top_3 = relevant_ids.issubset(top_3)
        complete_top_5 = relevant_ids.issubset(top_5)

        print(f"\n[{method_name}]")

        for evidence_index, (chunk_id, rank) in enumerate(
            zip(relevant_ids, gold_ranks),
            start=1
        ):

            if chunk_id in rank_map:
                rank_text = f"Rank {rank}"
            else:
                rank_text = f"未命中（惩罚排名 {rank}）"

            print(
                f"  Gold Evidence {evidence_index}: "
                f"{rank_text}"
            )

            print(f"  Chunk ID: {chunk_id}")

        print(
            f"  Gold Evidence 排名：{gold_ranks}"
        )

        print(
            f"  Top-3 完整证据命中："
            f"{'是' if complete_top_3 else '否'}"
        )

        print(
            f"  Top-5 完整证据命中："
            f"{'是' if complete_top_5 else '否'}"
        )


# ============================================================
# 7. 主评估流程
# ============================================================

def main():

    print("=" * 65)
    print("RAG 检索质量评估开始")
    print("=" * 65)

    print(f"\n评估问题数量：{len(EVAL_DATASET)}")
    print(f"Top K：{TOP_K}")
    print(f"Candidate K：{CANDIDATE_K}")

    # --------------------------------------------------------
    # 7.1 初始化模型和数据库
    # --------------------------------------------------------

    print("\n正在初始化 Embedding 模型...")

    embedding = LocalEmbedding()

    print("\n正在初始化 ChromaDB...")

    vector_store = ChromaVectorStore()

    print("\n正在初始化 BGE Reranker...")

    reranker = BGEReranker()

    print("\n所有组件初始化完成。")

    # --------------------------------------------------------
    # 7.2 保存三种检索方案的评估结果
    # --------------------------------------------------------

    vector_all_results = []
    hybrid_all_results = []
    rerank_all_results = []

    all_relevant_ids = []

    # --------------------------------------------------------
    # 7.3 遍历评估数据集
    # --------------------------------------------------------

    for index, item in enumerate(
        EVAL_DATASET,
        start=1
    ):

        question = item["question"]

        relevant_ids = set(
            item["relevant_chunk_ids"]
        )

        print("\n" + "=" * 65)
        print(f"测试问题 {index}/{len(EVAL_DATASET)}")
        print(f"问题：{question}")
        print("=" * 65)

        print("\n正确文本块 ID：")

        for chunk_id in sorted(relevant_ids):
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

        # 提取 Reranker 排名
        rerank_ids = [
            result["id"]
            for result in reranked_results
            if result.get("id")
        ]

        # 打印 Reranker 排名和候选文本
        print_reranker_diagnostics(
            index=index,
            reranked_results=reranked_results,
            relevant_ids=relevant_ids
        )

        # ====================================================
        # D. 多证据专项诊断
        # ====================================================

        print_multi_evidence_diagnostics(
            index=index,
            question=question,
            relevant_ids=relevant_ids,
            vector_ids=vector_ids,
            hybrid_ids=hybrid_ids,
            rerank_ids=rerank_ids
        )

        # ====================================================
        # E. 保存评估结果
        # ====================================================

        vector_all_results.append(
            vector_ids
        )

        hybrid_all_results.append(
            hybrid_ids
        )

        rerank_all_results.append(
            rerank_ids
        )

        all_relevant_ids.append(
            relevant_ids
        )

    # ========================================================
    # 8. 计算评估指标
    # ========================================================

    print("\n\n")
    print("=" * 65)
    print("全部问题检索完成，开始计算评估指标")
    print("=" * 65)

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
    # 9. 输出最终对比结果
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
    # 10. 实验总结
    # ========================================================

    print("\n" + "=" * 65)
    print("实验完成")
    print("=" * 65)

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

    print("\n三种检索方案的 Complete Evidence@5 对比：")

    print(
        f"Vector Search: "
        f"{vector_metrics['Complete Evidence@5']:.4f}"
    )

    print(
        f"Hybrid Search: "
        f"{hybrid_metrics['Complete Evidence@5']:.4f}"
    )

    print(
        f"Hybrid + Reranker: "
        f"{rerank_metrics['Complete Evidence@5']:.4f}"
    )

    print("\n检索质量评估结束。")


# ============================================================
# 11. 程序入口
# ============================================================

if __name__ == "__main__":
    main()
