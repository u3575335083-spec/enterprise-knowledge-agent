
"""
Day 09-10：Reranker Candidate-K Ablation Study

实验目标：
比较不同 Reranker 候选数量对检索排序质量的影响。

固定条件：
1. Embedding：BAAI/bge-small-zh-v1.5
2. Reranker：BAAI/bge-reranker-base
3. 最终返回数量：Top 5
4. RRF 参数：使用 vector_store.hybrid_search 默认配置

实验变量：
Candidate-K = 5、7、9

评估指标：
- Recall@1
- Recall@3
- Recall@5
- MRR

注意：
本实验不修改原始 RAG 组件，也不修改 ChromaDB 数据。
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
# 1. 实验配置
# ============================================================

TOP_K = 5

# 只改变送给 Reranker 的候选数量
CANDIDATE_K_VALUES = [5, 7, 9]

# 重点观察的问题编号
DIAGNOSTIC_QUESTIONS = {6, 9, 13, 15, 20}


# ============================================================
# 2. 提取 Vector Search 文档 ID
# ============================================================

def extract_vector_ids(results, top_k=TOP_K):

    if not results:
        return []

    ids = results.get("ids", [])

    if not ids:
        return []

    if isinstance(ids[0], list):
        ids = ids[0]

    return ids[:top_k]


# ============================================================
# 3. 提取 Hybrid Search 文档 ID
# ============================================================

def extract_hybrid_ids(results, top_k=TOP_K):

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

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    print(f"Recall@1: {metrics['Recall@1']:.4f}")
    print(f"Recall@3: {metrics['Recall@3']:.4f}")
    print(f"Recall@5: {metrics['Recall@5']:.4f}")
    print(f"MRR:      {metrics['MRR']:.4f}")


# ============================================================
# 5. 打印指定问题的 Reranker 排名
# ============================================================

def print_diagnostics(
    question_index,
    candidate_k,
    reranked_results,
    relevant_ids
):

    if question_index not in DIAGNOSTIC_QUESTIONS:
        return

    print(
        f"\n[诊断] Q{question_index} | "
        f"Candidate-K={candidate_k}"
    )

    for rank, result in enumerate(
        reranked_results,
        start=1
    ):

        chunk_id = result["id"]

        score = result.get("rerank_score")

        metadata = result.get("metadata") or {}

        source = (
            metadata.get("source")
            or metadata.get("filename")
            or metadata.get("file_name")
            or "未知"
        )

        marker = (
            " [正确]"
            if chunk_id in relevant_ids
            else ""
        )

        score_text = (
            f"{score:.6f}"
            if score is not None
            else "N/A"
        )

        print(
            f"  {rank}. "
            f"Source: {source} | "
            f"Score: {score_text} | "
            f"ID: {chunk_id}"
            f"{marker}"
        )


# ============================================================
# 6. 主实验流程
# ============================================================

def main():

    print("=" * 60)
    print("Day 09-10：Reranker Candidate-K Ablation Study")
    print("=" * 60)

    print(f"评估问题数量：{len(EVAL_DATASET)}")
    print(f"最终返回数量 Top-K：{TOP_K}")
    print(f"候选数量实验组：{CANDIDATE_K_VALUES}")

    # --------------------------------------------------------
    # 6.1 初始化组件
    # --------------------------------------------------------

    print("\n正在初始化 Embedding 模型...")

    embedding = LocalEmbedding()

    print("\n正在初始化 ChromaDB...")

    vector_store = ChromaVectorStore()

    print("\n正在初始化 BGE Reranker...")

    reranker = BGEReranker()

    # 获取当前知识库文本块数量
    knowledge_base_count = vector_store.count()

    print(
        f"\n当前知识库文本块数量："
        f"{knowledge_base_count}"
    )

    if knowledge_base_count == 0:
        raise RuntimeError("知识库为空，无法进行消融实验。")

    # 根据实际候选池大小调整实验组
    candidate_k_values = sorted({
        min(k, knowledge_base_count)
        for k in CANDIDATE_K_VALUES
    })

    print(
        f"实际实验组：{candidate_k_values}"
    )

    # --------------------------------------------------------
    # 6.2 保存评估结果
    # --------------------------------------------------------

    vector_all_results = []
    hybrid_all_results = []

    reranker_all_results = {
        candidate_k: []
        for candidate_k in candidate_k_values
    }

    all_relevant_ids = []

    # --------------------------------------------------------
    # 6.3 遍历问题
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
        print(
            f"测试问题 {index}/{len(EVAL_DATASET)}"
        )
        print(f"问题：{question}")
        print("=" * 60)

        # ====================================================
        # A. 生成 Query Embedding
        # ====================================================

        query_embedding = embedding.embed_query(
            question
        )

        # ====================================================
        # B. Vector Search 基准
        # 固定返回 Top 5
        # ====================================================

        vector_results = vector_store.search(
            query_embedding=query_embedding,
            top_k=TOP_K
        )

        vector_ids = extract_vector_ids(
            vector_results,
            top_k=TOP_K
        )

        # ====================================================
        # C. Hybrid Search
        # 一次获取整个知识库的候选结果
        # ====================================================

        hybrid_results = vector_store.hybrid_search(
            query=question,
            query_embedding=query_embedding,
            top_k=knowledge_base_count,
            candidate_k=knowledge_base_count
        )

        if not hybrid_results:
            print("警告：Hybrid Search 没有返回候选结果。")

        hybrid_ids = extract_hybrid_ids(
            hybrid_results,
            top_k=TOP_K
        )

        print(
            f"Hybrid 候选池数量："
            f"{len(hybrid_results)}"
        )

        # ====================================================
        # D. 保存基准结果
        # ====================================================

        vector_all_results.append(
            vector_ids
        )

        hybrid_all_results.append(
            hybrid_ids
        )

        all_relevant_ids.append(
            relevant_ids
        )

        # ====================================================
        # E. 不同 Candidate-K 的 Reranker 实验
        # ====================================================

        for candidate_k in candidate_k_values:

            # 从同一份 Hybrid 候选列表中截取前 K 个
            candidates = hybrid_results[:candidate_k]

            reranked_results = reranker.rerank(
                query=question,
                documents=candidates,
                top_k=TOP_K
            )

            # 提取重排序后的文档 ID
            rerank_ids = [
                result["id"]
                for result in reranked_results
                if result.get("id")
            ]

            reranker_all_results[candidate_k].append(
                rerank_ids
            )

            # 打印重点问题的排序诊断
            print_diagnostics(
                question_index=index,
                candidate_k=candidate_k,
                reranked_results=reranked_results,
                relevant_ids=relevant_ids
            )

    # ========================================================
    # 7. 计算基准指标
    # ========================================================

    print("\n\n")
    print("=" * 60)
    print("所有问题处理完成，开始计算指标")
    print("=" * 60)

    vector_metrics = evaluate_metrics(
        vector_all_results,
        all_relevant_ids
    )

    hybrid_metrics = evaluate_metrics(
        hybrid_all_results,
        all_relevant_ids
    )

    # ========================================================
    # 8. 计算不同 Candidate-K 的指标
    # ========================================================

    reranker_metrics = {}

    for candidate_k in candidate_k_values:

        reranker_metrics[candidate_k] = evaluate_metrics(
            reranker_all_results[candidate_k],
            all_relevant_ids
        )

    # ========================================================
    # 9. 输出基准结果
    # ========================================================

    print_metrics(
        "1. Vector Search Baseline",
        vector_metrics
    )

    print_metrics(
        "2. Hybrid Search Baseline",
        hybrid_metrics
    )

    # ========================================================
    # 10. 输出消融实验结果
    # ========================================================

    for candidate_k in candidate_k_values:

        print_metrics(
            f"3. Hybrid + BGE Reranker "
            f"(Candidate-K={candidate_k})",
            reranker_metrics[candidate_k]
        )

    # ========================================================
    # 11. 汇总对比
    # ========================================================

    print("\n\n")
    print("=" * 80)
    print("Day 09-10 Candidate-K 消融实验汇总")
    print("=" * 80)

    print(
        f"{'方案':<28}"
        f"{'Recall@1':>12}"
        f"{'Recall@3':>12}"
        f"{'Recall@5':>12}"
        f"{'MRR':>12}"
    )

    print("-" * 80)

    baseline_rows = [
        ("Vector Search", vector_metrics),
        ("Hybrid Search", hybrid_metrics),
    ]

    for name, metrics in baseline_rows:

        print(
            f"{name:<28}"
            f"{metrics['Recall@1']:>12.4f}"
            f"{metrics['Recall@3']:>12.4f}"
            f"{metrics['Recall@5']:>12.4f}"
            f"{metrics['MRR']:>12.4f}"
        )

    for candidate_k in candidate_k_values:

        metrics = reranker_metrics[candidate_k]

        name = f"Reranker Candidate-K={candidate_k}"

        print(
            f"{name:<28}"
            f"{metrics['Recall@1']:>12.4f}"
            f"{metrics['Recall@3']:>12.4f}"
            f"{metrics['Recall@5']:>12.4f}"
            f"{metrics['MRR']:>12.4f}"
        )

    print("\n实验完成。")

    print(
        "\n注意：所有 Reranker 实验使用同一份 Hybrid 候选排序，"
        "只改变送入 Reranker 的候选数量。"
    )


# ============================================================
# 12. 程序入口
# ============================================================

if __name__ == "__main__":
    main()
