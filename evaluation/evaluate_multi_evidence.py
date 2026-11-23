
"""
Day 09-14: Multi-Evidence Retrieval Evaluation

对比：
1. Vector Search
2. Hybrid Search (Vector + BM25 + RRF)
3. Hybrid Search + BGE Reranker

专项指标：
1. Multi-Evidence Recall@1
2. Multi-Evidence Recall@3
3. Multi-Evidence Recall@5
4. Multi-Evidence Complete@1
5. Multi-Evidence Complete@3
6. Multi-Evidence Complete@5
7. Multi-Evidence Mean Gold Evidence Rank
8. MRR

说明：
- 只使用 multi_evidence_dataset.py 中的5道多证据题。
- 不修改原有20道评估题。
- 不修改或清空 ChromaDB。
"""

import sys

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

from evaluation.multi_evidence_dataset import (
    MULTI_EVIDENCE_DATASET,
    validate_dataset_structure,
    validate_gold_chunk_ids,
)

from evaluation.metrics import evaluate_metrics


# ============================================================
# 1. Configuration
# ============================================================

TOP_K = 5
CANDIDATE_K = 10


# ============================================================
# 2. Extract Vector Search IDs
# ============================================================

def extract_vector_ids(results, top_k=TOP_K):
    """
    Extract IDs from ChromaDB vector search results.
    """

    if not results:
        return []

    ids = results.get("ids", [])

    if not ids:
        return []

    if isinstance(ids[0], list):
        ids = ids[0]

    return ids[:top_k]


# ============================================================
# 3. Extract Hybrid Search IDs
# ============================================================

def extract_hybrid_ids(results, top_k=TOP_K):
    """
    Extract IDs from Hybrid Search results.
    """

    if not results:
        return []

    return [
        item["id"]
        for item in results[:top_k]
        if item.get("id")
    ]


# ============================================================
# 4. Calculate Gold Evidence Ranks
# ============================================================

def get_gold_ranks(retrieved_ids, relevant_ids):
    """
    Return the rank of every Gold Evidence.

    Missing evidence receives penalty rank:
        len(retrieved_ids) + 1
    """

    rank_map = {
        chunk_id: rank
        for rank, chunk_id in enumerate(
            retrieved_ids,
            start=1
        )
    }

    missing_rank = len(retrieved_ids) + 1

    return [
        rank_map.get(chunk_id, missing_rank)
        for chunk_id in relevant_ids
    ]


# ============================================================
# 5. Print Per-Question Diagnostics
# ============================================================

def print_question_diagnostics(
    question_id,
    question,
    relevant_ids,
    vector_ids,
    hybrid_ids,
    rerank_ids
):
    """
    Print Gold Evidence ranks for each retrieval method.
    """

    print("\n" + "=" * 75)
    print(f"Question: {question_id}")
    print(f"Query: {question}")
    print("=" * 75)

    methods = {
        "Vector Search": vector_ids,
        "Hybrid Search": hybrid_ids,
        "Hybrid + BGE Reranker": rerank_ids,
    }

    for method_name, retrieved_ids in methods.items():

        gold_ranks = get_gold_ranks(
            retrieved_ids,
            relevant_ids
        )

        top_1 = set(retrieved_ids[:1])
        top_3 = set(retrieved_ids[:3])
        top_5 = set(retrieved_ids[:5])

        complete_1 = relevant_ids.issubset(top_1)
        complete_3 = relevant_ids.issubset(top_3)
        complete_5 = relevant_ids.issubset(top_5)

        print(f"\n[{method_name}]")

        print(f"Gold Ranks: {gold_ranks}")

        print(
            "Complete@1: "
            f"{'Yes' if complete_1 else 'No'}"
        )

        print(
            "Complete@3: "
            f"{'Yes' if complete_3 else 'No'}"
        )

        print(
            "Complete@5: "
            f"{'Yes' if complete_5 else 'No'}"
        )

        print("Retrieved IDs:")

        for rank, chunk_id in enumerate(
            retrieved_ids,
            start=1
        ):

            marker = (
                " [GOLD]"
                if chunk_id in relevant_ids
                else ""
            )

            print(
                f"  {rank}. {chunk_id}{marker}"
            )


# ============================================================
# 6. Print Multi-Evidence Metrics
# ============================================================

def print_multi_evidence_metrics(title, metrics):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    print("\n一、Multi-Evidence Recall")

    for k in [1, 3, 5]:
        key = f"Recall@{k}"

        print(
            f"Multi-Evidence {key}: "
            f"{metrics[key]:.4f}"
        )

    print("\n二、Multi-Evidence Complete")

    for k in [1, 3, 5]:
        key = f"Complete Evidence@{k}"

        print(
            f"Multi-Evidence Complete@{k}: "
            f"{metrics[key]:.4f}"
        )

    print("\n三、排序质量")

    print(
        f"MRR: "
        f"{metrics['MRR']:.4f}"
    )

    print(
        "Multi-Evidence Mean Gold Evidence Rank: "
        f"{metrics['Mean Gold Evidence Rank']:.4f}"
    )


# ============================================================
# 7. Main Evaluation
# ============================================================

def main():

    print("=" * 75)
    print("Day 09-14 Multi-Evidence Retrieval Evaluation")
    print("=" * 75)

    print(
        f"Evaluation questions: "
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    print(f"Candidate K: {CANDIDATE_K}")
    print(f"Evaluation Top K: {TOP_K}")

    # --------------------------------------------------------
    # 7.1 Validate dataset structure
    # --------------------------------------------------------

    validate_dataset_structure()

    # --------------------------------------------------------
    # 7.2 Initialize ChromaDB
    # --------------------------------------------------------

    print("\nInitializing ChromaDB...")

    vector_store = ChromaVectorStore()

    # Validate all Gold IDs before loading models
    validate_gold_chunk_ids(vector_store)

    # --------------------------------------------------------
    # 7.3 Initialize Embedding
    # --------------------------------------------------------

    print("\nInitializing Embedding model...")

    embedding = LocalEmbedding()

    # --------------------------------------------------------
    # 7.4 Initialize Reranker
    # --------------------------------------------------------

    print("\nInitializing BGE Reranker...")

    reranker = BGEReranker()

    print("\nAll components initialized successfully.")

    # --------------------------------------------------------
    # 7.5 Result containers
    # --------------------------------------------------------

    vector_all_results = []
    hybrid_all_results = []
    rerank_all_results = []

    all_relevant_ids = []

    # --------------------------------------------------------
    # 7.6 Evaluate each question
    # --------------------------------------------------------

    for index, item in enumerate(
        MULTI_EVIDENCE_DATASET,
        start=1
    ):

        question_id = item["id"]
        question = item["question"]

        relevant_ids = set(
            item["relevant_chunk_ids"]
        )

        print("\n" + "#" * 75)
        print(
            f"Processing {index}/"
            f"{len(MULTI_EVIDENCE_DATASET)}: {question_id}"
        )
        print("#" * 75)

        query_embedding = embedding.embed_query(
            question
        )

        # ====================================================
        # A. Vector Search
        # ====================================================

        vector_results = vector_store.search(
            query_embedding=query_embedding,
            top_k=CANDIDATE_K
        )

        vector_ids = extract_vector_ids(
            vector_results,
            top_k=TOP_K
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

        # ====================================================
        # C. Hybrid + BGE Reranker
        # ====================================================

        reranked_results = reranker.rerank(
            query=question,
            documents=hybrid_results,
            top_k=TOP_K
        )

        rerank_ids = [
            item["id"]
            for item in reranked_results
            if item.get("id")
        ][:TOP_K]

        # ====================================================
        # D. Print diagnostics
        # ====================================================

        print_question_diagnostics(
            question_id=question_id,
            question=question,
            relevant_ids=relevant_ids,
            vector_ids=vector_ids,
            hybrid_ids=hybrid_ids,
            rerank_ids=rerank_ids
        )

        # ====================================================
        # E. Save results
        # ====================================================

        vector_all_results.append(vector_ids)
        hybrid_all_results.append(hybrid_ids)
        rerank_all_results.append(rerank_ids)

        all_relevant_ids.append(relevant_ids)

    # ========================================================
    # 8. Calculate Metrics
    # ========================================================

    print("\n\n")
    print("=" * 75)
    print("Calculating Multi-Evidence Metrics")
    print("=" * 75)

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
    # 9. Print Results
    # ========================================================

    print_multi_evidence_metrics(
        "1. Vector Search",
        vector_metrics
    )

    print_multi_evidence_metrics(
        "2. Hybrid Search",
        hybrid_metrics
    )

    print_multi_evidence_metrics(
        "3. Hybrid Search + BGE Reranker",
        rerank_metrics
    )

    # ========================================================
    # 10. Comparison
    # ========================================================

    print("\n" + "=" * 75)
    print("FINAL MULTI-EVIDENCE COMPARISON")
    print("=" * 75)

    methods = {
        "Vector Search": vector_metrics,
        "Hybrid Search": hybrid_metrics,
        "Hybrid + Reranker": rerank_metrics,
    }

    print(
        f"\n{'Method':<25}"
        f"{'Recall@3':>12}"
        f"{'Complete@3':>15}"
        f"{'Complete@5':>15}"
        f"{'Mean Rank':>13}"
    )

    for name, metrics in methods.items():

        print(
            f"{name:<25}"
            f"{metrics['Recall@3']:>12.4f}"
            f"{metrics['Complete Evidence@3']:>15.4f}"
            f"{metrics['Complete Evidence@5']:>15.4f}"
            f"{metrics['Mean Gold Evidence Rank']:>13.4f}"
        )

    print("\n" + "=" * 75)
    print("Multi-Evidence Evaluation Completed.")
    print("No ChromaDB data was modified.")
    print("=" * 75)


# ============================================================
# 11. Entry Point
# ============================================================

if __name__ == "__main__":
    main()
