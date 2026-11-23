
"""
Day 09-11 / Day 09-12:
Reranker Candidate-K 排序变化与多证据分析

读取 Day 09-10 的实验日志，比较：
1. Candidate-K=5、7、9 的 Top-5 排名
2. 不同 K 之间新增和移出的结果
3. 所有 Gold Label 的排名变化
4. 每道诊断题的 Gold Label 命中数量
5. 多证据问题（例如 Q15）的证据完整性

注意：
- 不重新运行 Embedding 或 Reranker
- 不修改 ChromaDB
- 只读取已有实验日志
"""

import re
from collections import defaultdict
from pathlib import Path


# ============================================================
# 1. 配置
# ============================================================

LOG_PATH = Path("evaluation/day09_10_ablation_results.txt")


# 诊断标题：
# [诊断] Q6 | Candidate-K=5
HEADER_PATTERN = re.compile(
    r"^\[诊断\]\s*Q(\d+)\s*\|\s*Candidate-K=(\d+)"
)


# 排名结果：
# 1. Source: attendance_policy_test.txt |
# Score: 0.336677 | ID: xxxxx [正确]
RESULT_PATTERN = re.compile(
    r"^\s*(\d+)\.\s*Source:\s*(.*?)\s*\|\s*"
    r"Score:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*"
    r"\|\s*ID:\s*([a-fA-F0-9]+)"
    r"(?:\s*(\[正确\]))?"
)


# ============================================================
# 2. 解析实验日志
# ============================================================

def parse_log(log_path):
    """
    解析不同问题在不同 Candidate-K 下的 Reranker 排名。

    返回结构：

    {
        6: {
            5: [
                {
                    "rank": 1,
                    "source": "...",
                    "score": 0.33,
                    "id": "...",
                    "is_relevant": False
                }
            ],
            7: [...],
            9: [...]
        }
    }
    """

    if not log_path.exists():
        raise FileNotFoundError(
            f"找不到实验日志：{log_path}"
        )

    results = defaultdict(dict)

    current_question = None
    current_k = None

    with log_path.open("r", encoding="utf-8") as file:

        for line in file:

            # 检查是否为新的诊断问题
            header_match = HEADER_PATTERN.match(line)

            if header_match:

                current_question = int(
                    header_match.group(1)
                )

                current_k = int(
                    header_match.group(2)
                )

                results[current_question][current_k] = []

                continue

            if current_question is None or current_k is None:
                continue

            # 解析单条排名记录
            result_match = RESULT_PATTERN.match(line)

            if result_match:

                rank = int(result_match.group(1))

                source = result_match.group(2)

                score = float(result_match.group(3))

                chunk_id = result_match.group(4)

                is_relevant = (
                    result_match.group(5) is not None
                )

                results[current_question][current_k].append(
                    {
                        "rank": rank,
                        "source": source,
                        "score": score,
                        "id": chunk_id,
                        "is_relevant": is_relevant,
                    }
                )

    return results


# ============================================================
# 3. 获取全部 Gold Label 排名
# ============================================================

def get_relevant_ranks(items):
    """
    获取所有 Gold Label 在当前 Top-K 中的排名。

    单证据问题可能返回：
        [1]

    多证据问题可能返回：
        [1, 4]

    如果没有命中：
        []
    """

    return [
        item["rank"]
        for item in items
        if item["is_relevant"]
    ]


# ============================================================
# 4. 输出单道题的详细排名
# ============================================================

def compare_question(question_id, k_results):

    print("\n" + "=" * 75)
    print(f"Q{question_id} 排名变化")
    print("=" * 75)

    available_k = sorted(k_results.keys())

    # --------------------------------------------------------
    # 4.1 展示每个 Candidate-K 的 Top-5
    # --------------------------------------------------------

    for k in available_k:

        items = k_results[k]

        relevant_ranks = get_relevant_ranks(items)

        print(f"\nCandidate-K={k}")

        for item in items:

            marker = (
                " [正确]"
                if item["is_relevant"]
                else ""
            )

            print(
                f"  {item['rank']}. "
                f"{item['source']} | "
                f"Score={item['score']:.6f} | "
                f"ID={item['id'][:12]}"
                f"{marker}"
            )

        # 展示全部 Gold Label 排名
        if relevant_ranks:

            print(
                f"  Gold Label 全部排名："
                f"{relevant_ranks}"
            )

            print(
                f"  Gold Label 命中数量："
                f"{len(relevant_ranks)}"
            )

        else:

            print("  Gold Label 全部排名：未命中")

            print("  Gold Label 命中数量：0")

    # --------------------------------------------------------
    # 4.2 比较相邻 Candidate-K 的 Top-5 变化
    # --------------------------------------------------------

    print("\nTop-5 变化分析：")

    for previous_k, current_k in zip(
        available_k,
        available_k[1:]
    ):

        previous_items = k_results[previous_k]

        current_items = k_results[current_k]

        previous_ids = [
            item["id"]
            for item in previous_items
        ]

        current_ids = [
            item["id"]
            for item in current_items
        ]

        previous_set = set(previous_ids)

        current_set = set(current_ids)

        # 新进入 Top-5 的 chunk
        added_ids = current_set - previous_set

        # 离开 Top-5 的 chunk
        removed_ids = previous_set - current_set

        previous_ranks = get_relevant_ranks(
            previous_items
        )

        current_ranks = get_relevant_ranks(
            current_items
        )

        print(
            f"\n  K={previous_k} -> K={current_k}"
        )

        # 新增候选
        if added_ids:

            print("  新进入 Top-5：")

            for item in current_items:

                if item["id"] in added_ids:

                    print(
                        f"    {item['source']} | "
                        f"ID={item['id'][:12]}"
                    )

        else:

            print("  新进入 Top-5：无")

        # 移出候选
        if removed_ids:

            print("  离开 Top-5：")

            for item in previous_items:

                if item["id"] in removed_ids:

                    print(
                        f"    {item['source']} | "
                        f"ID={item['id'][:12]}"
                    )

        else:

            print("  离开 Top-5：无")

        # 对比全部 Gold Label 排名
        print(
            f"  Gold Label 全部排名："
            f"{previous_ranks} -> {current_ranks}"
        )

        print(
            f"  Gold Label 命中数量："
            f"{len(previous_ranks)} -> "
            f"{len(current_ranks)}"
        )


# ============================================================
# 5. 多证据问题专项分析
# ============================================================

def analyze_multi_evidence(results):
    """
    对 Gold Label 数量大于 1 的问题进行专项分析。

    例如 Q15：
        Gold Label 全部排名：[1, 4]

    说明两份相关证据都进入 Top-5，
    但排名位置存在差异。
    """

    print("\n" + "=" * 75)
    print("多证据问题专项分析")
    print("=" * 75)

    found_multi_evidence = False

    for question_id in sorted(results):

        k_results = results[question_id]

        available_k = sorted(k_results.keys())

        # 用当前实验中 Gold Label 数量最多的一组判断
        max_gold_count = max(
            (
                len(get_relevant_ranks(items))
                for items in k_results.values()
            ),
            default=0
        )

        if max_gold_count <= 1:
            continue

        found_multi_evidence = True

        print(f"\nQ{question_id}")

        for k in available_k:

            items = k_results[k]

            relevant_ranks = get_relevant_ranks(items)

            print(
                f"  Candidate-K={k} | "
                f"Gold Label 排名={relevant_ranks} | "
                f"命中数量={len(relevant_ranks)}"
            )

            # 显示每个 Gold Label 对应的来源
            for item in items:

                if item["is_relevant"]:

                    print(
                        f"    Rank {item['rank']}: "
                        f"{item['source']} | "
                        f"Score={item['score']:.6f}"
                    )

    if not found_multi_evidence:

        print("没有发现包含多个 Gold Label 的诊断问题。")


# ============================================================
# 6. 主程序
# ============================================================

def main():

    print("=" * 75)
    print("Day 09-12 Reranker 多证据排序分析")
    print("=" * 75)

    # 读取日志
    results = parse_log(LOG_PATH)

    if not results:

        print(
            "没有解析到诊断结果，请检查日志格式。"
        )

        return

    print(
        f"\n成功解析 {len(results)} 道诊断题。"
    )

    # 逐题比较
    for question_id in sorted(results):

        compare_question(
            question_id,
            results[question_id]
        )

    # 多证据专项分析
    analyze_multi_evidence(results)

    print("\n" + "=" * 75)
    print("Day 09-12 分析完成")
    print("=" * 75)


if __name__ == "__main__":
    main()
