
import json
import re
from collections import Counter


class EvidenceSelector:
    """
    多证据覆盖与来源感知选择模块。

    功能：
    1. 使用 Qwen 动态拆解复杂问题。
    2. 使用 BGE Reranker 对各子问题分别排序。
    3. 使用 RRF Coverage Score 融合子问题排名。
    4. 使用 Greedy Evidence Coverage 选择证据。
    5. 使用 Source Diversity Penalty 减少同源冗余。

    注意：
    - 不使用 Gold Evidence。
    - 不修改 ChromaDB。
    - 不将 Reranker Score 或 Coverage Score 解释为概率。
    """

    def __init__(
        self,
        reranker,
        source_penalty=0.10,
        rrf_k=60,
        max_sub_questions=3
    ):
        if source_penalty < 0:
            raise ValueError(
                "source_penalty 不能小于 0"
            )

        if rrf_k <= 0:
            raise ValueError(
                "rrf_k 必须大于 0"
            )

        if max_sub_questions < 2:
            raise ValueError(
                "max_sub_questions 必须至少为 2"
            )

        self.reranker = reranker
        self.source_penalty = source_penalty
        self.rrf_k = rrf_k
        self.max_sub_questions = max_sub_questions

    # ========================================================
    # 1. Dynamic Query Decomposition
    # ========================================================

    
    
    def decompose_query(self, question, llm):
        """
        使用 Qwen 将复杂问题拆解为简洁的检索查询。

        核心原则：
        1. 一个独立业务对象对应一个子查询。
        2. 优先保留业务对象名称和必要限定词。
        3. 不添加通用问句和冗余信息维度。
        4. 异常时回退普通检索。
        """

        fallback = {
            "needs_decomposition": False,
            "sub_questions": []
        }

        if not isinstance(question, str) or not question.strip():
            return fallback

        messages = [
            {
                "role": "system",
                "content": """
你是企业知识库检索查询拆解助手。

任务：判断用户问题是否包含多个独立业务对象，
如果包含，则将每个对象转换成简短的检索关键词。

【拆解规则】

1. 单一业务对象、单一信息需求：不拆解。

2. 两个或以上独立业务对象，且需要分别查找证据：拆解。

3. 每个子查询只对应一个业务对象。

4. 优先保留核心业务对象名称。
   对于不会改变核心检索对象、但可能引入无关匹配的修饰词，
   可以适当省略。

   例如：
   "正式长期海外派遣补贴" → "海外派遣补贴"
   "季度绩效奖金" → "季度绩效奖金"

   但不能把不同性质的业务对象混为一谈。

5. 默认只输出业务对象名称，不添加通用信息维度。

6. 不要添加以下冗余表达：
   - 确定方式
   - 发放方式
   - 计算规则
   - 有什么区别
   - 按照什么标准
   - 具体是什么

7. 不得丢失关键限定词。
   例如：
   - 正式长期海外派遣补贴不能改成短期商务差旅补贴。
   - 季度绩效奖金不能改成年度奖金。

8. 不得擅自添加原问题没有涉及的业务对象。

9. 最多生成三个子查询，优先生成两个。

【示例】

原始问题：
正式长期海外派遣补贴与季度绩效奖金有什么区别？
分别按照什么方式确定或发放？

正确输出：
{
    "needs_decomposition": true,
    "sub_questions": [
        "海外派遣补贴",
        "季度绩效奖金"
    ]
}

原始问题：
正式长期海外派遣补贴按照什么标准发放？

正确输出：
{
    "needs_decomposition": false,
    "sub_questions": []
}

【输出要求】

只输出合法 JSON，不要输出 Markdown 或解释。

格式：
{
    "needs_decomposition": true,
    "sub_questions": ["查询1", "查询2"]
}
"""
            },
            {
                "role": "user",
                "content": question
            }
        ]

        try:
            response = llm.chat(messages)

            if not isinstance(response, str):
                print("Query Decomposition 输出类型错误，回退普通检索。")
                return fallback

            response = response.strip()

            response = re.sub(
                r"^```(?:json)?\s*",
                "",
                response,
                flags=re.IGNORECASE
            )

            response = re.sub(
                r"\s*```$",
                "",
                response
            )

            match = re.search(
                r"\{.*\}",
                response,
                flags=re.DOTALL
            )

            if not match:
                print("没有找到合法 JSON，回退普通检索。")
                return fallback

            data = json.loads(match.group(0))

            if not isinstance(data, dict):
                return fallback

            needs_decomposition = data.get(
                "needs_decomposition",
                False
            )

            sub_questions = data.get(
                "sub_questions",
                []
            )

            if not isinstance(needs_decomposition, bool):
                return fallback

            if not isinstance(sub_questions, list):
                return fallback

            cleaned_questions = []

            for item in sub_questions:

                if not isinstance(item, str):
                    continue

                item = item.strip()

                if not item:
                    continue

                if item not in cleaned_questions:
                    cleaned_questions.append(item)

                if len(cleaned_questions) >= self.max_sub_questions:
                    break

            if (
                not needs_decomposition
                or len(cleaned_questions) < 2
            ):
                print(
                    "当前问题不需要多证据拆解，使用 Baseline 检索。"
                )
                return fallback

            print("\nQuery Decomposition 成功：")

            for index, sub_question in enumerate(
                cleaned_questions,
                start=1
            ):
                print(f"  Q{index}: {sub_question}")

            return {
                "needs_decomposition": True,
                "sub_questions": cleaned_questions
            }

        except Exception as error:

            print("Query Decomposition 失败，回退普通检索。")
            print("错误信息：", error)

            return fallback


    # ========================================================
    # 2. Source Identification
    # ========================================================

    @staticmethod
    def get_source_key(item):
        """
        获取来源标识。

        优先使用 metadata.source。

        如果来源缺失，则使用 Chunk ID 作为唯一标识，
        防止多个未知来源被错误地合并。
        """

        metadata = item.get("metadata") or {}

        source = metadata.get("source")

        if isinstance(source, str) and source.strip():
            return source.strip()

        doc_id = item.get("id")

        if doc_id is not None:
            return f"unknown:{doc_id}"

        return "unknown:missing_id"

    # ========================================================
    # 3. RRF Coverage Score
    # ========================================================

    def calculate_coverage_scores(self, subquery_rankings):
        """
        根据各子问题的 Reranker 排名计算 RRF Coverage Score。

        Coverage Score 只是排序分数，不是概率。
        """

        scores = {}

        for results in subquery_rankings.values():

            for rank, item in enumerate(
                results,
                start=1
            ):

                doc_id = item.get("id")

                if doc_id is None:
                    continue

                scores.setdefault(
                    doc_id,
                    0.0
                )

                scores[doc_id] += (
                    1.0 / (self.rrf_k + rank)
                )

        return scores

    # ========================================================
    # 4. Source-aware Greedy Selection
    # ========================================================

    def select(
        self,
        candidates,
        subquery_rankings,
        top_k=5
    ):
        """
        执行 Source-aware Greedy Evidence Coverage。

        Stage 1:
            每个子问题优先选择自己的 Top-1。

        Stage 2:
            使用 RRF Coverage Score 补充候选。

        Stage 3:
            根据来源重复数量施加软惩罚。

        返回：
            最终排序后的文本块列表。
        """

        if top_k <= 0:
            raise ValueError(
                "top_k 必须大于 0"
            )

        if not candidates:
            return []

        if not subquery_rankings:
            return candidates[:top_k]

        # 保留原始候选对象中的所有字段。
        candidate_map = {
            item["id"]: item
            for item in candidates
            if item.get("id") is not None
        }

        if not candidate_map:
            return candidates[:top_k]

        coverage_scores = self.calculate_coverage_scores(
            subquery_rankings
        )

        selected_ids = set()
        selected_results = []

        source_counts = Counter()

        # ----------------------------------------------------
        # Stage 1: Subquery Top-1
        # ----------------------------------------------------

        print("\n[Evidence Selector] Stage 1")

        for subquery_name, results in subquery_rankings.items():

            if not results:
                continue

            top_item = results[0]

            doc_id = top_item.get("id")

            if (
                doc_id is None
                or doc_id not in candidate_map
                or doc_id in selected_ids
            ):
                continue

            result = candidate_map[doc_id].copy()

            result["coverage_score"] = (
                coverage_scores.get(
                    doc_id,
                    0.0
                )
            )

            result["covered_by"] = subquery_name

            selected_ids.add(doc_id)

            selected_results.append(result)

            source = self.get_source_key(result)

            source_counts[source] += 1

            print(
                f"选择证据：{source}"
            )

        # ----------------------------------------------------
        # Stage 2: Remaining Candidates
        # ----------------------------------------------------

        print("\n[Evidence Selector] Stage 2")

        remaining_ids = [
            doc_id
            for doc_id in coverage_scores
            if (
                doc_id not in selected_ids
                and doc_id in candidate_map
            )
        ]

        while remaining_ids:

            best_id = None

            best_score = float("-inf")

            for doc_id in remaining_ids:

                item = candidate_map[doc_id]

                source = self.get_source_key(item)

                base_score = coverage_scores[doc_id]

                repeat_count = source_counts[source]

                adjusted_score = (
                    base_score
                    /
                    (
                        1.0
                        +
                        self.source_penalty * repeat_count
                    )
                )

                if adjusted_score > best_score:
                    best_score = adjusted_score
                    best_id = doc_id

            if best_id is None:
                break

            result = candidate_map[best_id].copy()

            result["coverage_score"] = (
                coverage_scores[best_id]
            )

            result["source_adjusted_score"] = (
                best_score
            )

            result["covered_by"] = (
                "Source-aware RRF Supplement"
            )

            source = self.get_source_key(result)

            selected_ids.add(best_id)

            selected_results.append(result)

            source_counts[source] += 1

            remaining_ids.remove(best_id)

            print(
                f"补充证据：{source} | "
                f"Adjusted Score={best_score:.6f}"
            )

        final_results = selected_results[:top_k]

        print(
            "\n[Evidence Selector] 完成："
            f"候选 {len(candidates)} 个，"
            f"最终选择 {len(final_results)} 个。"
        )

        return final_results

    # ========================================================
    # 5. Complete Evidence Selection
    # ========================================================

    def select_with_decomposition(
        self,
        question,
        candidates,
        llm,
        top_k=5
    ):
        """
        完整执行动态多证据选择。

        返回：
            {
                "used_decomposition": bool,
                "sub_questions": [...],
                "results": [...]
            }

        注意：
            这里的 candidates 应当是原始候选池，
            而不是已经截断到 Top-K 的结果。
        """

        if not candidates:
            return {
                "used_decomposition": False,
                "sub_questions": [],
                "results": []
            }

        decomposition = self.decompose_query(
            question=question,
            llm=llm
        )

        if not decomposition["needs_decomposition"]:

            return {
                "used_decomposition": False,
                "sub_questions": [],
                "results": candidates[:top_k]
            }

        subquery_rankings = {}

        for index, sub_question in enumerate(
            decomposition["sub_questions"],
            start=1
        ):

            subquery_name = f"Subquery-{index}"

            print(
                f"\n[Evidence Selector] "
                f"正在重排 {subquery_name}"
            )

            results = self.reranker.rerank(
                query=sub_question,
                documents=candidates,
                top_k=None
            )

            # 临时诊断：打印每个子问题的 Top-5
            print(f"\n{subquery_name} 的 Reranker Top-5：")

            for rank, item in enumerate(results[:5], start=1):

                metadata = item.get("metadata") or {}


                print(

                    f"Rank={rank} | "
                    f"Source={metadata.get('source')} | "
                    f"Score={item.get('rerank_score')} | "
                    f"ID={item.get('id')}"
                )

            if results:
                subquery_rankings[subquery_name] = results

        if len(subquery_rankings) < 2:

            print(
                "有效子问题不足，"
                "回退普通检索。"
            )

            return {
                "used_decomposition": False,
                "sub_questions": [],
                "results": candidates[:top_k]
            }

        selected_results = self.select(
            candidates=candidates,
            subquery_rankings=subquery_rankings,
            top_k=top_k
        )

        if not selected_results:

            return {
                "used_decomposition": False,
                "sub_questions": [],
                "results": candidates[:top_k]
            }

        return {
            "used_decomposition": True,
            "sub_questions": decomposition["sub_questions"],
            "results": selected_results
        }
