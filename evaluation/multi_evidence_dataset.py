
"""
Day 09-14: Multi-Evidence Evaluation Dataset

用途：
1. 独立保存多证据检索评估问题
2. 为每道题标注真实 Gold Chunk IDs
3. 检查 Gold Chunk IDs 是否存在于当前 ChromaDB
4. 检查每道题是否至少包含两个不同的 Gold Evidence

注意：
- 不修改 ChromaDB
- 不删除或覆盖原有评估数据
- employee_handbook 的历史 Chunk 虽然 document_id=None，
  但仍可通过真实 Chunk ID 进行评估
"""

from rag.vector_store import ChromaVectorStore


# ============================================================
# 1. Multi-Evidence Evaluation Dataset
# ============================================================

MULTI_EVIDENCE_DATASET = [
    {
        "id": "ME01",
        "question": (
            "正式长期海外派遣补贴与季度绩效奖金有什么区别？"
            "分别按照什么方式确定或发放？"
        ),
        "relevant_chunk_ids": [
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0",
            "f715d2a933dfa22c56e0f865532c397b9bc5d11e2f92b3ebbba2fbf7ebd136fd",
        ],
        "expected_sources": [
            "new_company_policy.txt",
            "salary_benefits_test.txt",
        ],
        "type": "cross_document",
        "evidence_roles": {
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0":
                "说明长期海外派遣补贴的金额和起算时间",
            "f715d2a933dfa22c56e0f865532c397b9bc5d11e2f92b3ebbba2fbf7ebd136fd":
                "说明季度绩效奖金的发放依据及其与派遣补贴的区别",
        },
    },
    {
        "id": "ME02",
        "question": (
            "短期海外商务差旅与正式长期海外派遣有什么区别？"
            "两者分别涉及哪些费用或补贴？"
        ),
        "relevant_chunk_ids": [
            "e644ebff6fffe2eab45a706989da73a54be851354f4ebf58f662b20e01e82a74",
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0",
        ],
        "expected_sources": [
            "business_trip_test.txt",
            "new_company_policy.txt",
        ],
        "type": "cross_document",
        "evidence_roles": {
            "e644ebff6fffe2eab45a706989da73a54be851354f4ebf58f662b20e01e82a74":
                "说明短期海外商务差旅属于临时出差及相关费用报销",
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0":
                "说明正式长期海外派遣的每月固定补贴",
        },
    },
    {
        "id": "ME03",
        "question": (
            "考勤记录是否直接决定海外派遣补贴金额？"
            "海外派遣补贴从什么时候开始计算？"
        ),
        "relevant_chunk_ids": [
            "6ff03db5ef7ef255164b3d232438beb380c0d2599b665746e8d97f208c2b1909",
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0",
        ],
        "expected_sources": [
            "attendance_policy_test.txt",
            "new_company_policy.txt",
        ],
        "type": "cross_document",
        "evidence_roles": {
            "6ff03db5ef7ef255164b3d232438beb380c0d2599b665746e8d97f208c2b1909":
                "说明考勤记录不直接决定海外派遣补贴金额",
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0":
                "说明海外派遣补贴从正式派遣之日起计算",
        },
    },
    {
        "id": "ME04",
        "question": (
            "员工手册规定的年度带薪年假天数是多少？"
            "测试用休假制度对休假申请和审批有什么要求？"
        ),
        "relevant_chunk_ids": [
            "6e5b317064e0aedecce4c2323e8aad50481b47064244d3a90a850d547912e7f1",
            "050a5fe2cd64e5f3894d4de874ded891a1615a8f967b3cf76e856fa538b2833d",
        ],
        "expected_sources": [
            "employee_handbook.txt",
            "leave_policy_test.txt",
        ],
        "type": "cross_document",
        "evidence_roles": {
            "6e5b317064e0aedecce4c2323e8aad50481b47064244d3a90a850d547912e7f1":
                "说明员工每年享有5天带薪年假及向直属主管提交申请的要求",
            "050a5fe2cd64e5f3894d4de874ded891a1615a8f967b3cf76e856fa538b2833d":
                "说明测试用休假制度中的申请提交和负责人审批流程",
        },
    },
    {
        "id": "ME05",
        "question": (
            "员工手册与测试用休假制度分别对病假证明材料"
            "和休假申请流程作出了哪些规定？"
        ),
        "relevant_chunk_ids": [
            "e6d20eadf0b97f305e4b0de9100cf4b0b2157a4737dfc4c048eda708bfdd0740",
            "050a5fe2cd64e5f3894d4de874ded891a1615a8f967b3cf76e856fa538b2833d",
        ],
        "expected_sources": [
            "employee_handbook.txt",
            "leave_policy_test.txt",
        ],
        "type": "cross_document",
        "evidence_roles": {
            "e6d20eadf0b97f305e4b0de9100cf4b0b2157a4737dfc4c048eda708bfdd0740":
                "说明员工手册要求病假提供相关证明，但未具体说明证明材料类型",
            "050a5fe2cd64e5f3894d4de874ded891a1615a8f967b3cf76e856fa538b2833d":
                "说明测试用休假制度中的申请提交、负责人审批和医院证明要求",
        },
    },
]


# ============================================================
# 2. Basic Dataset Validation
# ============================================================

def validate_dataset_structure():
    """
    检查评估集自身的数据结构。
    不连接数据库，不修改任何数据。
    """

    if not MULTI_EVIDENCE_DATASET:
        raise ValueError("多证据评估集为空")

    seen_question_ids = set()

    for item in MULTI_EVIDENCE_DATASET:

        question_id = item.get("id")
        question = item.get("question")
        relevant_ids = item.get("relevant_chunk_ids", [])
        expected_sources = item.get("expected_sources", [])

        if not question_id:
            raise ValueError("发现缺少 id 的评估问题")

        if question_id in seen_question_ids:
            raise ValueError(f"重复的问题 ID：{question_id}")

        seen_question_ids.add(question_id)

        if not question:
            raise ValueError(f"{question_id} 缺少 question")

        if len(relevant_ids) < 2:
            raise ValueError(
                f"{question_id} 至少需要两个 Gold Chunk"
            )

        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(
                f"{question_id} 存在重复的 Gold Chunk ID"
            )

        if not expected_sources:
            raise ValueError(
                f"{question_id} 缺少 expected_sources"
            )

        if len(expected_sources) < 2:
            raise ValueError(
                f"{question_id} 至少应涉及两个来源"
            )

    print("Dataset structure validation passed.")
    print(f"Total questions: {len(MULTI_EVIDENCE_DATASET)}")


# ============================================================
# 3. Gold Chunk ID Validation
# ============================================================

def validate_gold_chunk_ids(store=None):
    """
    检查评估集中的 Gold Chunk ID 是否真实存在于 ChromaDB。

    只调用 collection.get() 读取数据。
    不执行 upsert、delete 或 reset。
    """

    if store is None:
        store = ChromaVectorStore()

    collection_data = store.collection.get(
        include=["metadatas"]
    )

    existing_ids = set(collection_data["ids"])

    print("\n" + "=" * 70)
    print("Gold Chunk ID Validation")
    print("=" * 70)

    missing_ids = []
    total_gold_ids = 0

    for item in MULTI_EVIDENCE_DATASET:

        question_id = item["id"]
        relevant_ids = item["relevant_chunk_ids"]

        print(f"\n[{question_id}] {item['question']}")

        for chunk_id in relevant_ids:

            total_gold_ids += 1

            if chunk_id in existing_ids:
                print(f"  [OK] {chunk_id}")
            else:
                print(f"  [MISSING] {chunk_id}")
                missing_ids.append((question_id, chunk_id))

    print("\n" + "=" * 70)
    print(f"Total questions: {len(MULTI_EVIDENCE_DATASET)}")
    print(f"Total Gold references: {total_gold_ids}")
    print(f"Missing Gold IDs: {len(missing_ids)}")

    if missing_ids:
        raise ValueError(
            "发现不存在的 Gold Chunk ID，请检查评估集标注"
        )

    print("All Gold Chunk IDs exist in ChromaDB.")
    print("No database data was modified.")

    return True


# ============================================================
# 4. Run Validation
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("Day 09-14 Multi-Evidence Dataset Validation")
    print("=" * 70)

    validate_dataset_structure()
    validate_gold_chunk_ids()
