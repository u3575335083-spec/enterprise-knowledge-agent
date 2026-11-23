
"""
Day 09-6：Hard Negative 扩展版 RAG 检索评估数据集

评估目标：
1. 测试不同表达方式下的向量检索能力。
2. 测试相似主题干扰文档对检索排序的影响。
3. 比较 Vector Search、Hybrid Search、Hybrid + BGE Reranker。
4. 无答案问题单独保存，不参与普通 Recall@K / MRR。

标注规则：
- relevant_chunk_ids：人工确认的正确文本块 ID。
- expected_source：预期的主要知识来源。
- test_type：
    direct              直接提问
    paraphrase          同义改写
    detail              细节问题
    keyword_incomplete  不完整关键词
    hard_negative       相似主题干扰测试
"""

# ==================================================
# 原有问题 + Hard Negative 问题
# ==================================================

EVAL_DATASET = [

    # ==========================================
    # A. 海外派遣政策
    # 正确文本块：new_company_policy.txt
    # 干扰文档：
    # - business_trip_test.txt
    # - salary_benefits_test.txt
    # ==========================================

    {
        "question": "公司的海外派遣补贴是多少？",
        "relevant_chunk_ids": [
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0"
        ],
        "expected_source": "new_company_policy.txt",
        "test_type": "direct",
    },
    {
        "question": "如果公司安排我去国外工作，每个月能多拿多少钱？",
        "relevant_chunk_ids": [
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0"
        ],
        "expected_source": "new_company_policy.txt",
        "test_type": "paraphrase",
    },
    {
        "question": "海外派遣补助从什么时候开始发放？",
        "relevant_chunk_ids": [
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0"
        ],
        "expected_source": "new_company_policy.txt",
        "test_type": "paraphrase",
    },
    {
        "question": "正式派遣后每月有多少补贴？",
        "relevant_chunk_ids": [
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0"
        ],
        "expected_source": "new_company_policy.txt",
        "test_type": "keyword_incomplete",
    },

    # ==========================================
    # B. 工作时间与休假制度
    # 正确文本块：employee_handbook.txt chunk 0
    # 干扰文档：
    # - attendance_policy_test.txt
    # - leave_policy_test.txt
    # ==========================================

    {
        "question": "公司的正常工作时间是什么？",
        "relevant_chunk_ids": [
            "6e5b317064e0aedecce4c2323e8aad50481b47064244d3a90a850d547912e7f1"
        ],
        "expected_source": "employee_handbook.txt",
        "test_type": "direct",
    },
    {
        "question": "公司一天实际上班几个小时？",
        "relevant_chunk_ids": [
            "6e5b317064e0aedecce4c2323e8aad50481b47064244d3a90a850d547912e7f1"
        ],
        "expected_source": "employee_handbook.txt",
        "test_type": "paraphrase",
    },
    {
        "question": "公司每周哪几天需要上班？",
        "relevant_chunk_ids": [
            "6e5b317064e0aedecce4c2323e8aad50481b47064244d3a90a850d547912e7f1"
        ],
        "expected_source": "employee_handbook.txt",
        "test_type": "detail",
    },
    {
        "question": "员工一年有几天带薪年假？",
        "relevant_chunk_ids": [
            "6e5b317064e0aedecce4c2323e8aad50481b47064244d3a90a850d547912e7f1"
        ],
        "expected_source": "employee_handbook.txt",
        "test_type": "paraphrase",
    },
    {
        "question": "如果员工想请假，需要向谁申请？",
        "relevant_chunk_ids": [
            "6e5b317064e0aedecce4c2323e8aad50481b47064244d3a90a850d547912e7f1"
        ],
        "expected_source": "employee_handbook.txt",
        "test_type": "detail",
    },

    # ==========================================
    # C. 病假与试用期
    # 正确文本块：employee_handbook.txt chunk 1
    # 干扰文档：
    # - leave_policy_test.txt
    # ==========================================

    {
        "question": "请病假需要提供什么材料？",
        "relevant_chunk_ids": [
            "e6d20eadf0b97f305e4b0de9100cf4b0b2157a4737dfc4c048eda708bfdd0740"
        ],
        "expected_source": "employee_handbook.txt",
        "test_type": "detail",
    },
    {
        "question": "新员工入职后多久可以转正？",
        "relevant_chunk_ids": [
            "e6d20eadf0b97f305e4b0de9100cf4b0b2157a4737dfc4c048eda708bfdd0740"
        ],
        "expected_source": "employee_handbook.txt",
        "test_type": "paraphrase",
    },
    {
        "question": "公司的试用期一般是几个月？",
        "relevant_chunk_ids": [
            "e6d20eadf0b97f305e4b0de9100cf4b0b2157a4737dfc4c048eda708bfdd0740"
        ],
        "expected_source": "employee_handbook.txt",
        "test_type": "keyword_incomplete",
    },

    # ==========================================
    # D. Hard Negative：海外派遣与薪酬福利
    # 正确文本块：new_company_policy.txt
    # 干扰文档：
    # - business_trip_test.txt
    # - salary_benefits_test.txt
    # ==========================================

    {
        "question": "员工长期被派驻海外后，每个月固定享有多少补贴？",
        "relevant_chunk_ids": [
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0"
        ],
        "expected_source": "new_company_policy.txt",
        "test_type": "hard_negative",
    },
    {
        "question": "正式海外派遣的月度补贴金额是多少，而不是短期出差报销费用？",
        "relevant_chunk_ids": [
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0"
        ],
        "expected_source": "new_company_policy.txt",
        "test_type": "hard_negative",
    },
    {
        "question": "长期海外派遣员工的补贴是否按照季度绩效考核结果计算？",
        "relevant_chunk_ids": [
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0",
            "f715d2a933dfa22c56e0f865532c397b9bc5d11e2f92b3ebbba2fbf7ebd136fd"
        ],
        "expected_source": "new_company_policy.txt",
        "test_type": "hard_negative",
    },
    {
        "question": "海外派遣补贴从正式派遣之日起计算，还是按照国内出差天数计算？",
        "relevant_chunk_ids": [
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0"
        ],
        "expected_source": "new_company_policy.txt",
        "test_type": "hard_negative",
    },

    # ==========================================
    # E. Hard Negative：工作时间与考勤制度
    # 正确文本块：employee_handbook.txt chunk 0
    # 干扰文档：
    # - attendance_policy_test.txt
    # ==========================================

    {
        "question": "公司规定的正常上下班具体时间是什么？",
        "relevant_chunk_ids": [
            "6e5b317064e0aedecce4c2323e8aad50481b47064244d3a90a850d547912e7f1"
        ],
        "expected_source": "employee_handbook.txt",
        "test_type": "hard_negative",
    },
    {
        "question": "员工每周正常工作日具体是哪几天？",
        "relevant_chunk_ids": [
            "6e5b317064e0aedecce4c2323e8aad50481b47064244d3a90a850d547912e7f1"
        ],
        "expected_source": "employee_handbook.txt",
        "test_type": "hard_negative",
    },

# ==========================================
# F. Hard Negative：年假与病假
# 正确文本块：
# - Q19：employee_handbook.txt chunk 0
# - Q20：leave_policy_test.txt
# 干扰文档：
# - leave_policy_test.txt
# - employee_handbook.txt
# ==========================================

    {
        "question": "员工每年实际享有多少天带薪年假？",
        "relevant_chunk_ids": [
            "6e5b317064e0aedecce4c2323e8aad50481b47064244d3a90a850d547912e7f1"
        ],
        "expected_source": "employee_handbook.txt",
        "test_type": "hard_negative",
    },
    {
        "question": "员工申请病假时必须提交什么证明？",
        "relevant_chunk_ids": [
            "050a5fe2cd64e5f3894d4de874ded891a1615a8f967b3cf76e856fa538b2833d"
        ],
        "expected_source": "leave_policy_test.txt",
        "test_type": "hard_negative",
    },
]


# ==================================================
# 无答案问题
# 不参与普通 Recall@K / MRR
# ==================================================

UNANSWERABLE_QUESTIONS = [

    {
        "question": "员工需要满足什么具体条件才能申请海外派遣？",
        "reason": (
            "原始政策只说明符合条件的员工可以申请，"
            "没有列出具体资格条件。"
        ),
    },
    {
        "question": "公司有没有提供员工住房补贴？",
        "reason": "当前知识库没有住房补贴相关规定。",
    },
    {
        "question": "公司的年终奖具体是多少？",
        "reason": "当前知识库没有年终奖金额信息。",
    },
    {
        "question": "公司给员工提供多少餐饮补贴？",
        "reason": "当前知识库没有餐饮补贴相关规定。",
    },
]
