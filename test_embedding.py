
from rag.embeddings import LocalEmbedding


def main():

    # 1. 初始化模型
    embedding_model = LocalEmbedding()

    # 2. 准备测试文档
    documents = [
        "公司员工每年享有5天带薪年假。",
        "公司的工作时间是周一至周五，上午9点至下午6点。",
        "新员工试用期为3个月。",
        "员工请假需要提前向直属主管提交申请。",
        "公司为员工提供年度培训和职业发展机会。"
    ]

    # 3. 生成文档向量
    document_embeddings = (
        embedding_model.embed_documents(documents)
    )

    print("\n文档向量生成成功！")

    print("文档数量：", len(documents))

    print(
        "向量矩阵形状：",
        document_embeddings.shape
    )

    # 4. 生成用户问题向量
    query = "公司员工一年可以休几天带薪假？"

    query_embedding = embedding_model.embed_query(query)

    print("\n用户问题：", query)

    print(
        "问题向量形状：",
        query_embedding.shape
    )

    # 5. 计算相似度
    similarities = (
        document_embeddings @ query_embedding
    )

    print("\n语义相似度排序：")

    ranked_results = sorted(
        enumerate(similarities.tolist()),
        key=lambda item: item[1],
        reverse=True
    )

    for index, score in ranked_results:

        print("\n文档：", documents[index])

        print("相似度：", round(score, 4))


if __name__ == "__main__":
    main()
