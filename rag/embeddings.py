
from sentence_transformers import SentenceTransformer


class LocalEmbedding:
    def __init__(self):
        """
        初始化本地 BGE Embedding 模型
        """
        self.model_name = "BAAI/bge-small-zh-v1.5"

        # BGE 中文检索模型推荐的 Query 指令
        self.query_instruction = (
            "为这个句子生成表示以用于检索相关文章："
        )

        print("正在加载 BGE Embedding 模型...")

        self.model = SentenceTransformer(
            self.model_name,
            device="cpu"
        )

        print("BGE 模型加载成功！")

    def embed_documents(self, texts):
        """
        将多个文档文本转换为向量
        """
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return embeddings

    def embed_query(self, query):
        """
        将用户问题转换为检索向量
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("查询内容不能为空")

        query_text = self.query_instruction + query.strip()

        embedding = self.model.encode(
            query_text,
            normalize_embeddings=True
        )

        return embedding
