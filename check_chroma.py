
import chromadb

print("ChromaDB 版本：", chromadb.__version__)

client = chromadb.PersistentClient(
    path="./data/chroma_db"
)

print("ChromaDB 初始化成功！")
