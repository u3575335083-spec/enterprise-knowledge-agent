
def split_text(text, chunk_size=300, overlap=50):
    """
    将文本切分成多个 Chunk。

    chunk_size: 每个文本块的最大字符数
    overlap: 相邻文本块之间的重叠字符数
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须大于等于 0 且小于 chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # 已经到达文本末尾，不再生成多余 Chunk
        if end >= len(text):
            break

        start += chunk_size - overlap

    return chunks


def split_documents(documents, chunk_size=300, overlap=50):
    """
    切分多个文档，并保留原始元数据。
    """

    all_chunks = []

    for document in documents:
        text = document["text"]
        metadata = document["metadata"]

        text_chunks = split_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for index, chunk in enumerate(text_chunks):
            all_chunks.append({
                "text": chunk,
                "metadata": {
                    **metadata,
                    "chunk_index": index
                }
            })

    return all_chunks
