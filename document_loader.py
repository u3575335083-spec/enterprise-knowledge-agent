
from pathlib import Path

import pymupdf
from docx import Document


# ==========================================
# 1. 配置
# ==========================================

DATA_DIR = Path("data/raw")

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".pdf",
    ".docx",
    ".md"
}


# ==========================================
# 2. 读取 TXT 文件
# ==========================================

def load_txt(file_path):
    """读取 TXT 文件，自动尝试常见编码"""

    file_path = Path(file_path)

    encodings = [
        "utf-8",
        "utf-8-sig",
        "gbk",
        "gb18030"
    ]

    content = None

    for encoding in encodings:
        try:
            content = file_path.read_text(
                encoding=encoding
            )
            break

        except UnicodeDecodeError:
            continue

    if content is None:
        raise ValueError(
            f"无法识别 TXT 文件编码：{file_path.name}"
        )

    if not content.strip():
        return []

    return [
        {
            "text": content,
            "metadata": {
                "source": file_path.name,
                "file_type": "txt",
                "page": None
            }
        }
    ]


# ==========================================
# 3. 读取 PDF 文件
# ==========================================

def load_pdf(file_path):
    """逐页读取 PDF 文件"""

    file_path = Path(file_path)

    results = []

    pdf = pymupdf.open(file_path)

    try:
        for page_index, page in enumerate(pdf):

            text = page.get_text("text")

            if text.strip():

                results.append(
                    {
                        "text": text,
                        "metadata": {
                            "source": file_path.name,
                            "file_type": "pdf",
                            "page": page_index + 1
                        }
                    }
                )

    finally:
        pdf.close()

    return results


# ==========================================
# 4. 读取 DOCX 文件
# ==========================================

def load_docx(file_path):
    """读取 Word 文档中的段落和表格"""

    file_path = Path(file_path)

    document = Document(file_path)

    parts = []

    # 提取普通段落
    for paragraph in document.paragraphs:

        text = paragraph.text.strip()

        if text:
            parts.append(text)

    # 提取表格
    for table in document.tables:

        for row in table.rows:

            cells = [
                cell.text.strip()
                for cell in row.cells
            ]

            row_text = " | ".join(cells)

            if row_text.strip():
                parts.append(row_text)

    full_text = "\n".join(parts)

    if not full_text.strip():
        return []

    return [
        {
            "text": full_text,
            "metadata": {
                "source": file_path.name,
                "file_type": "docx",
                "page": None
            }
        }
    ]


# ==========================================
# 5. 读取 Markdown 文件
# ==========================================

def load_md(file_path):
    """读取 Markdown 文件"""

    file_path = Path(file_path)

    encodings = [
        "utf-8",
        "utf-8-sig",
        "gbk",
        "gb18030"
    ]

    content = None

    for encoding in encodings:

        try:
            content = file_path.read_text(
                encoding=encoding
            )
            break

        except UnicodeDecodeError:
            continue

    if content is None:
        raise ValueError(
            f"无法识别 Markdown 文件编码：{file_path.name}"
        )

    if not content.strip():
        return []

    return [
        {
            "text": content,
            "metadata": {
                "source": file_path.name,
                "file_type": "md",
                "page": None
            }
        }
    ]


# ==========================================
# 6. 统一文档读取入口
# ==========================================

def load_document(file_path):
    """
    根据文件扩展名选择对应读取方式。

    返回格式：

    [
        {
            "text": "文档内容",
            "metadata": {
                "source": "文件名称",
                "file_type": "文件类型",
                "page": None
            }
        }
    ]
    """

    file_path = Path(file_path)

    # 检查文件是否存在
    if not file_path.exists():

        raise FileNotFoundError(
            f"文件不存在：{file_path}"
        )

    # 检查是否为普通文件
    if not file_path.is_file():

        raise ValueError(
            f"不是有效文件：{file_path}"
        )

    suffix = file_path.suffix.lower()

    # 检查文件格式
    if suffix not in SUPPORTED_EXTENSIONS:

        raise ValueError(
            f"暂不支持该文件格式：{suffix}"
        )

    # 根据文件类型调用对应函数
    if suffix == ".txt":

        return load_txt(file_path)

    elif suffix == ".pdf":

        return load_pdf(file_path)

    elif suffix == ".docx":

        return load_docx(file_path)

    elif suffix == ".md":

        return load_md(file_path)

    return []


# ==========================================
# 7. 批量读取目录
# ==========================================

def load_directory(directory=DATA_DIR, create_if_missing=False):
    """
    批量读取目录中的所有支持格式的文档。

    参数：
        directory:
            文档所在目录。

        create_if_missing:
            如果目录不存在，是否自动创建。

    返回：
        所有文档内容组成的列表。
    """

    directory = Path(directory)

    # 检查目录
    if not directory.exists():

        if create_if_missing:
            directory.mkdir(
                parents=True,
                exist_ok=True
            )

        else:
            raise FileNotFoundError(
                f"目录不存在：{directory}"
            )

    if not directory.is_dir():

        raise ValueError(
            f"指定路径不是目录：{directory}"
        )

    documents = []

    # 按文件名称排序，保证读取顺序稳定
    file_paths = sorted(
        directory.iterdir()
    )

    for file_path in file_paths:

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:

            loaded_documents = load_document(
                file_path
            )

            documents.extend(
                loaded_documents
            )

            print(
                f"读取成功：{file_path.name}，"
                f"文本块数量：{len(loaded_documents)}"
            )

        except Exception as error:

            print(
                f"读取失败：{file_path.name}，"
                f"原因：{error}"
            )

    return documents


# ==========================================
# 8. 本地测试
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("企业知识库文档读取测试")
    print("=" * 50)

    documents = load_directory(
        DATA_DIR,
        create_if_missing=True
    )

    print("\n文档读取完成！")

    print(
        f"总共读取到 {len(documents)} 个文档内容单元"
    )

    for index, document in enumerate(documents):

        print("\n" + "-" * 50)

        print(f"文档单元：{index + 1}")

        print(
            "来源：",
            document["metadata"]["source"]
        )

        print(
            "文件类型：",
            document["metadata"]["file_type"]
        )

        print(
            "页码：",
            document["metadata"]["page"]
        )

        print(
            "内容预览：",
            document["text"][:200]
        )
