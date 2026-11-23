
from pathlib import Path

import pymupdf
from docx import Document


def load_txt(file_path):
    """读取 TXT 文件"""
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    return [{
        "text": text,
        "metadata": {
            "source": file_path.name,
            "file_type": "txt",
            "page": None
        }
    }]


def load_md(file_path):
    """读取 Markdown 文件"""
    with open(file_path, "r", encoding="utf-8-sig") as file:
        text = file.read()

    return [{
        "text": text,
        "metadata": {
            "source": file_path.name,
            "file_type": "md",
            "page": None
        }
    }]


def load_pdf(file_path):
    """逐页读取 PDF 文件"""
    results = []

    pdf = pymupdf.open(file_path)

    try:
        for page_index, page in enumerate(pdf):
            text = page.get_text()

            if text.strip():
                results.append({
                    "text": text,
                    "metadata": {
                        "source": file_path.name,
                        "file_type": "pdf",
                        "page": page_index + 1
                    }
                })
    finally:
        pdf.close()

    return results


def load_docx(file_path):
    """读取 Word 文档中的段落和表格"""
    document = Document(file_path)

    parts = []

    # 提取段落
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
            parts.append(" | ".join(cells))

    full_text = "\n".join(parts)

    return [{
        "text": full_text,
        "metadata": {
            "source": file_path.name,
            "file_type": "docx",
            "page": None
        }
    }]


def load_document(file_path):
    """根据文件扩展名选择读取方式"""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"文件不存在：{file_path}"
        )

    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        return load_txt(file_path)

    elif suffix == ".pdf":
        return load_pdf(file_path)

    elif suffix == ".docx":
        return load_docx(file_path)

    elif suffix == ".md":
        return load_md(file_path)

    else:
        raise ValueError(
            f"暂不支持该文件格式：{suffix}"
        )



def load_directory(directory):
    """读取目录下所有支持的文档。"""

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"目录不存在：{directory}"
        )

    if not directory.is_dir():
        raise NotADirectoryError(
            f"指定路径不是目录：{directory}"
        )

    documents = []

    supported_extensions = {
    ".txt", ".pdf", ".docx", ".md"
    }

    for file_path in directory.iterdir():

        if (
            file_path.is_file()
            and file_path.suffix.lower() in supported_extensions
        ):
            documents.extend(
                load_document(file_path)
            )

    return documents

