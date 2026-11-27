
import pytest

from loaders.document_loader import load_document, load_directory


def test_load_txt(tmp_path):
    """测试 TXT 文件读取及元数据。"""
    file_path = tmp_path / "sample.txt"
    file_path.write_text("这是一个测试文档。", encoding="utf-8")

    documents = load_document(file_path)

    assert len(documents) == 1
    assert documents[0]["text"] == "这是一个测试文档。"
    assert documents[0]["metadata"]["source"] == "sample.txt"
    assert documents[0]["metadata"]["file_type"] == "txt"
    assert documents[0]["metadata"]["page"] is None


def test_load_missing_file():
    """测试不存在的文件。"""
    with pytest.raises(FileNotFoundError):
        load_document("missing_file.txt")


def test_load_unsupported_file(tmp_path):
    """测试不支持的文件格式。"""
    file_path = tmp_path / "sample.xlsx"
    file_path.write_text("test", encoding="utf-8")

    with pytest.raises(ValueError):
        load_document(file_path)


def test_load_directory(tmp_path):
    """测试目录批量读取。"""
    (tmp_path / "a.txt").write_text("文档 A", encoding="utf-8")
    (tmp_path / "b.md").write_text("文档 B", encoding="utf-8")

    documents = load_directory(tmp_path)

    assert len(documents) == 2
    assert {doc["metadata"]["source"] for doc in documents} == {
        "a.txt",
        "b.md",
    }


def test_load_missing_directory():
    """测试不存在的目录。"""
    with pytest.raises(FileNotFoundError):
        load_directory("missing_directory")


def test_load_markdown_with_utf8_bom(tmp_path):
    """测试带 UTF-8 BOM 的 Markdown 文件。"""
    file_path = tmp_path / "sample.md"
    file_path.write_text(
        "\ufeff# 测试标题\n这是 Markdown 内容。",
        encoding="utf-8",
    )

    documents = load_document(file_path)

    assert len(documents) == 1
    assert documents[0]["text"].startswith("# 测试标题")
    assert "\ufeff" not in documents[0]["text"]
    assert documents[0]["metadata"]["file_type"] == "md"


def test_load_pdf(tmp_path):
    """测试 PDF 逐页读取及页码元数据。"""
    import pymupdf

    file_path = tmp_path / "sample.pdf"

    pdf = pymupdf.open()

    page1 = pdf.new_page()
    page1.insert_text((72, 72), "PDF first page")

    page2 = pdf.new_page()
    page2.insert_text((72, 72), "PDF second page")

    pdf.save(file_path)
    pdf.close()

    documents = load_document(file_path)

    assert len(documents) == 2
    assert "PDF first page" in documents[0]["text"]
    assert "PDF second page" in documents[1]["text"]
    assert documents[0]["metadata"]["page"] == 1
    assert documents[1]["metadata"]["page"] == 2
    assert documents[0]["metadata"]["file_type"] == "pdf"


def test_load_docx(tmp_path):
    """测试 DOCX 段落和表格读取。"""
    from docx import Document

    file_path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("DOCX paragraph content")

    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Employee"
    table.cell(0, 1).text = "Department"

    document.save(file_path)

    documents = load_document(file_path)

    assert len(documents) == 1

    text = documents[0]["text"]

    assert "DOCX paragraph content" in text
    assert "Employee" in text
    assert "Department" in text
    assert " | " in text

    assert documents[0]["metadata"]["file_type"] == "docx"
    assert documents[0]["metadata"]["page"] is None


def test_load_directory_skips_unsupported_files_and_subdirectories(tmp_path):
    supported_file = tmp_path / "employee.txt"
    supported_file.write_text(
        "员工管理制度",
        encoding="utf-8"
    )

    unsupported_file = tmp_path / "employee.xlsx"
    unsupported_file.write_text(
        "不支持的文件",
        encoding="utf-8"
    )

    subdirectory = tmp_path / "subfolder"
    subdirectory.mkdir()

    (subdirectory / "nested.txt").write_text(
        "子目录中的文件",
        encoding="utf-8"
    )

    documents = load_directory(tmp_path)

    assert len(documents) == 1
    assert documents[0]["text"] == "员工管理制度"
    assert documents[0]["metadata"]["source"] == "employee.txt"


def test_load_directory_skips_unsupported_files_and_subdirectories(tmp_path):
    supported_file = tmp_path / "employee.txt"
    supported_file.write_text(
        "员工管理制度",
        encoding="utf-8"
    )

    unsupported_file = tmp_path / "employee.xlsx"
    unsupported_file.write_text(
        "不支持的文件",
        encoding="utf-8"
    )

    subdirectory = tmp_path / "subfolder"
    subdirectory.mkdir()

    (subdirectory / "nested.txt").write_text(
        "子目录中的文件",
        encoding="utf-8"
    )

    documents = load_directory(tmp_path)

    assert len(documents) == 1
    assert documents[0]["text"] == "员工管理制度"
    assert documents[0]["metadata"]["source"] == "employee.txt"


def test_load_directory_rejects_file_path(tmp_path):
    """测试传入文件路径而不是目录。"""
    file_path = tmp_path / "employee.txt"
    file_path.write_text(
        "员工管理制度",
        encoding="utf-8"
    )

    with pytest.raises(NotADirectoryError):
        load_directory(file_path)

def test_load_pdf_skips_empty_pages(tmp_path):
    """测试 PDF 中的空白页不会被加入结果。"""
    import pymupdf

    file_path = tmp_path / "empty_page.pdf"

    pdf = pymupdf.open()

    page1 = pdf.new_page()
    page1.insert_text((72, 72), "First page")

    pdf.new_page()  # 第 2 页为空白页

    page3 = pdf.new_page()
    page3.insert_text((72, 72), "Third page")

    pdf.save(file_path)
    pdf.close()

    documents = load_document(file_path)

    assert len(documents) == 2
    assert "First page" in documents[0]["text"]
    assert "Third page" in documents[1]["text"]
    assert [
        document["metadata"]["page"]
        for document in documents
    ] == [1, 3]

def test_load_docx_skips_empty_paragraphs(tmp_path):
    """测试 DOCX 中的空段落和纯空白段落会被跳过。"""
    from docx import Document

    file_path = tmp_path / "empty_paragraph.docx"

    document = Document()
    document.add_paragraph("First paragraph")
    document.add_paragraph("")
    document.add_paragraph("   ")
    document.add_paragraph("Last paragraph")
    document.save(file_path)

    documents = load_document(file_path)

    assert len(documents) == 1

    text = documents[0]["text"]

    assert text == "First paragraph\nLast paragraph"
    assert documents[0]["metadata"]["file_type"] == "docx"
    assert documents[0]["metadata"]["source"] == "empty_paragraph.docx"
