
import hashlib
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from loaders.document_loader import load_document
from rag.ingestion import DocumentIngestionService


router = APIRouter(prefix="/documents", tags=["Documents"])

ALLOWED_EXTENSIONS = {".txt", ".pdf", ".docx", ".md"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


def process_uploaded_file(
    file_path: str,
    original_filename: str,
    rag_service,
    document_id: str,
    file_hash: str
):
    """
    在线程池中解析文档并执行版本管理。

    处理流程：
    1. 查询已有文档
    2. 判断文件内容是否变化
    3. 计算新版本号
    4. 解析并写入新版本
    5. 验证新版本
    6. 删除旧版本文本块
    """

    vector_store = rag_service.vector_store

    old_result = vector_store.get_document_chunks(document_id)

    old_ids = old_result.get("ids", [])
    old_metadatas = old_result.get("metadatas", [])

    if old_ids:
        current_version = max(
            (
                metadata.get("version", 1)
                for metadata in old_metadatas
                if metadata
            ),
            default=1
        )

        current_hashes = {
            metadata.get("file_hash")
            for metadata in old_metadatas
            if metadata and metadata.get("file_hash")
        }

        if current_hashes == {file_hash}:
            return {
                "success": True,
                "skipped": True,
                "message": "文件内容没有变化，已跳过重复入库",
                "document_id": document_id,
                "version": current_version,
                "chunks": len(old_ids),
                "collection_count": vector_store.count()
            }

        new_version = current_version + 1

    else:
        new_version = 1

    documents = load_document(file_path)

    for document in documents:
        metadata = document.setdefault("metadata", {})
        metadata["source"] = original_filename

    ingestion_service = DocumentIngestionService(rag_service)

    result = ingestion_service.ingest_documents(
        documents,
        document_id=document_id,
        file_hash=file_hash,
        version=new_version
    )

    if not result.get("success"):
        return result

    new_result = vector_store.get_document_chunks(document_id)

    new_ids = new_result.get("ids", [])
    new_metadatas = new_result.get("metadatas", [])

    new_version_ids = [
        chunk_id
        for chunk_id, metadata in zip(new_ids, new_metadatas)
        if metadata
        and metadata.get("version") == new_version
        and metadata.get("file_hash") == file_hash
    ]

    if len(new_version_ids) != result["chunks"]:
        vector_store.delete_chunks_by_ids(new_version_ids)

        raise RuntimeError(
            "新版本写入验证失败，未清理旧版本数据"
        )

    if old_ids:
        vector_store.delete_chunks_by_ids(old_ids)

    return {
        "success": True,
        "skipped": False,
        "message": (
            "文档更新成功"
            if old_ids
            else "文档首次入库成功"
        ),
        "document_id": document_id,
        "version": new_version,
        "chunks": len(new_version_ids),
        "collection_count": vector_store.count()
    }


# ==================================================
# 1. 文档列表
# GET /documents
# ==================================================

@router.get("")
def list_documents(request: Request):
    """
    获取知识库中所有已登记文档。
    """

    rag_service = getattr(
        request.app.state,
        "rag_service",
        None
    )

    if rag_service is None:
        raise HTTPException(
            status_code=503,
            detail="RAG 服务尚未完成初始化"
        )

    documents = rag_service.vector_store.list_documents()

    return {
        "success": True,
        "total": len(documents),
        "documents": documents
    }


# ==================================================
# 2. 文档详情
# GET /documents/{document_id}
# ==================================================

@router.get("/{document_id}")
def get_document(
    document_id: str,
    request: Request
):
    """
    获取指定文档的元数据和全部文本块。
    """

    rag_service = getattr(
        request.app.state,
        "rag_service",
        None
    )

    if rag_service is None:
        raise HTTPException(
            status_code=503,
            detail="RAG 服务尚未完成初始化"
        )

    vector_store = rag_service.vector_store

    result = vector_store.get_document_chunks(document_id)

    ids = result.get("ids", [])
    documents = result.get("documents", [])
    metadatas = result.get("metadatas", [])

    if not ids:
        raise HTTPException(
            status_code=404,
            detail="文档不存在"
        )

    chunks = []

    for chunk_id, content, metadata in zip(
        ids,
        documents,
        metadatas
    ):
        chunks.append({
            "chunk_id": chunk_id,
            "content": content,
            "metadata": metadata or {}
        })

    return {
        "success": True,
        "document_id": document_id,
        "total_chunks": len(chunks),
        "metadata": metadatas[0] if metadatas else {},
        "chunks": chunks
    }


# ==================================================
# 3. 删除文档
# DELETE /documents/{document_id}
# ==================================================

@router.delete("/{document_id}")
def delete_document(
    document_id: str,
    request: Request
):
    """
    删除指定文档的全部文本块。

    只删除指定 document_id，不影响其他文档。
    """

    rag_service = getattr(
        request.app.state,
        "rag_service",
        None
    )

    if rag_service is None:
        raise HTTPException(
            status_code=503,
            detail="RAG 服务尚未完成初始化"
        )

    vector_store = rag_service.vector_store

    # 删除前先检查文档是否存在
    result = vector_store.get_document_chunks(document_id)

    old_ids = result.get("ids", [])

    if not old_ids:
        raise HTTPException(
            status_code=404,
            detail="文档不存在，无需删除"
        )

    # 执行删除
    deleted_count = vector_store.delete_document(document_id)

    # 删除后重新检查
    remaining = vector_store.get_document_chunks(document_id)

    if remaining.get("ids", []):
        raise HTTPException(
            status_code=500,
            detail="文档删除未完成，请检查向量数据库"
        )

    return {
        "success": True,
        "message": "文档删除成功",
        "document_id": document_id,
        "deleted_chunks": deleted_count,
        "collection_count": vector_store.count()
    }


# ==================================================
# 4. 上传文档
# POST /documents/upload
# ==================================================

@router.post("/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    document_id: str | None = Form(default=None)
):
    """
    上传文档并写入企业知识库。

    首次上传不传 document_id，系统自动生成 UUID。
    更新已有文档时，传入原 document_id。
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="文件名不能为空"
        )

    original_filename = Path(file.filename).name
    suffix = Path(original_filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="仅支持 TXT、PDF、DOCX、MD 文件"
        )

    if document_id is not None:
        document_id = document_id.strip()

        if not document_id:
            raise HTTPException(
                status_code=400,
                detail="document_id 不能为空字符串"
            )

    rag_service = getattr(
        request.app.state,
        "rag_service",
        None
    )

    if rag_service is None:
        raise HTTPException(
            status_code=503,
            detail="RAG 服务尚未完成初始化"
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="上传文件为空"
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="文件不能超过 20 MB"
        )

    if document_id is None:
        document_id = uuid.uuid4().hex

    file_hash = hashlib.sha256(content).hexdigest()

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name

        result = await run_in_threadpool(
            process_uploaded_file,
            temp_path,
            original_filename,
            rag_service,
            document_id,
            file_hash
        )

        if not result.get("success"):
            raise HTTPException(
                status_code=422,
                detail=result.get("message", "文档入库失败")
            )

        return {
            "success": True,
            "filename": original_filename,
            "document_id": result["document_id"],
            "version": result["version"],
            "skipped": result.get("skipped", False),
            "message": result["message"],
            "chunks": result["chunks"],
            "collection_count": result["collection_count"]
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"文档处理失败：{str(error)}"
        )

    finally:
        await file.close()

        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink()
