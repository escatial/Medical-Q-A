import os
import sys
import re
import hashlib
from typing import List, Dict, Optional, Tuple

import pandas as pd
from tqdm import tqdm

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# 兜底：让本文件可直接运行时也能导入项目配置
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import setting


def _clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _normalize_for_dedup(q: str, a: str) -> str:
    # 简单归一化用于去重（忽略空白与大小写差异）
    base = f"{q}|{a}".lower()
    base = re.sub(r"\s+", " ", base).strip()
    return hashlib.md5(base.encode("utf-8")).hexdigest()


def _chunk_text(text: str, size: int, overlap: int) -> List[str]:
    if size <= 0 or len(text) <= size:
        return [text]
    chunks = [] 
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap if overlap > 0 else end
        if start < 0:
            start = 0
    return chunks


def _guess_dept_from_filename(file_path: str) -> str:
    name = os.path.basename(file_path).lower()
    mapping = {
        "internal": "内科",
        "pediatrics": "儿科",
        "ob gyn": "妇产科",
        "andrology": "男科",
        "surgical": "外科",
        "medical oncology": "肿瘤科",
        "chatmed": "综合",
    }
    for k, v in mapping.items():
        if k in name:
            return v
    return "综合"


def _detect_qa_columns(df: pd.DataFrame) -> Optional[Tuple[str, str]]:
    cols_lower = [str(c).lower() for c in df.columns]
    candidates = [
        ("问题", "回答"),
        ("question", "answer"),
        ("q", "a"),
    ]
    for q_name, a_name in candidates:
        try:
            q_idx = cols_lower.index(q_name)
            a_idx = cols_lower.index(a_name)
            return df.columns[q_idx], df.columns[a_idx]
        except ValueError:
            continue
    if df.shape[1] >= 2:
        return df.columns[0], df.columns[1]
    return None


def _read_csv_safe(file_path: str, max_rows: Optional[int] = None) -> Optional[pd.DataFrame]:
    for enc in ("utf-8", "utf-8-sig", "gbk"):
        try:
            return pd.read_csv(file_path, encoding=enc, nrows=max_rows)
        except Exception:
            continue
    return None


def _csv_to_documents(
    file_path: str,
    chunk_size: int,
    chunk_overlap: int,
    max_rows: Optional[int],
    dedup_set: Optional[set],
) -> List[Document]:
    docs: List[Document] = []
    df = _read_csv_safe(file_path, max_rows=max_rows)
    if df is None or df.empty:
        return docs

    qa_cols = _detect_qa_columns(df)
    dept = _guess_dept_from_filename(file_path)

    if qa_cols is None:
        # 没有两列，退化为单列整行作为文本
        col0 = df.columns[0]
        for i, row in df.iterrows():
            text = _clean_text(str(row.get(col0, "")))
            if not text:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": os.path.basename(file_path),
                        "file_path": file_path,
                        "row_index": int(i),
                        "dept_guess": dept,
                    },
                )
            )
        return docs

    q_col, a_col = qa_cols
    for i, row in df.iterrows():
        q = _clean_text(str(row.get(q_col, "")))
        a = _clean_text(str(row.get(a_col, "")))
        if not q and not a:
            continue

        # 去重
        if dedup_set is not None:
            key = _normalize_for_dedup(q, a)
            if key in dedup_set:
                continue
            dedup_set.add(key)

        a_chunks = _chunk_text(a, chunk_size, chunk_overlap) if a else [""]
        for j, a_chunk in enumerate(a_chunks):
            content = f"问题：{q}\n回答：{a_chunk}"
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": os.path.basename(file_path),
                        "file_path": file_path,
                        "row_index": int(i),
                        "chunk_index": int(j),
                        "question": q,
                        "dept_guess": dept,
                    },
                )
            )
    return docs


def _get_embeddings(model_name: str):
    return HuggingFaceEmbeddings(model_name=model_name)


def build_index(
    data_dir: str,
    persist_dir: str,
    embed_model: str,
    chunk_size: int,
    chunk_overlap: int,
    index_limit_per_file: int = 1000,
    rebuild: bool = False,
) -> Dict:
    """
    从 data_dir 下所有 CSV 构建/追加向量索引到 persist_dir。
    返回索引构建信息：文档数、成功/失败文件数等。
    """
    os.makedirs(persist_dir, exist_ok=True)

    # 选择 embeddings
    embeddings = _get_embeddings(embed_model)
    # 根据嵌入模型生成集合名，确保与 rag.py 一致
    collection_name = f"medical_qa__{embed_model.split('/')[-1].replace('-', '_')}"

    # 初始化向量库（若已有则加载，否则后续新建/追加）
    vectorstore = None
    has_existing = any(os.scandir(persist_dir))
    if has_existing and not rebuild:
        try:
            vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings, collection_name=collection_name)
            _ = vectorstore.similarity_search("测试", k=1)
        except Exception:
            rebuild = True

    if rebuild:
        # 清空后重建
        import shutil
        try:
            shutil.rmtree(persist_dir)
        except Exception:
            pass
        os.makedirs(persist_dir, exist_ok=True)
        vectorstore = None

    # 收集所有 CSV 文档
    all_docs: List[Document] = []
    failed_files: List[str] = []
    dedup_set: set = set()

    files = [f.path for f in os.scandir(data_dir) if f.is_file() and f.name.lower().endswith(".csv")]
    for fp in tqdm(files, desc="索引构建", unit="file"):
        try:
            docs = _csv_to_documents(
                fp,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                max_rows=index_limit_per_file if index_limit_per_file and index_limit_per_file > 0 else None,
                dedup_set=dedup_set,
            )
            all_docs.extend(docs)
        except Exception:
            failed_files.append(fp)

    # 写入向量库
    if vectorstore is None:
        if all_docs:
            vectorstore = Ch roma.from_documents(
                documents=all_docs,
                embedding=embeddings,
                persist_directory=persist_dir,
                collection_name=collection_name,
            )
            if hasattr(vectorstore, "persist"):
                vectorstore.persist()
        else:
            vectorstore = Chroma(
                persist_directory=persist_dir,
                embedding_function=embeddings,
                collection_name=collection_name,
            )
    else:
        if all_docs:
            try:
                vectorstore.add_documents(all_docs)
                if hasattr(vectorstore, "persist"):
                    vectorstore.persist()
            except Exception:
                import shutil
                shutil.rmtree(persist_dir)
                os.makedirs(persist_dir, exist_ok=True)
                vectorstore = Chroma.from_documents(
                    documents=all_docs,
                    embedding=embeddings,
                    persist_directory=persist_dir,
                    collection_name=collection_name,
                )
                if hasattr(vectorstore, "persist"):
                    vectorstore.persist()

    return {
        "doc_count": len(all_docs),
        "file_count": len(files),
        "failed_files": failed_files,
        "persist_dir": persist_dir,
        "data_dir": data_dir,
        "rebuild": rebuild,
        "embed_model": embed_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "index_limit_per_file": index_limit_per_file,
    }


if __name__ == "__main__":
    # 从 Setting 读取配置并执行索引构建
    cfg = setting.Setting()
    data_dir = getattr(cfg, "DATA_DIR", os.path.join(PROJECT_ROOT, "data", "医疗数据"))
    persist_dir = getattr(cfg, "VECTOR_STORE_DIR", os.path.join(PROJECT_ROOT, "vector_store", "medical_qa"))
    embed_model = getattr(cfg, "EMBEDDING_MODEL", None) or getattr(cfg, "EMBEDDING_MODEL_NAME", "BAAI/bge-small-zh-v1.5")
    chunk_size = int(getattr(cfg, "CHUNK_SIZE", 512))
    chunk_overlap = int(getattr(cfg, "CHUNK_OVERLAP", 64))
    index_limit_per_file = int(getattr(cfg, "INDEX_LIMIT_PER_FILE", 1000))
    rebuild = bool(getattr(cfg, "REBUILD_INDEX", False))

    info = build_index(
        data_dir=data_dir,
        persist_dir=persist_dir,
        embed_model=embed_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        index_limit_per_file=index_limit_per_file,
        rebuild=rebuild,
    )
    print(f"索引完成：{info}")