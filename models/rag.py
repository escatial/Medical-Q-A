import os
import sys
import re
from typing import List, Dict, Optional
import pandas as pd

# LangChain & VectorStore
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_core.documents import Document

# 兜底：把项目根目录加入 sys.path，支持直接运行本文件
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import setting
from models.llm import LLInitializer


def _clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _chunk_text(text: str, size: int, overlap: int) -> List[str]:
    if size <= 0:
        return [text]
    if len(text) <= size:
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


def _detect_qa_columns(df: pd.DataFrame) -> Optional[tuple]:
    cols = [c.lower() for c in df.columns]
    # 常见中英文命名
    candidates = [
        (["问题", "回答"], True),
        (["question", "answer"], True),
        (["q", "a"], True),
    ]
    for pair, _ in candidates:
        try:
            q_idx = cols.index(pair[0])
            a_idx = cols.index(pair[1])
            return (df.columns[q_idx], df.columns[a_idx])
        except ValueError:
            continue
    # 兜底：前两列
    if df.shape[1] >= 2:
        return (df.columns[0], df.columns[1])
    return None


def _read_csv_safe(file_path: str, sample_rows: int) -> List[Document]:
    docs: List[Document] = []
    # 编码容错
    for enc in ("utf-8", "utf-8-sig", "gbk"):
        try:
            df = pd.read_csv(file_path, encoding=enc, nrows=sample_rows)
            break
        except Exception:
            df = None
    if df is None or df.empty:
        return docs

    qa_cols = _detect_qa_columns(df)
    if qa_cols is None:
        # 没有两列，尝试把第一列当整行文本
        col = df.columns[0]
        for i, row in df.iterrows():
            text = _clean_text(str(row.get(col, "")))
            if not text:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": os.path.basename(file_path),
                        "file_path": file_path,
                        "row_index": int(i),
                        "dept_guess": _guess_dept_from_filename(file_path),
                    },
                )
            )
        return docs

    q_col, a_col = qa_cols
    chunk_size = int(getattr(setting.Setting(), "CHUNK_SIZE", 512))
    chunk_overlap = int(getattr(setting.Setting(), "CHUNK_OVERLAP", 64))

    for i, row in df.iterrows():
        q = _clean_text(str(row.get(q_col, "")))
        a = _clean_text(str(row.get(a_col, "")))
        if not q and not a:
            continue
        if not a:
            a = ""

        # 对较长回答做分块，问题原文保留在每块中，提升语义检索相关性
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
                        "dept_guess": _guess_dept_from_filename(file_path),
                    },
                )
            )
    return docs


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


class RagSystem:
    """
    负责：
    - 初始化/加载向量库（Chroma）
    - 接入 LLM（LLInitializer 中的 provider 选择）
    - 构建 RetrievalQA 链
    - 提供 answer() 方法（返回答案与来源）
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            inst = super().__new__(cls)
            inst.qa_chain = None
            inst.vectorstore = None
            inst.persist_dir = None
            inst.data_dir = None
            inst.embeddings = None
            inst.llm = None
            cls._instance = inst
            cls._instance.initialize()
        return cls._instance

    def _get_cfg(self):
        cfg = setting.Setting()
        return {
            "data_dir": getattr(cfg, "DATA_DIR", os.path.join(PROJECT_ROOT, "data", "医疗数据")),
            "persist_dir": getattr(cfg, "VECTOR_STORE_DIR", os.path.join(PROJECT_ROOT, "vector_store", "medical_qa")),
            "embed_model": getattr(cfg, "EMBEDDING_MODEL", None)
                           or getattr(cfg, "EMBEDDING_MODEL_NAME", None)
                           or "BAAI/bge-small-zh-v1.5",
            "top_k": int(getattr(cfg, "TOP_K", 5)),
            "index_limit_per_file": int(getattr(cfg, "INDEX_LIMIT_PER_FILE", 1000)),
            "temperature": float(getattr(cfg, "TEMPERATURE", 0.3)),
        }

    def _get_embeddings(self, model_name: str):
        # 使用 HuggingFaceEmbeddings（需要 sentence-transformers）
        return HuggingFaceEmbeddings(model_name=model_name)

    def _load_or_build_vectorstore(self, data_dir: str, persist_dir: str, embed_model: str, index_limit_per_file: int):
        import shutil
        os.makedirs(persist_dir, exist_ok=True)
        self.embeddings = self._get_embeddings(embed_model)
    
        # 仅加载已有索引；验证失败则清空目录并提示先构建
        try:
            has_existing = any(os.scandir(persist_dir))
            if has_existing:
                self.vectorstore = Chroma(
                    persist_directory=persist_dir,
                    embedding_function=self.embeddings,
                )
                _ = self.vectorstore.similarity_search("测试", k=1)
                return
        except Exception as e:
            print(f"[Chroma] 索引加载失败：{e}")
            try:
                shutil.rmtree(persist_dir)
            except Exception:
                pass
            os.makedirs(persist_dir, exist_ok=True)
            print("[Chroma] 索引目录已清空，请先运行 tools/knowledge.py 构建索引。")
    
        # 无现成索引时，创建空向量库以保证流程可运行（检索将为空）
        self.vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=self.embeddings,
        )
        return

    def _build_prompt(self) -> PromptTemplate:
        template = (
            "你是一名严谨的中文医疗健康助手。基于提供的资料回答用户问题，"
            "不要编造；如果资料不足以给出明确建议，请说明不确定并建议就医。"
            "尽量简洁、分点呈现，并在答案结尾提醒“仅供参考，非诊断结论”。\n\n"
            "【资料】\n{context}\n\n【问题】\n{question}\n\n【回答】"
        )
        return PromptTemplate(template=template, input_variables=["context", "question"])

    def initialize(self):
        # 已初始化：直接返回
        if self.qa_chain is not None:
            return self.qa_chain

        cfg = self._get_cfg()
        self.data_dir = cfg["data_dir"]
        self.persist_dir = cfg["persist_dir"]

        self._load_or_build_vectorstore(
            data_dir=self.data_dir,
            persist_dir=self.persist_dir,
            embed_model=cfg["embed_model"],
            index_limit_per_file=cfg["index_limit_per_file"],
        )

        self.llm = LLInitializer().get_llm()

        # 使用 MMR 检索以提升多样性
        retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": cfg["top_k"],
                "fetch_k": max(cfg["top_k"] * 5, 50),
                "lambda_mult": 0.3,  # 越小越强调去冗余
            },
        )
        prompt = self._build_prompt()
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt},
        )
        return self.qa_chain

    def answer(self, query: str, top_k: Optional[int] = None) -> Dict:
        """
        执行检索问答，返回：
        - result: 模型回答文本
        - sources: 引用的片段来源（文件/问题摘要）
        """
        if self.qa_chain is None:
            self.initialize()

        # 动态调整 k 与 fetch_k，问题不同可拉大候选集，提升多样性
        if top_k is not None and self.vectorstore is not None:
            self.qa_chain.retriever.search_kwargs["k"] = int(top_k)
            self.qa_chain.retriever.search_kwargs["fetch_k"] = max(int(top_k) * 5, 50)

        out = self.qa_chain.invoke({"query": query})
        result_text = out.get("result", "")
        source_docs: List[Document] = out.get("source_documents") or []

        sources = []
        for d in source_docs:
            md = d.metadata or {}
            text = d.page_content or ""
            m = re.search(r"问题：(.*?)\n回答：(.*)", text, re.S)
            quote_question = m.group(1).strip() if m else (md.get("question") or "")
            quote_answer = m.group(2).strip() if m else text.strip()
            preview = (quote_answer[:200] + "…") if len(quote_answer) > 200 else quote_answer

            sources.append(
                {
                    "source": md.get("source"),
                    "file_path": md.get("file_path"),
                    "dept": md.get("dept_guess"),
                    "row_index": md.get("row_index"),
                    "question": md.get("question"),
                    "quote_question": quote_question,
                    "quote_answer": quote_answer,
                    "preview": preview,
                }
            )
        return {
            "result": result_text,
            "sources": sources,
            "disclaimer": "以上内容仅供参考，不作为医疗诊断依据。出现紧急或严重症状请及时就医。",
        }


if __name__ == "__main__":
    # 演示：仅初始化，不触发 LLM 调用；如需测试问答可取消下面两行注释
    rag = RagSystem()
    while True:
        use_answer = input("请输入你的问题：")
        demo = rag.answer(use_answer, top_k=5)
        print(demo["result"])
        for s in demo["sources"]:
            print(f"引用：{s.get('source')} 行 {s.get('row_index')} | {s.get('preview')}")
        if input("是否继续？(y/n)") != "y":
            break
    

