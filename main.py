import os
import sys

# 兜底：确保运行 main.py 时能导入项目内模块
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = CURRENT_DIR
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import setting
from tools.knowledge import build_index
from models.rag import RagSystem


def run_build_index(cfg, rebuild_flag: bool = False):
    data_dir = getattr(cfg, "DATA_DIR", os.path.join(PROJECT_ROOT, "data", "医疗数据"))
    persist_dir = getattr(cfg, "VECTOR_STORE_DIR", os.path.join(PROJECT_ROOT, "vector_store", "medical_qa"))
    # 统一嵌入模型来源：优先 EMBEDDING_MODEL，其次 EMBEDDING_MODEL_NAME
    embed_model = getattr(cfg, "EMBEDDING_MODEL", None) or getattr(cfg, "EMBEDDING_MODEL_NAME", "BAAI/bge-small-zh-v1.5")
    chunk_size = int(getattr(cfg, "CHUNK_SIZE", 512))
    chunk_overlap = int(getattr(cfg, "CHUNK_OVERLAP", 64))
    index_limit_per_file = int(getattr(cfg, "INDEX_LIMIT_PER_FILE", 1000))

    info = build_index(
        data_dir=data_dir,
        persist_dir=persist_dir,
        embed_model=embed_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        index_limit_per_file=index_limit_per_file,
        rebuild=rebuild_flag,
    )
    print(f"索引完成：{info['doc_count']} 文档，来自 {info['file_count']} 文件。持久化目录：{info['persist_dir']}")
    if info.get("failed_files"):
        print(f"失败文件数：{len(info['failed_files'])}")
        for fp in info["failed_files"][:5]:
            print(f"- {fp}")


def run_chat(cfg, top_k: int | None = None):
    rag = RagSystem()
    while True:
        try:
            q = input("请输入你的问题：").strip()
        except (EOFError, KeyboardInterrupt):   # 中断程序
            print("\n已退出。")
            break
        if not q:
            print("请输入非空问题。")
            continue

        result = rag.answer(q, top_k=top_k)
        print(result["result"])
        for s in result["sources"]:
            src = s.get("source")
            row = s.get("row_index")
            preview = s.get("preview")
            print(f"引用：{src} 行 {row} | {preview}")

        cont = input("是否继续？(y/n)").strip().lower()
        if cont != "y":
            break


def main():
    cfg = setting.Setting()
    args = [a.strip() for a in sys.argv[1:] if a.strip()]
    mode = args[0].lower() if args else "chat"

    if mode == "build":
        rebuild_flag = any(a in ("--rebuild", "-r") for a in args[1:])
        run_build_index(cfg, rebuild_flag=rebuild_flag)
    elif mode == "chat":
        top_k = None
        for a in args[1:]:
            if a.startswith("--top_k="):
                try:
                    top_k = int(a.split("=", 1)[1])
                except Exception:
                    pass
        run_chat(cfg, top_k=top_k)
    else:
        print("用法：python main.py [build|chat] [--rebuild] [--top_k=5]")
        print("示例：python main.py build --rebuild")
        print("示例：python main.py chat --top_k=5")


if __name__ == "__main__":
    main()