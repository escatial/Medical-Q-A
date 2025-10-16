import os


class Setting:
    QWEN_KEY = "sk-1f8ee9ab27b141c2b872cc54c0fd3083"
    ZHIPU_KEY = "b6eccb358024459d9c8f5945e4d4b9f1.pbxxHZUEyhiQAnCf"

    # 知识库路径
    KNOWLEDGE_PATH = "glm-4"
    TEMPERATURE = 0.2

    # 文件路径
    KNOWLEDGE_PATH = os.path.join(os.path.dirname(__file__), "../knowledge")
    DB_PATH = os.path.join(os.path.dirname(__file__), "../db")
    # rag配置
    # 嵌入模型（有效的 HuggingFace repo id）
    EMBEDDING_MODEL = "moka-ai/m3e-base"
    # 供 tools/knowledge.py 使用的同名字段，保持一致
    EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
    # chroma数据库路径
    CHROMA_PATH = "chroma_db"
    # 拆分文档块大小
    CHUNK_SIZE = 500
    # 拆分文档块重叠大小
    CHUNK_OVERLAP = 50


# setting = Setting()
