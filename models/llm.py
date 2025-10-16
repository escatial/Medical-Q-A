import os
import sys
from langchain_community.chat_models import ChatZhipuAI, ChatTongyi
from config import setting

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

class LLInitializer:
    _instance = None
    def __new__(cls):
        if not cls._instance:
            cls._instance = super().__new__(cls)
        return cls._instance
    def __init__(self):
        self.llm = None
    def get_llm(self):
        if self.llm is None:
            # 妈的，已经失效了
            # self.llm = ChatZhipuAI(
            #     model_name="glm-4",
            #     api_key=setting.Setting().ZHIPU_KEY,
            #     temperature=setting.Setting().TEMPERATURE,
            # )
            self.tongyi_llm = ChatTongyi(
                model_name="qwen-plus",
                api_key=setting.Setting().QWEN_KEY,
                temperature=setting.Setting().TEMPERATURE,
            )
        return self.tongyi_llm
    
if __name__ == "__main__":
    llm = LLInitializer().get_llm()
    # print(llm.invoke("你好"))