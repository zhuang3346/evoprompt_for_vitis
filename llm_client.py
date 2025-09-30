from abc import ABC, abstractmethod
from openai import OpenAI
from typing import Optional
import os

class BaseLLMClient(ABC):
    """LLM客户端的抽象基类，定义统一的接口规范"""
    
    @abstractmethod
    def generate(self, instruction: str, temperature: float = 0.7) -> Optional[str]:
        """向LLM API发送请求并返回生成的文本"""
        pass

class DeepSeekClient(BaseLLMClient):
    """DeepSeek API的具体实现"""
    
    def __init__(self, api_key: str, base_url: str, model: str):
        # 兼容 OpenAI SDK：其默认 base_url 包含 /v1，这里若缺失则补上
        norm_base = (base_url or "").rstrip("/")
        if not norm_base.endswith("/v1"):
            norm_base = norm_base + "/v1"
        self.client = OpenAI(api_key=api_key, base_url=norm_base)
        self.model = model

    def generate(self, instruction: str, temperature: float = 0.7) -> Optional[str]:
        """实现DeepSeek API调用"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个有帮助的助手。"},
                    {"role": "user", "content": instruction}
                ],
                temperature=temperature,
                stream=False
            )
            # 防御空响应
            if not response or not getattr(response, "choices", None):
                raise RuntimeError("LLM 返回空响应或缺少 choices 字段")
            return response.choices[0].message.content.strip()
        except Exception as e:
            # 尝试打印更详细的错误信息（包括状态码与响应体）
            extra = ""
            try:
                resp = getattr(e, 'response', None)
                if resp is not None:
                    status = getattr(resp, 'status_code', None)
                    text = getattr(resp, 'text', None)
                    extra = f"; status={status}; body={text[:300] if isinstance(text, str) else text}"
            except Exception:
                pass
            print(f"DeepSeek API请求失败: {e}{extra}")
            return None


def health_check(client: BaseLLMClient) -> tuple[bool, str]:
    """对 LLM 做一次最小化探测调用，验证 API Key/URL/模型是否可用。
    返回 (是否通过, 详情)。"""
    try:
        probe = "健康检查：请仅输出 PONG"
        out = client.generate(probe, temperature=0.0)
        if out is None:
            return False, "调用返回 None（可能为鉴权/网络/路径问题）"
        norm = out.strip().upper()
        if "PONG" in norm:
            return True, "PONG"
        return False, f"返回异常: {out!r}"
    except Exception as e:
        return False, f"异常: {e}"

# 全局LLM客户端实例
_llm_client_instance = None

def init_llm_client(client: BaseLLMClient):
    """初始化全局LLM客户端"""
    global _llm_client_instance
    _llm_client_instance = client

def get_llm_client() -> BaseLLMClient:
    """获取全局LLM客户端实例"""
    if _llm_client_instance is None:
        raise ValueError("LLM客户端未初始化，请先调用init_llm_client()")
    return _llm_client_instance
