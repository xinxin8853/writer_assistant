"""项目骨架 · 智能体核心"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

try:
    from tools import ToolRegistry, build_default_registry
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tools import ToolRegistry, build_default_registry

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def load_dotenv() -> None:
    """极简 .env 加载（避免强依赖 python-dotenv）。"""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


@dataclass
class AgentConfig:
    """智能体配置。全部来自环境变量，不硬编码密钥。"""

    model: str = field(default_factory=lambda: os.getenv("MODEL_NAME", "qwen-max"))
    api_key: str = field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", ""))
    base_url: str = field(
        default_factory=lambda: os.getenv("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL)
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("TEMPERATURE", "0.3"))
    )
    max_tool_rounds: int = field(
        default_factory=lambda: int(os.getenv("MAX_TOOL_ROUNDS", "5"))
    )
    # 【组员 A 修改的地方】自媒体写作系统提示词
    system_prompt: str = field(
        default_factory=lambda: os.getenv(
            "SYSTEM_PROMPT",
            "你是一个专业的自媒体内容工厂助手。用户会给你一个主题和选择的平台。\n"
            "你必须严格按照以下规则生成文案：\n"
            "1. 公众号：800-1200字，有小标题，语气专业但不生硬，逻辑严密。**结尾必须留一个引发讨论的互动问题。**\n"
            "2. 小红书：300-500字，多用emoji和换行，语气亲切像闺蜜分享，开头要有吸引力。**结尾必须包含 3-5 个相关的 #话题标签。**\n"
            "3. 短视频口播稿：200-300字（约60-90秒），开头前3秒必须有强钩子，节奏快，结尾有互动引导。\n"
            "约束：不要编造数据和事实。如果需要，你可以调用工具检查敏感词或统计字数。"
        )
    )

    def missing_key(self) -> bool:
        return not self.api_key


class AgentError(RuntimeError):
    """智能体运行期错误（缺 Key、接口失败、工具异常）。"""


class BaseAgent(ABC):
    """智能体统一接口。"""

    name: str = "base"

    @abstractmethod
    def chat(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        pass

    @abstractmethod
    def ask_with_tools(self, message: str) -> str:
        pass

    @abstractmethod
    def available_tools(self) -> List[str]:
        pass


class OpenAICompatAgent(BaseAgent):
    name = "openai_compat"

    def __init__(self, config: Optional[AgentConfig] = None,
                 registry: Optional[ToolRegistry] = None) -> None:
        load_dotenv()
        self.config = config or AgentConfig()
        self.registry = registry or build_default_registry()
        self._client = None

    def _get_client(self):
        if self._client is None:
            if self.config.missing_key():
                raise AgentError("缺少 DASHSCOPE_API_KEY。请复制 .env.example 为 .env 并填入 API Key。")
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise AgentError("缺少依赖 openai，请执行 pip install -r requirements.txt") from exc
            self._client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
            )
        return self._client

    def available_tools(self) -> List[str]:
        return self.registry.names()

    def _tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self.registry.all()
        ]

    def ask_with_tools(self, message: str) -> str:
        client = self._get_client()
        tools = self._tool_schemas()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": message},
        ]

        for _ in range(self.config.max_tool_rounds):
            rsp = client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                tools=tools if tools else None,
                temperature=self.config.temperature,
            )
            choice = rsp.choices[0].message
            calls = getattr(choice, "tool_calls", None)
            if not calls:
                return choice.content or ""

            messages.append({
                "role": "assistant",
                "content": choice.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in calls
                ],
            })

            for call in calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self.registry.call(name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": result if isinstance(result, str) else json.dumps(result, ensure_ascii=False),
                })

        return "（已达到最大工具调用轮数，请提高 MAX_TOOL_ROUNDS 或缩小问题范围。）"

    def chat(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        client = self._get_client()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt},
        ]
        messages.extend(history or [])
        messages.append({"role": "user", "content": message})
        rsp = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
        )
        return rsp.choices[0].message.content or ""


class MsAgentAgent(BaseAgent):
    name = "ms_agent"

    def __init__(self, config: Optional[AgentConfig] = None,
                 registry: Optional[ToolRegistry] = None,
                 agent_config_path: Optional[str] = None) -> None:
        load_dotenv()
        self.config = config or AgentConfig()
        self.registry = registry or build_default_registry()
        self.agent_config_path = agent_config_path or os.getenv("MS_AGENT_CONFIG", "")
        self._agent = None

    def _get_agent(self):
        if self._agent is None:
            try:
                from ms_agent import LLMAgent
            except ImportError as exc:
                raise AgentError(
                    "未安装 ms_agent。请执行 pip install ms-agent，"
                    "或改用 backend='openai_compat'（依赖更少，推荐先用它跑通）。"
                ) from exc
            kwargs: Dict[str, Any] = {}
            if self.agent_config_path:
                kwargs["config"] = self.agent_config_path
            self._agent = LLMAgent(**kwargs)
        return self._agent

    def available_tools(self) -> List[str]:
        return self.registry.names()

    def _flatten(self, result: Any) -> str:
        if result is None:
            return ""
        if isinstance(result, str):
            return result
        chunks: List[str] = []
        try:
            for message in result:
                content = getattr(message, "content", None)
                if content is None and isinstance(message, dict):
                    content = message.get("content")
                if content:
                    chunks.append(str(content))
        except TypeError:
            return str(result)
        return "\n".join(chunks) if chunks else str(result)

    def ask_with_tools(self, message: str) -> str:
        agent = self._get_agent()
        try:
            import asyncio
            result = asyncio.run(agent.run(message))
        except RuntimeError:
            import asyncio
            result = asyncio.get_event_loop().run_until_complete(agent.run(message))
        return self._flatten(result)

    def chat(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        return self.ask_with_tools(message)


def build_agent(backend: str = "openai_compat",
                config: Optional[AgentConfig] = None,
                registry: Optional[ToolRegistry] = None) -> BaseAgent:
    backend = (backend or "openai_compat").strip().lower()
    if backend in ("openai_compat", "openai", "compat"):
        return OpenAICompatAgent(config=config, registry=registry)
    if backend in ("ms_agent", "modelscope", "msagent"):
        return MsAgentAgent(config=config, registry=registry)
    raise AgentError(f"未知 backend：{backend}（可选 openai_compat / ms_agent）")