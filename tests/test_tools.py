"""自媒体内容工厂 · 业务工具与智能体自动化测试

运行方式（在项目根目录）：
    pytest -v

特点：
1. 只测试本项目自己的业务逻辑（敏感词、平台字数、标题、工具调用循环）；
2. 不调用真实大模型 API，不需要真实 API Key，不消耗额度；
3. 覆盖正常路径、边界值与异常输入，避免“骨架式”只断言字符串包含。
"""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agents.core import AgentConfig, AgentError, build_agent
from tools import (
    ToolError,
    build_default_registry,
    check_sensitive_words,
    count_words_by_platform,
    generate_titles,
)


# ---------------------------------------------------------------------------
# 测试辅助函数
# ---------------------------------------------------------------------------

def _call(registry, name, args):
    """调用工具并把 JSON 字符串解析成 dict，便于做精确断言。"""
    return json.loads(registry.call(name, args))


def _expect_raises(exc_type, fn, *args):
    """断言 fn(*args) 抛出指定异常，并返回异常对象。"""
    try:
        fn(*args)
    except exc_type as exc:
        return exc
    raise AssertionError(f"预期抛出 {exc_type.__name__}，但函数正常返回")


class _FakeCompletions:
    """伪造 OpenAI 兼容接口的 chat.completions.create。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


class _FakeClient:
    def __init__(self, responses):
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def _tool_call_response(tool_name, arguments):
    call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name=tool_name, arguments=json.dumps(arguments, ensure_ascii=False)),
    )
    message = SimpleNamespace(content="", tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _text_response(text):
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


# ---------------------------------------------------------------------------
# 1. 工具注册表
# ---------------------------------------------------------------------------

def test_registry_contains_business_tools():
    registry = build_default_registry()
    names = set(registry.names())
    assert {
        "calculator",
        "text_statistics",
        "check_sensitive_words",
        "count_words_by_platform",
        "generate_titles",
    } <= names


def test_tool_schema_can_be_exposed_to_llm():
    registry = build_default_registry()
    tool = registry.get("check_sensitive_words")
    assert tool is not None
    schema = tool.to_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "check_sensitive_words"
    assert schema["function"]["description"]
    assert schema["function"]["parameters"]["required"] == ["text"]

    count_tool = registry.get("count_words_by_platform")
    assert set(count_tool.parameters["required"]) == {"text", "platform"}


def test_unknown_tool_returns_error_instead_of_crashing():
    registry = build_default_registry()
    payload = _call(registry, "no_such_tool", {})
    assert "error" in payload
    assert "check_sensitive_words" in payload["available"]


# ---------------------------------------------------------------------------
# 2. 敏感词检查工具
# ---------------------------------------------------------------------------

def test_sensitive_words_hit_and_pass():
    registry = build_default_registry()

    hit = _call(registry, "check_sensitive_words", {"text": "这是全网最好的产品，100%有效"})
    assert set(hit["命中敏感词"]) == {"最", "100%"}
    assert hit["建议"] == "请人工复核"

    clean = _call(registry, "check_sensitive_words", {"text": "今天分享三个护肤小技巧"})
    assert clean["命中敏感词"] == "无"
    assert clean["建议"] == "通过"


def test_sensitive_words_reject_empty_text():
    payload = _call(build_default_registry(), "check_sensitive_words", {"text": ""})
    assert "error" in payload
    exc = _expect_raises(ToolError, check_sensitive_words, {"text": ""})
    assert "text 不能为空" in str(exc)


# ---------------------------------------------------------------------------
# 3. 平台字数统计工具
# ---------------------------------------------------------------------------

def test_word_count_boundaries_for_all_platforms():
    registry = build_default_registry()
    cases = [
        ("小红书", 299, "需调整"),
        ("小红书", 300, "达标"),
        ("小红书", 500, "达标"),
        ("小红书", 501, "需调整"),
        ("公众号", 799, "需调整"),
        ("公众号", 800, "达标"),
        ("公众号", 1200, "达标"),
        ("公众号", 1201, "需调整"),
        ("短视频口播稿", 199, "需调整"),
        ("短视频口播稿", 200, "达标"),
        ("短视频口播稿", 300, "达标"),
        ("短视频口播稿", 301, "需调整"),
    ]
    for platform, length, expected in cases:
        payload = _call(
            registry,
            "count_words_by_platform",
            {"text": "字" * length, "platform": platform},
        )
        assert payload["平台"] == platform, (platform, length)
        assert payload["字数"] == length, (platform, length)
        assert payload["状态"] == expected, (platform, length, payload)


def test_word_count_defaults_to_xiaohongshu_when_platform_missing():
    payload = _call(
        build_default_registry(),
        "count_words_by_platform",
        {"text": "字" * 300},
    )
    assert payload["平台"] == "小红书"
    assert payload["状态"] == "达标"


# ---------------------------------------------------------------------------
# 4. 备选标题工具
# ---------------------------------------------------------------------------

def test_generate_titles_contains_topic_and_platform_style():
    registry = build_default_registry()

    short_video = _call(
        registry,
        "generate_titles",
        {"topic": "秋季养生", "platform": "短视频口播稿"},
    )
    titles = short_video["备选标题"]
    assert len(titles) >= 4
    assert titles[0] == "3秒告诉你秋季养生怎么做"
    assert all("秋季养生" in title for title in titles)

    xiaohongshu = _call(
        registry,
        "generate_titles",
        {"topic": "秋季养生", "platform": "小红书"},
    )
    assert xiaohongshu["备选标题"][0] == "关于秋季养生，我踩过的3个坑"
    assert "3秒告诉你秋季养生怎么做" not in xiaohongshu["备选标题"]


def test_generate_titles_rejects_empty_topic():
    payload = _call(build_default_registry(), "generate_titles", {"topic": "  "})
    assert "error" in payload
    exc = _expect_raises(ToolError, generate_titles, {"topic": ""})
    assert "topic 不能为空" in str(exc)


# ---------------------------------------------------------------------------
# 5. 智能体配置与异常
# ---------------------------------------------------------------------------

def test_agent_without_api_key_raises_agent_error():
    agent = build_agent(
        backend="openai_compat",
        config=AgentConfig(api_key=""),
        registry=build_default_registry(),
    )
    assert "check_sensitive_words" in agent.available_tools()
    exc = _expect_raises(AgentError, agent.ask_with_tools, "写一篇小红书文案")
    assert "DASHSCOPE_API_KEY" in str(exc)


def test_unknown_backend_raises_agent_error():
    exc = _expect_raises(AgentError, build_agent, "not_a_backend")
    assert "未知 backend" in str(exc)


# ---------------------------------------------------------------------------
# 6. Agent 工具调用循环（用假客户端，不访问网络）
# ---------------------------------------------------------------------------

def test_agent_tool_loop_executes_tool_and_returns_final_answer():
    registry = build_default_registry()
    agent = build_agent(
        backend="openai_compat",
        config=AgentConfig(api_key="test-key", max_tool_rounds=5),
        registry=registry,
    )
    client = _FakeClient(
        [
            _tool_call_response(
                "count_words_by_platform",
                {"text": "字" * 300, "platform": "小红书"},
            ),
            _text_response("最终文案"),
        ]
    )
    agent._client = client

    answer = agent.ask_with_tools("请写一篇小红书文案并自检字数")

    assert answer == "最终文案"
    calls = client.chat.completions.calls
    assert len(calls) == 2

    # 第一次请求应把工具 schema 一起发给模型
    tool_names = {schema["function"]["name"] for schema in calls[0]["tools"]}
    assert {"check_sensitive_words", "count_words_by_platform", "generate_titles"} <= tool_names

    # 第二次请求应携带工具执行结果（role=tool），且结果为“达标”
    tool_messages = [m for m in calls[1]["messages"] if m["role"] == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["name"] == "count_words_by_platform"
    assert "达标" in tool_messages[0]["content"]


def test_agent_stops_after_max_tool_rounds():
    registry = build_default_registry()
    agent = build_agent(
        backend="openai_compat",
        config=AgentConfig(api_key="test-key", max_tool_rounds=2),
        registry=registry,
    )
    tool_response = _tool_call_response(
        "check_sensitive_words",
        {"text": "这是全网最好的产品"},
    )
    client = _FakeClient([tool_response, tool_response])
    agent._client = client

    answer = agent.ask_with_tools("请检查这段文案")

    assert "最大工具调用轮数" in answer
    assert len(client.chat.completions.calls) == 2
