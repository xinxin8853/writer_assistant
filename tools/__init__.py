"""项目骨架 · 工具层"""

from __future__ import annotations

import ast
import json
from typing import Any, Callable, Dict, List, Optional


class ToolError(RuntimeError):
    """工具执行失败（参数不对、外部接口挂了等）。"""


class Tool:
    """一个可被智能体调用的工具。"""

    def __init__(self, func: Callable[[Dict[str, Any]], Any], name: str,
                 description: str, parameters: Dict[str, Any]) -> None:
        self.func = func
        self.name = name
        self.description = description
        self.parameters = parameters

    def __call__(self, args: Dict[str, Any]) -> Any:
        try:
            return self.func(args)
        except Exception as exc:
            raise ToolError(f"工具 {self.name} 执行失败：{exc}") from exc

    def to_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """工具注册表。"""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, func: Callable[[Dict[str, Any]], Any], name: Optional[str] = None,
                 description: Optional[str] = None,
                 parameters: Optional[Dict[str, Any]] = None) -> Callable:
        tool = Tool(
            func=func,
            name=name or func.__name__,
            description=description or (func.__doc__ or "").strip(),
            parameters=parameters or {"type": "object", "properties": {}},
        )
        self._tools[tool.name] = tool
        return func

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def all(self) -> List[Tool]:
        return list(self._tools.values())

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def call(self, name: str, args: Optional[Dict[str, Any]] = None) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return json.dumps(
                {"error": f"工具 {name} 不存在", "available": self.names()},
                ensure_ascii=False,
            )
        try:
            result = tool(args or {})
        except ToolError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)


# --------------------------------------------------------------------------
# 下面是组员 B 新增的业务工具
# --------------------------------------------------------------------------

def check_sensitive_words(args: Dict[str, Any]) -> Dict[str, Any]:
    """检查文案中是否包含常见敏感词/违禁词。当用户要求合规检查时调用。"""
    text = str(args.get("text", ""))
    if not text:
        raise ToolError("text 不能为空")
    sensitive = ["最", "第一", "绝对", "100%", "根治", "永不复发"] 
    hits = [w for w in sensitive if w in text]
    return {"命中敏感词": hits if hits else "无", "建议": "请人工复核" if hits else "通过"}

def count_words_by_platform(args: Dict[str, Any]) -> Dict[str, Any]:
    """按平台规则统计文案字数是否达标。当生成后需要校验篇幅时调用。"""
    text = str(args.get("text", ""))
    platform = str(args.get("platform", "小红书"))
    rules = {"公众号": (800, 1200), "小红书": (300, 500), "短视频口播稿": (200, 300)}
    low, high = rules.get(platform, (0, 9999))
    length = len(text)
    status = "达标" if low <= length <= high else "需调整"
    return {"平台": platform, "字数": length, "规则范围": f"{low}-{high}", "状态": status}

def generate_titles(args: Dict[str, Any]) -> Dict[str, Any]:
    """根据主题生成多个备选标题。当用户需要标题灵感时调用。"""
    topic = str(args.get("topic", "")).strip()
    platform = str(args.get("platform", "小红书"))
    if not topic:
        raise ToolError("topic 不能为空")
    templates = [
        f"关于{topic}，我踩过的3个坑",
        f"{topic}入门指南：从0到1",
        f"为什么你做的{topic}总是没效果？",
        f"干货｜{topic}的5个关键细节",
    ]
    if platform == "短视频口播稿":
        templates = [f"3秒告诉你{topic}怎么做"] + templates[:3]
    return {"备选标题": templates}

def calculator(args: Dict[str, Any]) -> Dict[str, Any]:
    """计算数学表达式。当用户要求算数、求值、百分比时调用。"""
    expression = str(args.get("expression", "")).strip()
    if not expression:
        raise ToolError("expression 不能为空")
    allowed = set("0123456789+-*/().%^ ")
    if not set(expression) <= allowed:
        raise ToolError("表达式含不支持的字符，只允许数字和 + - * / ( ) . % ^")
    if "^" in expression:
        expression = expression.replace("^", "**")
    expression = expression.replace("%", "/100*")
    try:
        result = _safe_eval(expression)
    except Exception as exc:
        raise ToolError(f"表达式无法计算：{exc}") from exc
    return {"expression": expression, "result": result}


def _safe_eval(expr: str) -> float:
    tree = ast.parse(expr, mode="eval")
    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise ToolError("表达式只允许数字")
        if isinstance(node, ast.UnaryOp):
            value = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.USub):
                return -value
        if isinstance(node, ast.BinOp):
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            if isinstance(node.op, ast.Div):
                if right == 0: raise ToolError("除数不能为 0")
                return left / right
            if isinstance(node.op, ast.Pow):
                if abs(left) > 1e6 or abs(right) > 100: raise ToolError("幂运算数值过大")
                return left ** right
        raise ToolError("表达式只支持 + - * / ** 和括号")
    return _eval(tree)


def text_statistics(args: Dict[str, Any]) -> Dict[str, Any]:
    """统计一段文本的字符数、词数、行数。当用户要求统计文本篇幅时调用。"""
    text = str(args.get("text", ""))
    if not text:
        raise ToolError("text 不能为空")
    chinese = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    words = len(text.split())
    return {
        "字符数（含空格）": len(text),
        "字符数（不含空格）": len(text.replace(" ", "")),
        "中文字数": chinese,
        "英文词数": words,
        "行数": text.count("\n") + 1,
        "平均句长": round(len(text) / max(1, text.count("。") + text.count(".") + text.count("！") + text.count("?")), 2),
    }

def build_default_registry() -> ToolRegistry:
    """构造默认工具注册表。"""
    registry = ToolRegistry()

    registry.register(
        calculator, name="calculator", description="计算数学表达式。当用户要求算数、求值、百分比时调用。",
        parameters={"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    )
    registry.register(
        text_statistics, name="text_statistics", description="统计一段文本的字符数、词数、行数。",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    )
    
    # 【组员 B 注册的新工具】
    registry.register(
        check_sensitive_words, name="check_sensitive_words",
        description="检查文案中是否包含常见敏感词/违禁词。当用户要求合规检查时调用。",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    )
    registry.register(
        count_words_by_platform, name="count_words_by_platform",
        description="按平台规则统计文案字数是否达标。当生成后需要校验篇幅时调用。",
        parameters={"type": "object", "properties": {"text": {"type": "string"}, "platform": {"type": "string"}}, "required": ["text", "platform"]},
    )
    registry.register(
        generate_titles, name="generate_titles",
        description="根据主题生成多个备选标题。当用户需要标题灵感时调用。",
        parameters={"type": "object", "properties": {"topic": {"type": "string"}, "platform": {"type": "string"}}, "required": ["topic", "platform"]},
    )

    return registry