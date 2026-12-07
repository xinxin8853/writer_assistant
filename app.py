"""项目骨架 · 前端界面"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

from agents.core import AgentError, build_agent
from tools import build_default_registry

st.set_page_config(page_title="自媒体内容工厂", page_icon="✍️", layout="wide")

# ---- 侧边栏配置 ----
with st.sidebar:
    st.header("配置")
    backend = st.selectbox(
        "Agent 后端",
        ["openai_compat", "ms_agent"],
        help="推荐先用 openai_compat 跑通。"
    )
    model = st.text_input("模型", value=os.getenv("MODEL_NAME", "qwen-max"))
    st.caption("API Key 从 .env 读取，不在界面上显示。")
    
    # 【组员 C 增加平台选择】
    platform = st.selectbox("选择发布平台", ["小红书", "公众号", "短视频口播稿"])
    
    if st.button("清空对话"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---- 智能体实例 ----
if "agent" not in st.session_state or st.session_state.get("_backend") != backend:
    registry = build_default_registry()
    try:
        st.session_state.agent = build_agent(backend=backend, registry=registry)
        st.session_state._backend = backend
    except Exception as exc:
        st.error(f"初始化失败：{exc}")
        st.session_state.agent = None

agent = st.session_state.get("agent")

with st.expander("可用工具", expanded=False):
    if agent:
        st.write(", ".join(agent.available_tools()))
    else:
        st.write("（智能体未初始化）")

# ---- 主界面（组员 C 改造）----
st.title("✍️ 自媒体内容工厂")
st.caption("输入一个主题，选择平台，一键生成爆款文案")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

with st.form("my_form", clear_on_submit=True):
    topic = st.text_input("请输入你的文案主题（例如：秋季养生、新手化妆）：")
    submitted = st.form_submit_button("🚀 开始生成")

if submitted and topic:
    st.session_state.messages.append({"role": "user", "content": f"主题：{topic}，平台：{platform}"})
    with st.chat_message("user"):
        st.markdown(f"**主题**：{topic}\n\n**平台**：{platform}")
        
    with st.chat_message("assistant"):
        if agent is None:
            st.warning("智能体未初始化，请检查配置。")
        else:
            try:
                with st.spinner("AI 疯狂码字中，请稍候…"):
                    prompt = f"请为「{topic}」写一篇{platform}文案。写完后，请务必调用 check_sensitive_words 和 count_words_by_platform 进行自检。"
                    answer = agent.ask_with_tools(prompt)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except AgentError as exc:
                st.error(f"运行失败：{exc}")
            except Exception as exc:
                st.error(f"意外错误：{exc}")