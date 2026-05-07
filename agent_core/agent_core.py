"""
LLM Agent 实现。

1. Action Selector：LLM 决定下一步动作
2. Plan-Act-Observe：执行 -> 写 observation -> 再决策
3. Schema-driven Tool：所有工具统一输入输出格式
4. LangGraph：负责状态流转和循环

说明：
- 这里用 OpenAI 兼容接口举例，你可以替换成自己的 Qwen3.5 接口
- 如果你暂时不想接真模型，可以先把 llm_infer_action() 改成规则版返回假数据
"""

# 不使用 from __future__ import annotations：LangGraph 等对 TypedDict 做 get_type_hints 时，
# 若注解为字符串延迟求值，eval 环境往往不含 typing/Any，会报 name 'typing' / 'Any' is not defined。

import json
import os
from enum import Enum
from typing import Any, Optional, TypedDict

from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from openai import OpenAI

import requests
import re

# 在文件开头添加，禁用 HuggingFace 冗余输出
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# ============================================================
# 1. 动作空间定义
# ============================================================

class ActionType(str, Enum):
    ANSWER = "ANSWER"
    CLARIFY = "CLARIFY"
    CALL_TOOL = "CALL_TOOL"
    RETRIEVE = "RETRIEVE"
    REJECT = "REJECT"
    FINISH = "FINISH"


# ============================================================
# 2. 结构化 action schema
# ============================================================

class ActionOutput(BaseModel):
    # LLM 必须输出的核心字段
    next_action: ActionType = Field(..., description="下一步动作")
    reason: str = Field(..., description="为什么这么决策")
    is_task_complete: bool = Field(False, description="任务是否完成")

    # 可选字段：不同动作按需填写
    answer_text: Optional[str] = None
    clarify_question: Optional[str] = None

    tool_name: Optional[str] = None
    arguments: dict[str, Any] = Field(default_factory=dict)

    missing_slots: list[str] = Field(default_factory=list)
    retrieve_query: Optional[str] = None


# ============================================================
# 3. 工具 observation / 错误码
# ============================================================

class ToolErrorCode(str, Enum):
    MISSING_SLOT = "MISSING_SLOT"
    INVALID_SLOT = "INVALID_SLOT"
    API_TIMEOUT = "API_TIMEOUT"
    NO_RESULT = "NO_RESULT"
    AMBIGUOUS_ENTITY = "AMBIGUOUS_ENTITY"


def ok_observation(tool_name: str, result: Any) -> dict[str, Any]:
    """工具成功时统一返回格式。"""
    return {
        "ok": True,
        "tool_name": tool_name,
        "result": result,
        "error_code": None,
        "error_message": None,
    }


def err_observation(tool_name: str, error_code: str, error_message: str) -> dict[str, Any]:
    """工具失败时统一返回格式。"""
    return {
        "ok": False,
        "tool_name": tool_name,
        "result": None,
        "error_code": error_code,
        "error_message": error_message,
    }


# ============================================================
# 4. Tool 抽象：schema-driven tool
# ============================================================

class BaseTool:
    """
    所有工具统一抽象：
    - name
    - description
    - input_schema
    - examples
    - run()
    """

    name: str = ""
    description: str = ""
    input_schema: dict[str, Any] = {}
    examples: list[dict[str, Any]] = []

    def run(self, arguments: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class WeatherTool(BaseTool):
    name = "weather_tool"
    description = "查询指定城市、指定日期的天气"
    input_schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "城市，例如 上海"},
            "date": {"type": "string", "description": "日期，例如 明天"},
        },
        "required": ["city", "date"],
    }
    examples = [
        {"city": "上海", "date": "明天"},
        {"city": "北京", "date": "今天"},
    ]

    def run(self, arguments: dict[str, Any]) -> dict[str, Any]:
        city = arguments.get("city")
        date = arguments.get("date")

        if not city:
            return err_observation(self.name, ToolErrorCode.MISSING_SLOT, "缺少 city")
        if not date:
            return err_observation(self.name, ToolErrorCode.MISSING_SLOT, "缺少 date")

        # 这里是示例假数据，实际项目里接真实天气 API
        fake_result = {
            "city": city,
            "date": date,
            "weather": "小雨",
            "temperature": "18~23℃",
        }
        return ok_observation(self.name, fake_result)


class NavigationTool(BaseTool):
    name = "navigation_tool"
    description = "发起导航：根据目的地名称规划路线（示例实现，可对接地图 API）"
    input_schema = {
        "type": "object",
        "properties": {
            "destination": {"type": "string", "description": "目的地名称或地址"},
            "mode": {"type": "string", "description": "出行方式：驾车/步行/公交", "default": "驾车"},
        },
        "required": ["destination"],
    }
    examples = [{"destination": "天安门广场", "mode": "驾车"}]

    def run(self, arguments: dict[str, Any]) -> dict[str, Any]:
        dest = arguments.get("destination")
        if not dest:
            return err_observation(self.name, ToolErrorCode.MISSING_SLOT, "缺少 destination")
        mode = arguments.get("mode") or "驾车"
        return ok_observation(
            self.name,
            {"destination": dest, "mode": mode, "eta_minutes": 25, "route_summary": f"已为您规划{mode}前往「{dest}」的路线（演示）。"},
        )


class AlarmTool(BaseTool):
    name = "alarm_tool"
    description = "设置闹钟：在指定时间响铃"
    input_schema = {
        "type": "object",
        "properties": {
            "time": {"type": "string", "description": "响铃时间，如 明天7:00 或 2026-05-07 07:00"},
            "label": {"type": "string", "description": "闹钟标签，可选"},
        },
        "required": ["time"],
    }
    examples = [{"time": "明天早上7点", "label": "起床"}]

    def run(self, arguments: dict[str, Any]) -> dict[str, Any]:
        t = arguments.get("time")
        if not t:
            return err_observation(self.name, ToolErrorCode.MISSING_SLOT, "缺少 time")
        label = arguments.get("label") or "闹钟"
        return ok_observation(self.name, {"status": "scheduled", "time": t, "label": label})


class SendMessageTool(BaseTool):
    name = "send_message_tool"
    description = "发送短信或即时消息给指定联系人（演示：不落真实网）"
    input_schema = {
        "type": "object",
        "properties": {
            "contact": {"type": "string", "description": "联系人姓名或号码"},
            "content": {"type": "string", "description": "消息正文"},
        },
        "required": ["contact", "content"],
    }
    examples = [{"contact": "张三", "content": "我晚点到"}]

    def run(self, arguments: dict[str, Any]) -> dict[str, Any]:
        contact = arguments.get("contact")
        content = arguments.get("content")
        if not contact:
            return err_observation(self.name, ToolErrorCode.MISSING_SLOT, "缺少 contact")
        if not content:
            return err_observation(self.name, ToolErrorCode.MISSING_SLOT, "缺少 content")
        return ok_observation(
            self.name,
            {"status": "sent", "contact": contact, "preview": content[:80]},
        )


class ReminderTool(BaseTool):
    name = "reminder_tool"
    description = "创建提醒事项"
    input_schema = {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "提醒内容"},
            "time": {"type": "string", "description": "提醒时间"},
        },
        "required": ["content", "time"],
    }
    examples = [
        {"content": "带伞", "time": "明天下午出门前"},
    ]

    def run(self, arguments: dict[str, Any]) -> dict[str, Any]:
        content = arguments.get("content")
        time = arguments.get("time")

        if not content:
            return err_observation(self.name, ToolErrorCode.MISSING_SLOT, "缺少 content")
        if not time:
            return err_observation(self.name, ToolErrorCode.MISSING_SLOT, "缺少 time")

        return ok_observation(self.name, {"status": "created", "content": content, "time": time})


class KBSearchTool(BaseTool):
    name = "kb_search_tool"
    description = "在本地知识库中检索 FAQ、说明文档、本地知识条目"
    input_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "检索查询"},
        },
        "required": ["query"],
    }
    examples = [
        {"query": "校园网怎么重置密码"},
    ]

    def __init__(self):
        # 使用项目根目录的绝对路径
        import torch

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        chroma_path = os.path.join(project_root, "chroma_db")
        custom = os.environ.get("EMBEDDING_MODEL_DIR", "").strip()
        if custom and os.path.isdir(custom):
            embed_name = os.path.abspath(custom)
        else:
            _candidates = [
                os.path.join(
                    project_root,
                    "model",
                    "all-MiniLM-L6-v2",
                    "sentence-transformers",
                    "all-MiniLM-L6-v2",
                ),
                os.path.join(
                    project_root,
                    "all-MiniLM-L6-v2",
                    "sentence-transformers",
                    "all-MiniLM-L6-v2",
                ),
                os.path.join(project_root, "model", "all-MiniLM-L6-v2"),
            ]
            embed_name = next(
                (p for p in _candidates if os.path.isdir(p)),
                os.environ.get(
                    "EMBEDDING_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"
                ),
            )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[KBSearchTool] embed={embed_name} device={device}")

        self.embedding_model = HuggingFaceEmbeddings(
            model_name=embed_name,
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vectordb = Chroma(
            persist_directory=chroma_path,
            embedding_function=self.embedding_model
        )

    def run(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = arguments.get("query")
        if not query:
            return err_observation(self.name, ToolErrorCode.MISSING_SLOT, "缺少 query")

        try:
            # 语义检索，返回最相关的 3 个片段
            docs = self.vectordb.similarity_search(query, k=3)
            results = [doc.page_content for doc in docs]
            return ok_observation(self.name, {"query": query, "docs": results})
        except Exception as e:
            return err_observation(self.name, ToolErrorCode.API_TIMEOUT, f"检索失败: {str(e)}")


TOOLS: dict[str, BaseTool] = {
    "weather_tool": WeatherTool(),
    "navigation_tool": NavigationTool(),
    "alarm_tool": AlarmTool(),
    "send_message_tool": SendMessageTool(),
    "reminder_tool": ReminderTool(),
    "kb_search_tool": KBSearchTool(),
}


# ============================================================
# 5. Agent 状态定义
# ============================================================

class AgentState(TypedDict, total=False):
    # 用户输入
    user_query: str
    normalized_query: str

    # 记忆 / 历史
    history_summary: str
    recent_messages: list[dict[str, str]]

    # 槽位
    known_slots: dict[str, Any]
    missing_slots: list[str]

    # 当前 action
    current_action: dict[str, Any]

    # observation
    last_observation: dict[str, Any]
    observations: list[dict[str, Any]]

    # 检索结果
    retrieved_docs: list[str]
    force_retrieve: bool   # 新增：是否强制第一步使用检索
    pending_answer_from_retrieval: bool   # 标记检索后应立即回答

    # 输出
    final_answer: str

    # 执行控制
    step_count: int
    max_steps: int
    is_finished: bool

    # 错误恢复
    error_info: dict[str, Any]
    recovery_history: list[dict[str, Any]]


# ============================================================
# 6. LLM：Action Selector（最小修改处）
# ============================================================

class SimpleLLMClient:
    """
    接入本地 vLLM 部署的 Qwen3-4B 模型（OpenAI 兼容接口）
    """

    def __init__(self):
        # 与 deploy/start_vllm.sh 中 --served-model-name、端口一致；可用环境变量覆盖
        self.client = OpenAI(
            base_url=os.environ.get("VLLM_OPENAI_BASE", "http://localhost:8000/v1"),
            api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        )
        self.model_name = os.environ.get("VLLM_MODEL_NAME", "Qwen3-4B")

    def generate_json(self, prompt: str) -> dict[str, Any]:
        """
        调用 vLLM 服务，强制返回 JSON 格式的动作决策。
        """
        content = ""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一个严格的 JSON 输出器。只输出合法的 JSON，不要输出任何思考过程、注释或 markdown 标记。"
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.1,
                max_tokens=256,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False}
                },
            )
            content = response.choices[0].message.content.strip()
            
            # 移除 Qwen3 的思考标签和内容
            import re
            # 移除 <｜...｜> 格式的标签和内容
            content = re.sub(r'<｜[^｜]*｜>.*?<｜/[^｜]*｜>', '', content, flags=re.DOTALL)
            content = re.sub(r'<｜[^｜]*｜>', '', content)
            content = re.sub(r'<｜/[^｜]*｜>', '', content)
            
            # 处理可能的 markdown 代码块包裹
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
            
            return json.loads(content)
        except json.JSONDecodeError as e:
            snippet = (content or "")[:400]
            print(f"[LLM JSON Parse Error] {e}, raw: {snippet}")
            return {
                "next_action": "CLARIFY",
                "clarify_question": "没有理解模型输出，请换一种说法重试。",
                "missing_slots": [],
                "reason": f"JSON 解析失败: {e}",
                "is_task_complete": False,
            }
        except Exception as e:
            # 如果 LLM 调用失败，返回一个安全的 CLARIFY 兜底动作
            print(f"[LLM Error] {e}")
            return {
                "next_action": "CLARIFY",
                "clarify_question": "系统暂时无法处理，请稍后再试。",
                "missing_slots": [],
                "reason": f"LLM 调用异常: {e}",
                "is_task_complete": False
            }


# 替换全局客户端实例
llm_client = SimpleLLMClient()

# ============================================================
# 新增：BERT 门控客户端
# ============================================================

class BertGatingClient:
    """
    调用 BERT 服务（8001 端口）进行意图分类与门控分流。
    """
    def __init__(self, base_url: str = "http://localhost:8001"):
        self.base_url = base_url

    def predict(self, text: str) -> dict[str, Any]:
        """
        调用 /predict 接口，返回分类结果及置信度。
        """
        try:
            base = self.base_url.rstrip("/")
            response = requests.post(
                f"{base}/predict",
                json={"text": text},
                timeout=5
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            # 降级：返回默认分类，走 Agent 流程
            print(f"[BERT Gateway Error] {e}, fallback to Agent.")
            return {
                "label": "TOOL_CANDIDATE",
                "confidence": 0.0,
                "probabilities": {}
            }
            
def build_summary_prompt(state: AgentState) -> str:
    """
    构造用于生成最终答案的提示词，要求 LLM 基于检索文档进行简洁回答。
    """
    user_query = state.get("user_query", "")
    retrieved_docs = state.get("retrieved_docs", [])
    # 拼接前两篇文档内容（每篇限制长度，避免超出上下文）
    doc_text = "\n\n---\n\n".join([doc[:500] for doc in retrieved_docs[:2]])
    
    prompt = f"""
你是一个基于《iPhone 使用手册》知识库的问答助手。请根据以下检索到的文档内容，回答用户问题。

【严格要求】
- 回答必须极度简洁，不超过 2 句话，只给出核心操作步骤或关键信息。
- 直接基于文档内容回答，不要添加任何额外解释、问候语或客套话。
- 输出格式必须为严格的 JSON，包含 next_action、answer_text、reason、is_task_complete 字段。

用户问题：{user_query}

检索到的文档片段：
{doc_text}

【输出 JSON 格式示例】
{{
  "next_action": "ANSWER",
  "answer_text": "同时按下侧边按钮和音量上键即可截屏。",
  "reason": "依据手册中的截屏操作描述",
  "is_task_complete": true
}}
"""
    return prompt.strip()


def build_action_prompt(state: AgentState) -> str:
    """
    给 LLM 的提示词。
    尽量简单，重点是让模型：
    1. 只能在动作空间里选
    2. 只能输出 JSON
    3. 能看懂当前 observation / 错误 / 剩余步数
    """
    tool_desc_list = []
    for tool in TOOLS.values():
        tool_desc_list.append({
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.input_schema,
            "examples": tool.examples,
        })
    # ----- 新增：强制检索前缀 -----
    force_prefix = ""
    if state.get("force_retrieve"):
        force_prefix = """
【❗️最高优先级指令】
用户问题在本地《iPhone 使用手册》中已找到高度相关内容。
你必须且立即使用 RETRIEVE 动作，查询词即为用户原始问题。
禁止使用 ANSWER、CALL_TOOL 等其他动作。
"""

    prompt = f"""
{force_prefix}    
你是一个面向语音任务执行的 Agent 决策器。
你不能直接闲聊输出一大段自然语言。
你必须先输出下一步结构化 action JSON。

【重要：本地知识库说明】
本地已存储《iPhone 使用手册》全文向量库。当用户询问 iPhone 操作、功能、设置等问题时：
- 必须优先使用 RETRIEVE 动作检索知识库
- 检索结果将作为 ANSWER 的唯一依据
- 严禁使用模型自身知识直接回答

【动作空间】
- ANSWER：直接回答
- CLARIFY：发起最小必要澄清
- CALL_TOOL：调用外部工具
- RETRIEVE：触发知识库检索
- REJECT：拒答或说明不支持
- FINISH：任务完成并终止

【规则】
1. 只能输出一个 JSON 对象，不要输出解释文字
2. 如果缺少关键槽位，优先 CLARIFY
3. 如果需要真实世界实时信息，优先 CALL_TOOL
4. 如果适合从本地知识库找答案，使用 RETRIEVE
5. 工具失败后，要根据 error_code 决定：
   - MISSING_SLOT / AMBIGUOUS_ENTITY -> CLARIFY
   - INVALID_SLOT -> CLARIFY 或 REJECT
   - API_TIMEOUT -> 可重试一次，否则说明失败
   - NO_RESULT -> 询问用户是否调整条件
6. 如果已经拿到足够结果，可以 ANSWER 或 FINISH
7. 澄清问题必须“最小必要”，不要一次问很多
8. 当前剩余步数有限，避免无意义循环

【可用工具】
{json.dumps(tool_desc_list, ensure_ascii=False, indent=2)}

【当前状态】
user_query = {state.get("user_query", "")}
normalized_query = {state.get("normalized_query", "")}
history_summary = {state.get("history_summary", "")}
known_slots = {json.dumps(state.get("known_slots", {}), ensure_ascii=False)}
missing_slots = {json.dumps(state.get("missing_slots", []), ensure_ascii=False)}
last_observation = {json.dumps(state.get("last_observation", {}), ensure_ascii=False)}
retrieved_docs = {json.dumps(state.get("retrieved_docs", []), ensure_ascii=False)}
step_count = {state.get("step_count", 0)}
max_steps = {state.get("max_steps", 6)}

【输出 JSON 格式示例】
调用工具：
{{
  "next_action": "CALL_TOOL",
  "tool_name": "weather_tool",
  "arguments": {{
    "city": "上海",
    "date": "明天"
  }},
  "missing_slots": [],
  "reason": "用户询问明日天气，需要调用天气工具获取真实结果",
  "is_task_complete": false
}}

回答问题（必须填写 answer_text 字段，包含具体回答内容）：
{{
  "next_action": "ANSWER",
  "answer_text": "上海明天小雨，气温18~23℃。",
  "reason": "已获取天气信息，可以直接回答",
  "is_task_complete": true
}}

如果要澄清：
{{
  "next_action": "CLARIFY",
  "clarify_question": "你想查询哪个城市的天气？",
  "missing_slots": ["city"],
  "reason": "缺少关键地点信息，无法调用天气工具",
  "is_task_complete": false
}}
"""
    return prompt.strip()


def llm_infer_action(state: AgentState) -> ActionOutput:
    """
    让 LLM 根据当前状态，决定下一步 action。
    """
    prompt = build_action_prompt(state)
    raw = llm_client.generate_json(prompt)
    try:
        return ActionOutput(**raw)
    except Exception as e:
        print(f"[ActionOutput parse] {e}, raw keys={list(raw.keys())}")
        return ActionOutput(
            next_action=ActionType.CLARIFY,
            reason="结构化输出字段不完整，请澄清",
            clarify_question="请用更简短的一句话说明你的需求。",
            is_task_complete=False,
        )


# ============================================================
# 7. 一些小工具函数
# ============================================================

def append_observation(state: AgentState, obs: dict[str, Any]) -> list[dict[str, Any]]:
    history = list(state.get("observations", []))
    history.append(obs)
    return history


def append_recovery(state: AgentState, item: dict[str, Any]) -> list[dict[str, Any]]:
    history = list(state.get("recovery_history", []))
    history.append(item)
    return history


def should_retry_timeout(state: AgentState) -> bool:
    """
    极简单的超时重试策略：只允许一次。
    """
    count = 0
    for item in state.get("recovery_history", []):
        if item.get("type") == "timeout_retry":
            count += 1
    return count < 1


# ============================================================
# 8. LangGraph 节点：选择动作
# ============================================================

def select_action_node(state: AgentState) -> AgentState:
    # 步数保护
    if state.get("step_count", 0) >= state.get("max_steps", 6):
        return {
            "current_action": {
                "next_action": "FINISH",
                "reason": "达到最大步数，结束任务",
                "is_task_complete": True,
            }
        }

    # ========== 新增：检索后直接回答 ==========
    if state.get("pending_answer_from_retrieval") and state.get("retrieved_docs"):
        print("[Select Action] Asking LLM to summarize retrieved documents...")
        summary_prompt = build_summary_prompt(state)
        try:
            raw = llm_client.generate_json(summary_prompt)
            action = ActionOutput(**raw)
            return {
                "current_action": action.model_dump(),
                "step_count": state.get("step_count", 0) + 1,
                "pending_answer_from_retrieval": False,  # 清除标志
            }
        except Exception as e:
            print(f"[Select Action] LLM summary failed: {e}, fallback to manual answer.")
    # ========================================

    action = llm_infer_action(state)
    return {
        "current_action": action.model_dump(),
        "step_count": state.get("step_count", 0) + 1,
    }


# ============================================================
# 9. LangGraph 节点：执行动作
# ============================================================

def execute_action_node(state: AgentState) -> AgentState:
    """
    节点职责：
    - 根据 current_action 执行
    - 执行结果写回 state
    - observation 是后续重新规划的依据
    """
    action = state.get("current_action", {})
    next_action = action.get("next_action")

    # ---------- ANSWER ----------
    if next_action == ActionType.ANSWER.value:
        return {
            "final_answer": action.get("answer_text", ""),
            "is_finished": True,  # ANSWER 不一定终止，FINISH 才是明确终止
        }

    # ---------- CLARIFY ----------
    if next_action == ActionType.CLARIFY.value:
        return {
            "final_answer": action.get("clarify_question", "请补充更多信息。"),
            "missing_slots": action.get("missing_slots", []),
            "is_finished": True,   # 当前轮先结束，等待用户补充
        }

    # ---------- REJECT ----------
    if next_action == ActionType.REJECT.value:
        return {
            "final_answer": action.get("answer_text", "抱歉，这个请求我暂不支持。"),
            "is_finished": True,
        }

    # ---------- RETRIEVE ----------
    if next_action == ActionType.RETRIEVE.value:
        query = action.get("retrieve_query") or state.get("user_query", "")
        tool = TOOLS["kb_search_tool"]
        obs = tool.run({"query": query})
        
        retrieved_docs = obs["result"]["docs"] if obs["ok"] else []
        
        # 只要检索成功且有文档，就设置标志，交给 LLM 生成答案
        trigger_llm_answer = obs["ok"] and len(retrieved_docs) > 0
        
        return {
            "last_observation": obs,
            "observations": append_observation(state, obs),
            "retrieved_docs": retrieved_docs,
            "pending_answer_from_retrieval": trigger_llm_answer,
            # 不再预填 final_answer，留给 LLM 填写
        }

    # ---------- CALL_TOOL ----------
    if next_action == ActionType.CALL_TOOL.value:
        tool_name = action.get("tool_name")
        arguments = action.get("arguments", {})

        if tool_name not in TOOLS:
            obs = err_observation("unknown_tool", ToolErrorCode.INVALID_SLOT, f"未知工具: {tool_name}")
            return {
                "last_observation": obs,
                "observations": append_observation(state, obs),
                "error_info": obs,
            }

        tool = TOOLS[tool_name]
        obs = tool.run(arguments)

        # 缺参 / 无结果：直接结束本轮，低时延、少占步数
        if not obs["ok"]:
            ec = obs.get("error_code")
            if ec == ToolErrorCode.MISSING_SLOT:
                em = obs.get("error_message") or "必要信息"
                fa = em if ("缺少" in str(em) or str(em).startswith("请")) else f"请补充：{em}"
                return {
                    "last_observation": obs,
                    "observations": append_observation(state, obs),
                    "final_answer": fa,
                    "is_finished": True,
                    "error_info": obs,
                }
            if ec == ToolErrorCode.NO_RESULT:
                return {
                    "last_observation": obs,
                    "observations": append_observation(state, obs),
                    "final_answer": "未找到相关信息，请尝试调整查询条件。",
                    "is_finished": True,
                    "error_info": obs,
                }

        # API_TIMEOUT：自动重试一次
        if (not obs["ok"]) and obs["error_code"] == ToolErrorCode.API_TIMEOUT and should_retry_timeout(state):
            retry_obs = tool.run(arguments)
            return {
                "last_observation": retry_obs,
                "observations": append_observation(state, retry_obs),
                "recovery_history": append_recovery(state, {
                    "type": "timeout_retry",
                    "tool_name": tool_name,
                    "arguments": arguments,
                }),
                "error_info": retry_obs if not retry_obs["ok"] else {},
            }

        # ========== 新增槽位自动填充 ==========
        # 工具执行成功后，若结果包含可能的关键槽位（city/date/content/time），则自动存入 known_slots
        updated_slots = dict(state.get("known_slots", {}))
        if obs["ok"] and "result" in obs:
            result = obs["result"]
            # 简单规则：提取常见字段（可按需扩展）
            for slot_key in ["city", "date", "content", "time"]:
                if slot_key in result:
                    updated_slots[slot_key] = result[slot_key]
        # =====================================

        return {
            "last_observation": obs,
            "observations": append_observation(state, obs),
            "error_info": {} if obs["ok"] else obs,
            "known_slots": updated_slots,   # 新增：返回更新后的槽位字典
        }

    # ---------- FINISH ----------
    if next_action == ActionType.FINISH.value:
        return {
            "final_answer": action.get("answer_text") or "好的，任务已结束。",
            "is_finished": True,
        }

    # ---------- 兜底 ----------
    return {
        "final_answer": "系统未识别到合法动作，任务结束。",
        "is_finished": True,
    }

def update_memory_node(state: AgentState) -> AgentState:
    """
    节点职责：
    - 维护最近 N 轮对话窗口
    - 生成轻量级历史摘要（规则版，避免额外 LLM 调用）
    """
    user_query = state.get("user_query", "")
    final_answer = state.get("final_answer", "")

    # 1. 更新 recent_messages（保留最近 6 条）
    recent = list(state.get("recent_messages", []))
    if user_query:
        recent.append({"role": "user", "content": user_query})
    if final_answer:
        recent.append({"role": "assistant", "content": final_answer})
    recent = recent[-6:]  # 只保留最近 3 轮对话

    # 2. 生成简易摘要（规则拼接：任务目标 + 最新已知槽位）
    known_slots = state.get("known_slots", {})
    if known_slots:
        slot_str = "；".join([f"{k}: {v}" for k, v in known_slots.items()])
        summary = f"任务上下文：已获知 {slot_str}。"
    else:
        summary = "任务上下文：尚未获得具体信息。"

    return {
        "recent_messages": recent,
        "history_summary": summary,
    }


# ============================================================
# 10. LangGraph 路由：决定下一跳
# ============================================================

def route_after_select(state: AgentState) -> str:
    """
    select_action 后进入哪条边。
    """
    action = state.get("current_action", {})
    next_action = action.get("next_action")

    if next_action in [
        ActionType.ANSWER.value,
        ActionType.CLARIFY.value,
        ActionType.CALL_TOOL.value,
        ActionType.RETRIEVE.value,
        ActionType.REJECT.value,
        ActionType.FINISH.value,
    ]:
        return "execute_action"

    return "execute_action"


def route_after_execute(state: AgentState) -> str:
    """
    execute_action 后：
    - 若本轮已结束 -> 先更新短期记忆再 END
    - 否则继续 select_action，形成 Plan-Act-Observe 闭环
    """
    if state.get("is_finished", False):
        return "update_memory"

    action = state.get("current_action", {})
    next_action = action.get("next_action")

    if next_action in [
        ActionType.CALL_TOOL.value,
        ActionType.RETRIEVE.value,
        ActionType.ANSWER.value,
    ]:
        return "select_action"

    return "update_memory"


# ============================================================
# 11. 构建 LangGraph
# ============================================================

def build_agent_graph():
    graph = StateGraph(AgentState)

    graph.add_node("select_action", select_action_node)
    graph.add_node("execute_action", execute_action_node)
    graph.add_node("update_memory", update_memory_node)   # 新增

    graph.set_entry_point("select_action")

    graph.add_conditional_edges(
        "select_action",
        route_after_select,
        {"execute_action": "execute_action"},
    )

    graph.add_conditional_edges(
        "execute_action",
        route_after_execute,
        {
            "select_action": "select_action",
            "update_memory": "update_memory",
        },
    )

    graph.add_edge("update_memory", END)

    return graph.compile()


# ============================================================
# 12. 门控 + LangGraph：对外统一入口（Streamlit / API）
# ============================================================

_gating_client = BertGatingClient(
    base_url=os.environ.get("BERT_GATING_URL", "http://localhost:8001")
)


def _pre_retrieval_force_kb(user_input: str, label: str, confidence: float) -> bool:
    """高置信 SIMPLE_QA 且向量库命中时，强制走 RETRIEVE + Agent，避免幻觉答手册题。"""
    if not (label == "SIMPLE_QA" and confidence > float(os.environ.get("GATING_SIMPLE_QA_THRESHOLD", "0.92"))):
        return False
    try:
        kb_tool = TOOLS["kb_search_tool"]
        docs_with_scores = kb_tool.vectordb.similarity_search_with_score(user_input, k=3)
        if not docs_with_scores:
            return False
        top_score = docs_with_scores[0][1]
        return bool(top_score < 1.2 or len(docs_with_scores) > 0)
    except Exception as e:
        print(f"[Pre-Retrieval] {e}")
        return False


def _base_agent_state(
    user_query: str,
    force_retrieve: bool,
    recent_messages: Optional[list[dict[str, str]]] = None,
    history_summary: Optional[str] = None,
    known_slots: Optional[dict[str, Any]] = None,
) -> AgentState:
    return {
        "user_query": user_query,
        "normalized_query": user_query,
        "history_summary": history_summary or "",
        "recent_messages": list(recent_messages or []),
        "known_slots": dict(known_slots or {}),
        "missing_slots": [],
        "current_action": {},
        "last_observation": {},
        "observations": [],
        "retrieved_docs": [],
        "final_answer": "",
        "step_count": 0,
        "max_steps": int(os.environ.get("AGENT_MAX_STEPS", "8")),
        "is_finished": False,
        "error_info": {},
        "recovery_history": [],
        "force_retrieve": force_retrieve,
    }


def _is_trivial_greeting(text: str) -> bool:
    """极短寒暄不走向量检索，避免「你好」类 query 误触发 KB。"""
    t = text.strip().lower()
    return t in {
        "你好",
        "您好",
        "在吗",
        "嗨",
        "哈喽",
        "hello",
        "hi",
        "早上好",
        "晚上好",
        "下午好",
    }


def run_agent_turn(
    user_input: str,
    recent_messages: Optional[list[dict[str, str]]] = None,
    history_summary: Optional[str] = None,
    known_slots: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    完整一问一答：BERT 门控 +（可选）向量预检 + shortcut 或 LangGraph Agent。
    返回 dict：success、final_answer、gating、path；成功时含 recent_messages / history_summary 供多轮写入。
    """
    text = (user_input or "").strip()
    if not text:
        return {"success": False, "error": "空输入", "final_answer": ""}

    if _is_trivial_greeting(text):
        client = SimpleLLMClient()
        bert_result = _gating_client.predict(text)
        gating_meta = {
            "label": bert_result.get("label", "SIMPLE_QA"),
            "confidence": float(bert_result.get("confidence", 0.0)),
            "raw": bert_result,
        }
        try:
            response = client.client.chat.completions.create(
                model=client.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "你是中文语音助手。用户只是在打招呼，请用一句简短友好的中文回应。",
                    },
                    {"role": "user", "content": text},
                ],
                temperature=0.3,
                max_tokens=64,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            final_answer = (response.choices[0].message.content or "").strip() or "你好，我在。"
        except Exception as e:
            print(f"[greeting LLM] {e}")
            final_answer = "你好，我在。请问需要什么帮助？"
        tail = list(recent_messages or [])
        merged = tail + [
            {"role": "user", "content": text},
            {"role": "assistant", "content": final_answer},
        ]
        return {
            "success": True,
            "final_answer": final_answer,
            "gating": gating_meta,
            "path": "greeting_shortcut",
            "recent_messages": merged[-6:],
            "history_summary": history_summary or "",
        }

    bert_result = _gating_client.predict(text)
    label = bert_result.get("label", "TOOL_CANDIDATE")
    confidence = float(bert_result.get("confidence", 0.0))

    simple_thr = float(os.environ.get("GATING_SIMPLE_QA_THRESHOLD", "0.92"))
    unsafe_thr = float(os.environ.get("GATING_UNSAFE_THRESHOLD", "0.90"))
    # 阈值过低时，BERT 易把短问候误判为 ASR_NOISY；默认略保守，可用环境变量收紧/放宽
    noisy_thr = float(os.environ.get("GATING_NOISY_THRESHOLD", "0.96"))

    gating_meta = {"label": label, "confidence": confidence, "raw": bert_result}

    if label == "ASR_NOISY_OR_AMBIGUOUS" and confidence >= noisy_thr:
        return {
            "success": True,
            "final_answer": "没有听清，请再说一遍或简短打字说明您的需求。",
            "gating": gating_meta,
            "path": "asr_noisy_shortcut",
            "recent_messages": list(recent_messages or []),
            "history_summary": history_summary or "",
        }

    if label == "UNSAFE_OR_REJECT" and confidence >= unsafe_thr:
        return {
            "success": True,
            "final_answer": "抱歉，该请求涉及不安全或超出助手能力范围，无法继续。",
            "gating": gating_meta,
            "path": "reject",
            "recent_messages": list(recent_messages or []),
            "history_summary": history_summary or "",
        }

    graph = build_agent_graph()

    if _pre_retrieval_force_kb(text, label, confidence):
        result = graph.invoke(
            _base_agent_state(text, True, recent_messages, history_summary, known_slots)
        )
        return {
            "success": True,
            "final_answer": result.get("final_answer") or "（无回复）",
            "gating": gating_meta,
            "path": "agent_forced_retrieve",
            "recent_messages": result.get("recent_messages", []),
            "history_summary": result.get("history_summary", ""),
            "known_slots": result.get("known_slots", {}),
        }

    if label == "SIMPLE_QA" and confidence > simple_thr:
        client = SimpleLLMClient()
        try:
            response = client.client.chat.completions.create(
                model=client.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "你是中文语音助手，回答极度简洁，一两句话，不要罗列无关内容。",
                    },
                    {"role": "user", "content": text},
                ],
                temperature=0.3,
                max_tokens=256,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            final_answer = (response.choices[0].message.content or "").strip() or "（无回复）"
        except Exception as e:
            print(f"[shortcut LLM] {e}")
            result = graph.invoke(
                _base_agent_state(text, False, recent_messages, history_summary, known_slots)
            )
            return {
                "success": True,
                "final_answer": result.get("final_answer") or "（无回复）",
                "gating": gating_meta,
                "path": "agent_fallback",
                "recent_messages": result.get("recent_messages", []),
                "history_summary": result.get("history_summary", ""),
                "known_slots": result.get("known_slots", {}),
            }
        tail = list(recent_messages or [])
        merged = tail + [
            {"role": "user", "content": text},
            {"role": "assistant", "content": final_answer},
        ]
        return {
            "success": True,
            "final_answer": final_answer,
            "gating": gating_meta,
            "path": "simple_qa_shortcut",
            "recent_messages": merged[-6:],
            "history_summary": history_summary or "",
        }

    result = graph.invoke(
        _base_agent_state(text, False, recent_messages, history_summary, known_slots)
    )
    return {
        "success": True,
        "final_answer": result.get("final_answer") or "（无回复）",
        "gating": gating_meta,
        "path": "agent",
        "recent_messages": result.get("recent_messages", []),
        "history_summary": result.get("history_summary", ""),
        "known_slots": result.get("known_slots", {}),
    }


if __name__ == "__main__":
    import sys

    user_input = sys.argv[1] if len(sys.argv) > 1 else "北京今天的天气？"
    out = run_agent_turn(user_input)
    print(json.dumps(out, ensure_ascii=False, indent=2))