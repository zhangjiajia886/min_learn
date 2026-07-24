"""生成进阶版 Agent 教程 notebook。运行后产出 agentjinjie2.ipynb。

进阶点（相对最小版）：
1. 用 OpenAI 原生 Function Calling (tools) 替代手写 JSON，模型直接返回结构化 tool_calls
2. run_agent 支持一轮内并行多工具调用，按 tool_call_id 精确回填结果
3. MockLLM 改造为返回同构的 message 对象，离线也能完整跑通
"""
import json
import os

cells = []


def md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    })


def code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    })


# ── 0. 标题 ──────────────────────────────────────────────
md("""# 进阶版 Agent 教程：原生 Function Calling (Python)

最小版用「手写一行 JSON + 自己解析」的方式让 LLM 选工具。这在教学上直观，
但在真实项目里有两个痛点：**模型可能输出格式错乱的 JSON**、**一轮只能调一个工具**。

进阶版改用 **OpenAI 原生 Function Calling（tool calling）**：

```
        最小版                           进阶版 (本教程)
┌───────────────────────┐        ┌───────────────────────────────┐
│ LLM 输出一行 JSON 字符串│        │ LLM 返回结构化 tool_calls 对象  │
│ 我们 json.loads 解析    │  ==>   │ API 保证格式合法, 无需手写解析  │
│ 一轮只处理一个 action   │        │ 一轮可并行返回多个工具调用      │
└───────────────────────┘        └───────────────────────────────┘
```

**工具保持不变**（计算器 / 天气 / 时间），改动集中在：
- **工具声明**：额外提供 JSON Schema，让模型知道每个工具的参数结构
- **`run_agent`**：读取 `message.tool_calls`，按 `tool_call_id` 回填每个工具结果

依旧默认读取 `.env` 里的阿里云百炼配置；未配置时回退到离线 `MockLLM`。
""")

# ── 1. 工具定义（函数不变 + JSON Schema）─────────────────
md("""## 第 1 步：定义工具 (Tools)

工具函数本身和最小版**完全一样**。区别是：进阶版额外为每个工具写一份
**JSON Schema**，用来告诉模型「这个工具叫什么、有哪些参数、参数是什么类型」。
这份 schema 会通过 API 的 `tools` 参数传给模型。
""")

code('''
import json, datetime

# ---- 工具实现（与最小版一致）----
def calculator(expression: str) -> str:
    """计算一个数学表达式，例如 '3 * (4 + 5)'。"""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "错误：表达式包含非法字符"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"错误：{e}"

def get_weather(city: str) -> str:
    """查询某个城市的天气（本教程用固定数据模拟）。"""
    fake = {"北京": "晴，26℃", "上海": "多云，28℃", "深圳": "雷阵雨，30℃"}
    return fake.get(city, f"暂无 {city} 的天气数据")

def get_time() -> str:
    """返回当前日期时间。"""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ---- 名字 -> 函数 的分发表 ----
TOOL_FUNCS = {
    "calculator": calculator,
    "get_weather": get_weather,
    "get_time": get_time,
}

# ---- JSON Schema：描述给模型看的工具签名（OpenAI tools 格式）----
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算一个数学表达式并返回结果",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式，如 '(12+8)*3'"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询某个城市的当前天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如 '北京'"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "获取当前日期和时间，无需参数",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

print("已注册工具：", list(TOOL_FUNCS.keys()))
''')

# ── 2. LLM 大脑 ──────────────────────────────────────────
md("""## 第 2 步：LLM 大脑（支持 Function Calling）

我们定义统一接口 `chat(messages) -> message`，返回值是一个「消息对象」，带两个关键属性：
- `message.tool_calls`：模型想调用的工具列表（可能多个，也可能为空）
- `message.content`：模型的文字回答（当它不再调用工具时）

**System Prompt 大幅简化**：工具的名字、参数、用法已经通过 `tools` 参数以结构化方式告诉模型了，
不再需要在 prompt 里手写 JSON 格式约定。
""")

code('''
import os
from pathlib import Path
from types import SimpleNamespace

def load_dotenv(path):
    """极简 .env 加载器：把 KEY=VALUE 写入 os.environ（不覆盖已有变量）。"""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip(\'"\').strip("\'"))

load_dotenv(Path.cwd().parent / ".env")
load_dotenv(Path.cwd() / ".env")

# 进阶版的 system prompt 很短：工具信息已由 tools 参数结构化传入
SYSTEM_PROMPT = (
    "你是一个能使用工具的智能助手。"
    "当需要计算、查天气或看时间时，调用相应的工具；"
    "拿到工具结果后，用简洁自然的中文回答用户。"
)

class MockLLM:
    """离线假 LLM：返回与真实 API 同构的 message 对象（含 tool_calls）。"""
    def __init__(self):
        self._n = 0
    def create(self, messages, tools):
        import re
        # 若已经有工具结果(role=tool)，就收尾输出文字答案
        if any(m.get("role") == "tool" for m in messages):
            last = [m["content"] for m in messages if m.get("role") == "tool"][-1]
            return SimpleNamespace(tool_calls=None, content=f"根据工具结果：{last}")
        user = next(m["content"] for m in messages if m["role"] == "user")
        # 规则匹配决定调用哪个工具，构造一个 tool_call
        def mk(name, args):
            self._n += 1
            fn = SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False))
            tc = SimpleNamespace(id=f"call_{self._n}", type="function", function=fn)
            return SimpleNamespace(tool_calls=[tc], content=None)
        if any(k in user for k in ["天气", "气温"]):
            city = next((c for c in ["北京", "上海", "深圳"] if c in user), "北京")
            return mk("get_weather", {"city": city})
        if "时间" in user or "几点" in user:
            return mk("get_time", {})
        m = re.search(r"[0-9(][0-9+\\-*/(). ]*[0-9)]", user)
        if m:
            return mk("calculator", {"expression": m.group().strip()})
        return SimpleNamespace(tool_calls=None, content="我暂时无法回答这个问题。")

def make_real_chat(api_key, base_url, model, label):
    """构造真实 chat 函数（OpenAI 兼容 Function Calling）。"""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)
    def chat(messages, tools):
        resp = client.chat.completions.create(
            model=model, messages=messages, tools=tools, temperature=0)
        return resp.choices[0].message
    print(f"使用真实 LLM（{label}）：model={model}")
    return chat

# 按优先级选择大脑：百炼 > 通用 OpenAI 兼容 > MockLLM
if os.environ.get("BAILIAN_API_KEY"):
    chat = make_real_chat(
        api_key=os.environ["BAILIAN_API_KEY"],
        base_url=os.environ.get("BAILIAN_API_BASE",
                                "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        model=os.environ.get("BAILIAN_CHAT_MODEL", "qwen-plus"),
        label="阿里云百炼",
    )
elif os.environ.get("OPENAI_API_KEY"):
    chat = make_real_chat(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        label="OpenAI 兼容",
    )
else:
    chat = MockLLM().create
    print("未检测到 BAILIAN_API_KEY / OPENAI_API_KEY，使用内置 MockLLM（离线演示）")
''')

# ── 3. Agent 循环（优化版）───────────────────────────────
md("""## 第 3 步：Agent 主循环（优化版）

进阶版循环更贴近生产实践：

1. 带着 `tools` 调用模型
2. 若返回 `tool_calls`：**遍历每一个调用**（可能并行多个），执行对应函数，
   把结果以 `role="tool"` + `tool_call_id` 的形式追加回消息列表
3. 若没有 `tool_calls`：说明模型给出了最终答案，返回 `content`

关键区别：**不再手写 JSON 解析**，参数直接来自 `tool_call.function.arguments`；
**按 `tool_call_id` 一一对应**，天然支持一轮多工具。
""")

code('''
def call_tool(name, arguments_json):
    """执行单个工具：解析参数 -> 调用函数 -> 返回字符串结果。"""
    func = TOOL_FUNCS.get(name)
    if func is None:
        return f"未知工具: {name}"
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError:
        return f"参数解析失败: {arguments_json!r}"
    try:
        return str(func(**args))
    except Exception as e:
        return f"工具执行出错: {e}"

def run_agent(question, max_steps=5, verbose=True):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    for step in range(1, max_steps + 1):
        message = chat(messages, TOOL_SCHEMAS)          # 1. 带 tools 调用模型
        tool_calls = message.tool_calls

        if not tool_calls:                              # 3. 没有工具调用 -> 最终答案
            return message.content

        # 2. 把 assistant 的 tool_calls 消息原样追加回历史
        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls
            ],
        })

        # 遍历本轮所有工具调用（支持并行多工具），逐个执行并回填
        for tc in tool_calls:
            name = tc.function.name
            result = call_tool(name, tc.function.arguments)
            if verbose:
                print(f"[第{step}步] 调用 {name}({tc.function.arguments}) -> {result}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,        # 与上面的调用一一对应
                "content": result,
            })
    return "已达到最大步数，未能得到最终答案。"

print("run_agent 已就绪")
''')

# ── 4. 试运行 ────────────────────────────────────────────
md("""## 第 4 步：运行 Agent

前三个是单工具问题；**第四个问题一次性需要多个工具**，用来演示进阶版一轮内
处理多个 `tool_calls` 的能力（真实模型通常会分多轮，也可能并行返回）。
""")

code('''
questions = [
    "帮我算一下 (12 + 8) * 3",
    "北京今天天气怎么样？",
    "现在几点了？",
    "北京天气如何，另外帮我算一下 100 / 4 等于多少？",
]
for q in questions:
    print("=" * 55)
    print("用户提问:", q)
    answer = run_agent(q)
    print("最终回答:", answer)
''')

# ── 5. 小结 ──────────────────────────────────────────────
md("""## 小结：进阶版 vs 最小版

| 维度 | 最小版 | 进阶版（本教程） |
| --- | --- | --- |
| 工具选择方式 | LLM 输出一行 JSON 字符串，手动 `json.loads` | 原生 Function Calling，API 返回结构化 `tool_calls` |
| 格式可靠性 | 依赖模型「听话」，可能解析失败 | API 层面保证工具调用格式合法 |
| 多工具 | 一轮一个 action | 一轮可并行多个 `tool_calls` |
| 参数传递 | 单一 `input` 字符串 | JSON Schema 定义的结构化参数 |
| System Prompt | 需手写 JSON 格式约定 | 极简，工具信息由 `tools` 参数结构化传入 |
| 结果回填 | 笼统追加 `role=tool` | 按 `tool_call_id` 精确一一对应 |

### 继续进阶的方向
- **流式输出**：`stream=True` 边生成边显示
- **工具错误重试**：把报错回传给模型让它自我修正（本版已捕获异常并回填）
- **持久记忆**：把 `messages` 存入数据库实现多轮长期对话
- **自动注册**：用装饰器从函数签名自动生成 JSON Schema，免去手写
""")

# ── 组装并写盘 ───────────────────────────────────────────
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = os.path.join(os.path.dirname(__file__), "agentjinjie2.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)
print("已生成:", out, "共", len(cells), "个 cell")
