"""生成最小 Agent 教程 notebook。运行后产出 agent_minimal_tutorial.ipynb。"""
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
md("""# 最小可执行 Agent 教程 (Python)

本教程用最少的代码，从零实现一个 **ReAct 风格的工具调用 Agent**。

核心公式：**Agent = LLM(大脑) + Tools(工具) + Loop(循环)**

```
用户提问
   │
   ▼
┌──────────────────────────────────┐
│  循环 (最多 N 轮):                │
│    1. LLM 思考: 要调用哪个工具?   │
│    2. 执行工具, 得到结果          │
│    3. 把结果喂回 LLM              │
│    4. LLM 觉得够了 -> 输出答案     │
└──────────────────────────────────┘
   │
   ▼
最终回答
```

**特点**
- **默认接入阿里云百炼**：自动读取项目根目录 `.env` 里的 `BAILIAN_API_KEY` / `BAILIAN_API_BASE`（OpenAI 兼容接口），调用真实 Qwen 模型。
- **零依赖也能跑**：若未配置任何 Key，则回退到内置 `MockLLM`，无需联网即可体验完整 Agent 循环。

按顺序运行每个单元格即可。
""")

# ── 1. 工具定义 ──────────────────────────────────────────
md("""## 第 1 步：定义工具 (Tools)

工具就是普通的 Python 函数。Agent 通过调用它们来获取信息或执行动作。

每个工具需要：**名字** + **描述**（给 LLM 看）+ **实现**。这里定义三个工具：
计算器、查天气（模拟）、看时间。
""")

code('''
import json, re, datetime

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

def get_time(_: str = "") -> str:
    """返回当前日期时间。"""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# 工具注册表：名字 -> (函数, 描述)
TOOLS = {
    "calculator": (calculator, "计算数学表达式，参数是表达式字符串，如 '2+2'"),
    "get_weather": (get_weather, "查询城市天气，参数是城市名，如 '北京'"),
    "get_time":    (get_time,    "获取当前时间，无需参数"),
}

print("已注册工具：", list(TOOLS.keys()))
''')

# ── 2. LLM 大脑 ──────────────────────────────────────────
md("""## 第 2 步：LLM 大脑

Agent 需要一个 LLM 来决策。我们定义统一接口 `llm(messages) -> str`。

先加载项目根目录的 `.env`，再按优先级选择大脑：
1. **阿里云百炼**（`BAILIAN_API_KEY`）：OpenAI 兼容接口，调用真实 Qwen 模型。
2. **通用 OpenAI 兼容**（`OPENAI_API_KEY`）：兜底的其他服务。
3. **MockLLM**：都没配置时的离线规则模拟。

约定 LLM 每次只输出一行 JSON：
- 要调用工具：`{"action": "工具名", "input": "参数"}`
- 得到最终答案：`{"action": "finish", "input": "最终回答"}`
""")

code('''
import os
from pathlib import Path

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

# .env 在项目根目录（本 notebook 位于 agent/ 子目录）
load_dotenv(Path.cwd().parent / ".env")
load_dotenv(Path.cwd() / ".env")

SYSTEM_PROMPT = """你是一个能使用工具的 AI Agent。
可用工具：
- calculator: 计算数学表达式，参数是表达式字符串
- get_weather: 查询城市天气，参数是城市名
- get_time: 获取当前时间，无需参数

你必须只输出一行 JSON，不要有多余文字：
- 需要调用工具时：{"action": "工具名", "input": "参数"}
- 已经能回答时：  {"action": "finish", "input": "给用户的最终回答"}
每次只做一步。收到工具结果(observation)后再决定下一步。
"""

class MockLLM:
    """无需联网的假 LLM：用关键词规则模拟决策，仅用于教学演示。"""
    def __call__(self, messages):
        user = next(m["content"] for m in messages if m["role"] == "user")
        history = " ".join(m["content"] for m in messages if m["role"] != "system")

        # 已有工具结果 observation -> 收尾
        obs = [m["content"] for m in messages if m["role"] == "tool"]
        if obs:
            return json.dumps({"action": "finish", "input": f"根据工具结果：{obs[-1]}"},
                              ensure_ascii=False)
        # 首轮：按关键词选工具
        if any(k in user for k in ["天气", "气温"]):
            city = next((c for c in ["北京", "上海", "深圳"] if c in user), "北京")
            return json.dumps({"action": "get_weather", "input": city}, ensure_ascii=False)
        if "时间" in user or "几点" in user:
            return json.dumps({"action": "get_time", "input": ""}, ensure_ascii=False)
        m = re.search(r"[0-9(][0-9+\\-*/(). ]*[0-9)]", user)
        if m:
            return json.dumps({"action": "calculator", "input": m.group().strip()},
                              ensure_ascii=False)
        return json.dumps({"action": "finish", "input": "我暂时无法回答这个问题。"},
                          ensure_ascii=False)

def make_real_llm(api_key, base_url, model, label):
    """构造真实 LLM 调用函数（OpenAI 兼容接口）。"""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)
    def llm(messages):
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=0)
        return resp.choices[0].message.content
    print(f"使用真实 LLM（{label}）：model={model}")
    return llm

# 按优先级选择大脑：百炼 > 通用 OpenAI 兼容 > MockLLM
if os.environ.get("BAILIAN_API_KEY"):
    llm = make_real_llm(
        api_key=os.environ["BAILIAN_API_KEY"],
        base_url=os.environ.get("BAILIAN_API_BASE",
                                "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        model=os.environ.get("BAILIAN_CHAT_MODEL", "qwen-plus"),
        label="阿里云百炼",
    )
elif os.environ.get("OPENAI_API_KEY"):
    llm = make_real_llm(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        label="OpenAI 兼容",
    )
else:
    llm = MockLLM()
    print("未检测到 BAILIAN_API_KEY / OPENAI_API_KEY，使用内置 MockLLM（离线演示）")
''')

# ── 3. Agent 循环 ────────────────────────────────────────
md("""## 第 3 步：Agent 主循环

这是 Agent 的核心：**思考 -> 行动 -> 观察** 不断循环，直到 LLM 决定 `finish`。
""")

code('''
def run_agent(question, max_steps=5, verbose=True):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    for step in range(1, max_steps + 1):
        reply = llm(messages)                      # 1. LLM 思考
        if verbose:
            print(f"[第{step}步] LLM 输出: {reply}")
        try:
            decision = json.loads(reply)
        except json.JSONDecodeError:
            return reply                           # 不是 JSON，直接当作答案返回

        action = decision.get("action")
        tool_input = decision.get("input", "")

        if action == "finish":                     # 4. 结束
            return tool_input

        if action in TOOLS:                        # 2. 执行工具
            func = TOOLS[action][0]
            observation = func(tool_input)
            if verbose:
                print(f"        执行工具 {action}({tool_input!r}) -> {observation}")
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "tool", "content": observation})   # 3. 喂回结果
        else:
            messages.append({"role": "tool", "content": f"未知工具: {action}"})
    return "已达到最大步数，未能得到最终答案。"

print("run_agent 已就绪")
''')

# ── 4. 试运行 ────────────────────────────────────────────
md("""## 第 4 步：运行 Agent

分别测试三个问题，观察 Agent 如何自主选择工具、拿到结果、给出回答。
""")

code('''
for q in ["帮我算一下 (12 + 8) * 3", "北京今天天气怎么样？", "现在几点了？"]:
    print("=" * 50)
    print("用户提问:", q)
    answer = run_agent(q)
    print("最终回答:", answer)
''')

# ── 5. 小结 ──────────────────────────────────────────────
md("""## 小结与进阶

你已经实现了一个可运行的最小 Agent，包含三大要素：
- **Tools**：普通 Python 函数 + 描述
- **LLM**：决策大脑（Mock 或真实模型）
- **Loop**：思考-行动-观察循环

### 接入真实大模型（阿里云百炼）
本教程默认读取项目根目录 `.env` 中的百炼配置，无需额外操作：
```bash
BAILIAN_API_KEY=sk-xxxx                                        # 必填
BAILIAN_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1  # 默认已内置
BAILIAN_CHAT_MODEL=qwen-plus                                   # 可选，默认 qwen-plus
```
只要 `.env` 里有 `BAILIAN_API_KEY`，运行第 2 步就会自动使用真实 Qwen 模型；
若想换其他 OpenAI 兼容服务，改用 `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` 即可。

### 可以继续扩展的方向
- **加更多工具**：网页搜索、读写文件、调用数据库
- **记忆**：把多轮对话历史持久化
- **更强的解析**：用官方 function calling / tool calling 接口替代手写 JSON
- **错误重试**：工具报错时让 LLM 重新决策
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

out = os.path.join(os.path.dirname(__file__), "agent_minimal_tutorial.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)
print("已生成:", out, "共", len(cells), "个 cell")
