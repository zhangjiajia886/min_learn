# min_learn

最小可执行 Agent 教程（Python + Jupyter Notebook）。从零实现 ReAct 风格的工具调用 Agent，默认接入阿里云百炼（OpenAI 兼容接口）。

## 目录结构

```
.
├── agent/
│   ├── agent_minimal_tutorial.ipynb   # 最小版：手写 JSON 的工具调用循环
│   ├── agentjinjie1.ipynb             # 进阶版：原生 Function Calling
│   ├── _build_notebook.py             # 生成最小版 notebook 的脚本
│   └── _build_notebook_jinjie1.py     # 生成进阶版 notebook 的脚本
├── restart_jupyter.sh                 # 一键重启 JupyterLab
├── .env.example                       # 环境变量模板（复制为 .env 后填真实值）
└── .gitignore
```

## 快速开始

1. 安装依赖：

   ```bash
   pip install jupyterlab openai requests
   ```

2. 配置密钥：复制 `.env.example` 为 `.env`，填入你的百炼 `BAILIAN_API_KEY`。

3. 启动 JupyterLab：

   ```bash
   ./restart_jupyter.sh
   ```

4. 在浏览器中打开 `agent/` 目录下的 notebook，从上到下依次运行。

## 说明

- 两个 notebook 都会自动读取根目录 `.env` 中的百炼配置；未配置时回退到内置的离线 `MockLLM`，无需联网也能体验完整 Agent 循环。
- `.env` 已在 `.gitignore` 中排除，不会被提交。
