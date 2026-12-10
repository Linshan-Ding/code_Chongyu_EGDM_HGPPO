# 项目默认设置

Windows 上使用 `E:\anaconda3\envs\python3.13\python.exe`，通过同一解释器的 `-m pip` 检查或安装 Python 包。学校服务器（Linux）上使用装有 `requirements.txt` 所列版本的 Python 3.13 解释器，所有命令写成 `python -m ...`，依赖也通过同一解释器的 `-m pip` 安装。

所有研究角色的大模型请求统一使用 DeepSeek 官方 API 的 DeepSeek-V4.1-Flash，包括 PCE 的诊断与设计，以及各对比方法的生成、反思和分析。Chat Completions 请求使用 `deepseek-flash`、`thinking.type=enabled` 和 `reasoning_effort=max`，流式接收。设定写在 `configs/study.yaml` 的 `llm` 一节。补充分析 `pce-high-effort` 是唯一使用 `reasoning_effort=high` 的方法。

密钥只从环境变量 `DEEPSEEK_KEY_FILE` 指向的本地文件读取，不写入仓库、环境文件或对话。云端不可用时报告实际错误，不改用其它模型。

自第二版（v2）起取消“框架设计智能体”角色，研究不调用 Codex 或 GPT 模型。离线进化流程（父代选择、变异方式和预算分配）由 `rhca/search/` 中的代码固定，并在协议锁定时登记，见 `docs/protocol.md`。主会话的模型由用户在客户端独立选择。

已密封回复的重放、历史程序的仿真复算和 `smoke` 阶段都可离线进行，无需调用语言模型。
