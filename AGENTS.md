# 项目默认设置

Windows 上使用 `E:\anaconda3\envs\python3.13\python.exe`，通过同一解释器的 `-m pip` 检查或安装 Python 包。

框架设计智能体负责设计或重写离线进化流程，包括父代选择、变异方式和预算分配。调用此角色时，通过已登录 ChatGPT 的 Codex 会话将任务委派给独立子智能体，显式指定模型 `gpt-6.2-sol` 和推理强度 `max`，使用 ChatGPT 套餐的 Codex 额度。若该模型或额度不可用，报告实际状态并暂停该角色。主会话的模型由用户在客户端独立选择。

其他研究角色（包括诊断和调度程序生成）的新推理默认使用 DeepSeek 官方 API 的 DeepSeek-V4.1-Flash High。Chat Completions 请求使用 `deepseek-flash`、`thinking.type=enabled` 和 `reasoning_effort=high`。密钥从用户提供的本地 DeepSeek 文件读取，也可用 `DEEPSEEK_KEY_FILE` 指定。云端不可用时报告实际错误。历史程序的仿真复算可离线进行，无需调用语言模型。
