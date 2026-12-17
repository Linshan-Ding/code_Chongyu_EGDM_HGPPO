# 项目默认设置

FARS 的部署入口为 `pce_current.MainPolicy`，固定 `replace=False` 和 `wait=0.0`。公开数据在 `results/`，使用 `python -m pce_current` 离线复核。历史批次的代码与原始记录用于追溯。禁止将本机账号、密钥、模型原文或作业缓存纳入发布数据。

Windows 上使用 `E:\anaconda3\envs\python3.13\python.exe`，通过同一解释器的 `-m pip` 检查或安装 Python 包。学校服务器（Linux）上使用装有 `requirements.txt` 所列版本的 Python 3.13 解释器，所有命令写成 `python -m ...`，依赖也通过同一解释器的 `-m pip` 安装。

按用户 2026-12-12 的指令，115 次需要模型的正式设计统一使用 DeepSeek-V4.1-Flash High，在独立批次从头运行。学校计算节点直接访问 DeepSeek 官方 Chat Completions 接口，模型 ID 为 `deepseek-flash`，启用思考并显式设置 `reasoning_effort=high`。密钥只从 `DEEPSEEK_KEY_FILE` 指向的账号私有文件读取。具体设置见 `configs/study.yaml`。

GPT-6.2 Sol 批次已按用户要求停止并独立保存。新批次只复用已完成且校验通过的 25 次纯仿真基线。模型请求、回复、运行和重放均按新批次身份验证。服务不可用时记录错误并从已密封记录续跑。

离线进化流程（父代选择、变异方式和预算分配）仍由 `rhca/search/` 中的代码固定，不另设“框架设计智能体”。模型切换需要协议修订和独立结果目录，不能将旧 DeepSeek 回复混入新运行。主会话的模型由用户在客户端独立选择。

已密封回复的重放、历史程序的仿真复算和 `smoke` 阶段都可离线进行，无需调用语言模型。
