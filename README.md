# Generalist Gaming Agent - Kaggle

https://www.kaggle.com/competitions/generalist-gaming-agent/code

基于双脑架构（Fast Actor + Thinking Coach）+ 程序提交窗口（Commit Window）+ 游戏区域裁剪/坐标网格的离线 Agent 框架骨架。完整实现计划见 [docs/PLAN.md](docs/PLAN.md)。

## 快速开始

```bash
uv sync
uv run pytest -q
uv run gaa-kaggle-liznal --mock --games 2 --seconds 5
```

## 目录结构

- `docs/PLAN.md`：架构设计、分阶段计划与时间预算
- `src/gaa_kaggle_liznal/protocol.py`：官方 `gga.protocol` 兼容层（所有 `VERIFY` 项集中在此）
- `src/gaa_kaggle_liznal/perception/`：游戏画布裁剪、坐标网格、坐标映射
- `src/gaa_kaggle_liznal/control/`：动作程序、提交窗口、动作下发、兜底策略、监督控制
- `src/gaa_kaggle_liznal/brain/`：FastActor、ThinkingCoach、提示词、容错解析、记忆与 VLM 客户端
- `src/gaa_kaggle_liznal/serving/vllm_server.py`：Kaggle 离线 vLLM 服务启动辅助
- `src/gaa_kaggle_liznal/sim/mock_env.py`：20 FPS 合成实时环境，用于本地联调与延迟验证
- `kaggle/agent.py`：Kaggle Notebook 提交入口
