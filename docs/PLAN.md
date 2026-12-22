# 实现计划：双脑 + 提交窗口 + 裁剪/网格

> 目标：先复刻榜单主流配置（公榜 ~0.36–0.39 档），在此基础上把精力投入
> **控制回路稳定性** 与 **本地泛化评测**，因为私榜 16 个游戏全部不可见。

## 1. 架构

```mermaid
flowchart LR
    H["GGA harness<br/>20 FPS, step() 每 ~200ms"] -->|obs| S["Agent.step()<br/>非阻塞, 目标 < 20ms"]
    S -->|最新帧| A["FastActor 线程<br/>VLM 短回复 → 动作程序"]
    S -->|关键帧| C["ThinkingCoach 线程<br/>每 ~4s, 有状态对话"]
    C -->|策略/规则/教训| M["GameMemory<br/>CrossGameMemory"]
    M --> A
    A -->|Program| W["CommitWindow<br/>≤1.5s 锁定 + 抢占时释放按键"]
    F["Fallback / Supervisor<br/>启动程序, 卡死探索"] --> W
    W --> E["ActionEmitter<br/>sequence 或逐步降级"]
    E -->|Action| H
```

| 模块 | 文件 | 职责 |
|---|---|---|
| 协议适配 | `protocol.py` | **所有** harness 假设集中于此（标记 `VERIFY`） |
| 配置 | `config.py` | 全部可调参数，支持环境变量覆盖 |
| 感知 | `perception/crop.py` `grid.py` `view.py` | 纯色背景裁剪（单局内只扩不缩）、坐标网格、模型坐标→视口坐标 |
| 快脑 | `brain/actor.py` | 最新帧邮箱 → VLM → JSON 动作程序 |
| 慢脑 | `brain/coach.py` | 周期分析关键帧，输出 genre/goal/strategy/avoid/lesson |
| 解析 | `brain/parsing.py` | 容错 JSON 提取；op → 原语；cell/0-1000 坐标解析 |
| 控制 | `control/program.py` `commit.py` `emitter.py` | 程序裁剪+自动释放键；提交窗口；sequence 下发 |
| 兜底 | `control/fallback.py` `supervisor.py` | 解析 controls 文本得到合法按键；无回复/画面静止时探索 |
| 服务 | `serving/vllm_server.py` | 离线启动 vLLM（prefix caching） |
| 模拟 | `sim/` | 合成游戏 + 实时循环，测 step 延迟与端到端行为 |

### 时间预算
- harness 决策间隔 ~200ms → `step()` 只做：解码、裁剪更新、投递帧、取回程序、提交窗口判断。
- VLM 调用全部在后台线程；actor 与 coach 共用同一个 vLLM 服务（不同 max_tokens）。
- prompt 结构固定为 `system → 本局 brief/controls（稳定前缀）→ 动态内容 → 图像`，最大化 prefix cache 命中。

## 2. 分阶段计划

### P0 接入官方环境（第 1 周）
- [ ] 下载官方 starter notebook 与 `gga/protocol.py`，逐项核对 `protocol.py` 中所有 `VERIFY`：
  `Action` 构造、`sequence` 参数格式、按键命名、`drag/scroll` 参数、`skip` 语义、
  `obs.info` 字段名、新游戏检测信号、`step(obs, tools)` 签名、启动时间窗口。
- [ ] 选模型并离线打包（候选：Qwen3-VL-30B-A3B-Instruct / Qwen3-VL-8B；看 TTFT 与输出质量）。
- [ ] 用 `GAA_MOCK_VLM=1` 先提交一次，确认链路通（预期分数≈兜底策略水平）。
- **验收**：提交成功、无超时、日志中 step p99 < 30ms。

### P1 主流配置跑通（第 2 周）
- [ ] 接入真实 VLM，调 actor prompt / max_tokens / 图像尺寸，目标 actor 往返 < 0.6s。
- [ ] 调提交窗口（1.0/1.5/2.0s）与 `max_program_s`。
- [ ] 开启 coach，观察策略文本是否稳定、是否与 actor 打架。
- **验收**：公榜进入 0.36+；4 个样例游戏每个都有非零分（**不写 game_id 专用解法**）。

### P2 稳定性与监督控制（第 3–4 周）
- [ ] Supervisor 扩展：延迟尖刺降级（缩小图像/跳过 coach）、误重开检测、UI 闪烁误触发过滤。
- [ ] 分数/死亡信号：OCR 分数区域、画面突变检测，作为 coach 的 progress 输入。
- [ ] trace 回放工具：从 `GAA_TRACE` JSONL 复盘每局的程序序列与延迟。

### P3 泛化评测与差异化（第 4 周起）
- [ ] 本地评测集：收集 30–50 个开源 HTML5 游戏，覆盖 10 个类别，配 do-nothing / 人类基线，
      用 Playwright 实现与 harness 同接口的本地 runner。
- [ ] 差异化方向（按优先级）：局内 bandit 选宏动作 → VLM 生成策略代码 → 跨游戏经验库。

## 3. 本地开发

```bash
uv sync                       # 安装依赖
uv run pytest -q              # 单元 + 端到端模拟测试
uv run gaa-kaggle-liznal --mock --games 2 --seconds 5   # 合成游戏实时模拟
```

## 4. 风险
| 风险 | 缓解 |
|---|---|
| 协议细节与重建版本不符 | 全部集中在 `protocol.py`，P0 第一件事核对 |
| VLM 延迟过高导致动作陈旧 | `max_staleness_s` 丢弃陈旧计划；程序短；降级策略 |
| 被公榜样例分数误导 | 本地评测集 + 只看 12 个隐藏游戏的增量 |
| 抢占导致按键卡住 | 抢占时按旧程序时间轴计算仍按下的键并先释放 |
