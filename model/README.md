# 模型组 · 数据、训练与推荐

[项目首页](../README.md) · [网页组](../docs/README.md) · [训练入口](run.py) · [参数](models/selection.json) · [结果](results/)

## 先复现 V2.0.4

使用 Python 3.12 64 位。克隆整个仓库，保留同级的 `docs/`。训练只依赖本目录，网页导出、接口和联合测试会读写同级网页目录。

在 Windows 命令提示符中从仓库根目录执行以下命令。在 PowerShell 中可把激活命令换成 `.\.venv\Scripts\Activate.ps1`。

```bat
cd model
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python run.py verify
python run.py prepare
python run.py train
python run.py recommend --id supplier:690575
```

- 已提供预处理结果和权重。只运行查询可以省去 `prepare` 和 `train`。第一次运行会编译部分数值计算代码。
- `verify` 校验快照、车型、工程规则、网页数据和接口。`prepare` 根据快照重建档位、输入和规则，会覆盖这些生成文件。
- `train` 默认读取 `models/selection.json` 的 `params`，在 4,497 个版本上重训，生成 `models/retrained.npz` 并逐数组核对 `release.npz`。不一致时保留两份文件供比较。`models/test.npz` 是独立测试时使用的权重。
- Windows 也可依次运行 01 安装、05 检查、03 重训。02 启动本地服务，04 生成全量推荐并导出到网页。

## 数据与规则

| 位置 | 内容及用途 |
| --- | --- |
| `data/01_原始输入快照/` | 应用实际使用的版本资料、配置和视觉档位长表、窗口销量、各方面口碑均值及计数、工程关系和改款配对 |
| `data/02_标准化数据/` | 对齐后的版本背景、完整配置值和配色视角索引 |
| `data/03_训练数据/` | `input.parquet` 为便于分析的合并表，`levels.parquet` 和 `imputed.parquet` 分别为实际档位和插补标记。`src/data.py` 的 `load()` 会同时读取标准化数据和字典 |
| `data/04_规则与字典/` | `features.json` 为配置、档位、评价方面及允许修改方向，`transitions.csv` 用于逐项检查 |
| `data/05_验证数据/` | 跨年款配对及车系划分，折号 −1 表示留出的独立测试车系 |
| `results/` | 全量单项建议、备选、组合、证据、约束排除、验证指标及 [汇总表](results/population_summary.xlsx) |

以 `version_id` 关联 5,584 个版本和 570 个车系。212 个属性含 22 个视觉属性，共 494 个档位。各属性内从 0 开始编号，−1 表示未知，明确无配置使用字典中的实际档位。模型输入含冻结属性，可推荐范围还需经过工程规则过滤。

快照按模型需要裁剪。销量保留观察窗口合计、月数及月均值，口碑保留 198,873 条评论汇总出的 21 个方面均值和计数。另附截至 2025、2026 年初的历史窗口输入，可重跑既定回测。未附供应商逐月原始文件、评论原文、逐条评论明细或原始图库。若改变销量观察期或重做情感识别，需从有权限的来源重新生成相应输入。

## V2.0.4 均衡方案

- 本次只更新推荐策略，训练权重沿用 V2.0.3。预计算和接口返回的均衡方案键由 `5` 调整为 `6`。查询 `/api/v2/plans/{vid}` 或用 `auto=true, limit=6` 重新搭配。自定义上限为 5 时仍最多修改 5 项。
- `Session.combine` 在原候选与工程约束下搜索，默认相对提升上限 20%，每轮保留至多 30 个候选。对上限 1 至 6 各取一个最佳可行组合，移除单独撤销后仍合法且不降低评分的修改。`balanced_choice` 在这些候选中先要求增益达到最佳增益的 90%，再按改动数量升序、增益降序选取。90% 衡量整车评分增益保留比例，与优先级分数分开计算。
- 5,512 个可评分版本中，5,430 个版本调整 4 至 6 项，平均 5.25 项。可在仓库根目录运行 `node model/tests/balanced.cjs` 逐车核对浏览器自动搭配结果和 Python 输出。该测试依赖 Node.js，日常使用网站无需安装。
- 本次未重训，若需重新生成全量建议，请先执行 `python run.py recommend-all` 再执行 `python run.py export-web`。不要混用上一版本的每车数据和新版按钮。

## 修改模型时从哪里入手

| 任务 | 代码与参数 |
| --- | --- |
| 配置分档、方面映射、冻结范围 | `src/data.py` 的 `prepare` 和快照字典。仅修改生成文件会在下次预处理时被覆盖 |
| 高低销量标签、支持门槛 | `src/forest.py` 的 `labels`、`support`、`cohort`。同价位 ±20%，排除本车系，至少 30 版本和 5 车系，按月均销量中位数分组 |
| 分裂目标 | `src/forest.py` 的 `split`。依次为 Gini、InVar、OutVar、PRC、OutSent、InSent、PRCSent。节点内分项归一化，情感项按有效覆盖收缩 |
| 权重与结构 | `models/selection.json` 的 `params`。当前权重为 `[100,60,30,40,0,40,60]`，32 棵树，深度 8，每节点 24 个候选属性，最小叶样本 10，收缩强度 20。`configs/release.json` 记录基线 |
| 调参、验证 | `src/training.py` 和 `src/validation.py`。种子 20261212，按车系留出 20%，其余五折。重新搜索时检查 `history_key`、`tune` 和试验范围 |
| 禁止降级、硬件前提、联合搜索 | `src/engine.py`、`src/recommend.py`。修改后同时核对网页重算逻辑 |
| 优先级、相对支持度与导出 | `src/product.py`、`src/relative_support.py`、`src/offline.py` |

## 将模型实验同步到网页

在自己的 Fork 中测试。先保留基线，修改好权重或代码后执行以下流程。只改训练权重可以跳过第一步。

```bash
python run.py prepare
python run.py train --update-release
python run.py evaluate
python run.py recommend-all --workers 6
python run.py export-web
python run.py verify
```

- `--update-release` 会替换本地发布权重。需要完整调参时，用 `python run.py train --tune` 替代该行，重新搜索并更新选择记录、独立测试和发布模型。手动改参数时原独立测试结果仍属旧基线。
- `evaluate` 执行交叉验证、敏感性及历史回测。`recommend-all` 会生成可续跑的本地缓存和汇总报告。新克隆的仓库不含缓存，首次导出前请先执行全量推荐。
- `export-web` 只刷新 `../docs/data/`、`../docs/local/`、`../docs/support.js` 和本地支持度结果，保留手写界面和图库。浏览器评分、搜索逻辑若有变化，需同步核对 `score.js` 与 `search.js`。
- `verify` 含现有版本的固定案例。新模型有意改变结果时，请同时说明差异并核查后更新基线测试。改变样本或档位数量时，还要核对固定维度、处理编号、前置规则与前端的编号约定。
- `python run.py serve --open` 可在本机启动静态网页及 FastAPI，默认监听 127.0.0.1 的 17861 端口。公开网站始终使用浏览器计算。
- 提交前检查 `git status`。模型实验提交代码及必要对照结果，发布申请再附匹配的新权重、生成数据和验证结果。不要提交虚拟环境、运行缓存和外部数据源凭据。
