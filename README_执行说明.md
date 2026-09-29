# 多行业三元组抽取 · 独立代码包

本目录包含抽取、归一化、实体消歧候选、concept 赋值、严格复核、图输出及图嵌入数据导出的全部**代码与规则配置**。输入新闻可以位于任意路径；模型由本目录的 `configs/llm_endpoint.yaml` 指向运行中的 Ollama 或兼容接口。运行时不读取旧代码目录。建议 Python 3.10 或更新版本。

## 安装和输入

- 核心依赖：`pip install -r requirements.txt`。CSV 可直接读；Excel 使用 `openpyxl`。
- 阶段 3 L2 向量候选为可选能力：`pip install -r requirements-l2.txt`，并指定可用的本地编码器权重路径或模型名称。权重属于运行资源，不在本代码包内。
- 配置 `configs/llm_endpoint.yaml` 的 `base_url` 与 `model`；不要把密钥写进代码。
- 输入可以是单个 CSV/XLSX，或按公司命名的 CSV/XLSX 目录。必需列：`行业、公司名称、新闻日期、新闻标题、新闻正文`；`新闻链接`可选。

## 唯一推荐入口

```bash
# 只预处理，先看正文去重和各公司篇数
python run_pipeline.py --input /path/to/news_dir --output-root /path/to/trial --prepare-only

# 一家公司，先跑 3 篇唯一正文
python run_pipeline.py --input /path/to/news_dir --company 东软载波 \
  --limit-articles 3 --output-root /path/to/trial_3

# 十家公司输入目录经小试跑后，全篇运行
python run_pipeline.py --input /path/to/ten_company_dir \
  --output-root /path/to/ten_company_full

# 可选：开启 L2 向量候选与 L3 上下文建议；L3 不自动合并
python run_pipeline.py --input /path/to/news_dir --company 东软载波 \
  --encoder-model /path/to/encoder_weights --judge-disambiguation \
  --output-root /path/to/stage3_trial
```

每个新的代码版本、输入文件或试跑篇数必须使用**新的输出目录**。入口会记录代码、配置、输入 SHA256；若已有输出目录与当前版本不一致，就拒绝混合断点续跑。

调规则时可以只重处理已有的原始抽取，不再次调用模型：

```bash
python reprocess_existing.py --raw-dir /path/to/old_run/companies/东软载波 \
  --csv /path/to/old_run/prepared/东软载波.csv \
  --output-dir /path/to/reprocessed/东软载波
```

## 处理顺序与文件

1. `prepare_input.py` 在 Excel/CSV 读取后立刻按**公司 + 正文指纹**去重；`prepared/*.csv` 仅含唯一文章，`input_manifest.jsonl` 保留全部原始行及重复映射。不同正文版本保留，空正文单列记录。
2. `extract_batch.py` 按句切分长文并在整篇成功后一次提交；保存 `model_outputs.jsonl`、实体、边、未通过导出规则的原始边及断点。没有事实的文章可输出 0 边。
3. `normalize_pred.py` 输出 38 个中文细谓词中的规范值、8+1 上层类、原文关系表达及旧 35 桶兼容字段。无法回源或有语境歧义时标记待复核，不为提高覆盖率强行映射。
4. `refine_output.py` 对证据、端点、类型、数值和文章来源逐项核查；输出 `validated/entities.jsonl`、`edges.jsonl`、`review_*.jsonl`、`noise_*.jsonl`、`concept_audit.json`。只有跨来源同正文、同篇重复事实、自环等可证明冗余进入纯噪音文件。
5. `company_aliases.py` 用显式配置合并本公司简称；`disambiguation.py` 实现 L1 词法标准化、可选 L2 向量近邻候选和可选 L3 上下文复判。类型与企业作用域是硬约束；语义候选不自动合并。第三方 `corp_id=null`，ID 含观察企业作用域，避免跨企业同名自动合并；跨企业通过 concept 标签对齐。
6. `build_global_graph.py` 输出完整节点、边、mention 与文本描述；`export_kge.py` 输出含孤立节点的实体词表、关系词表、训练三元组与全部证据归属。图边保留新闻、来源、时间、段落、原词、细谓词、上层类、旧桶、数值及证据。
7. `strict_audit.py` 与 `review_quality.py` 分别检查结构回源、待复核项、纯噪音删除合法性、concept 污染和图字段完备性。`REVIEW_REQUIRED` 表示仍有待判断记录，不表示固定的语义准确率未达标。

## Concept 的跨行业配置

`configs/concept_dict.json` 的 `shared` 放跨行业通用概念，`industries` 按输入的行业名扩充专属概念。每个概念必须显式列出别名、适用实体类型和可选上层标签；只做**精确别名 + 类型 + 行业**匹配。未命中时 `concept_label` 留空，绝不回退为实体名或用关键词、频率、向量相似度猜标签。`type=概念` 与 `concept_label` 是不同字段。数智化归类属于后续阶段，不在抽取端伪造。

`configs/company_aliases.json` 只写有来源依据的本公司简称；未列入的名称不靠子串推断。子公司仍由 `company_affiliates.json` 显式配置并保留独立节点。

## 验证与运行边界

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python -m compileall -q .
```

本代码包只把**可证伪的结构错误**作为自动阻断条件。新闻可能本来没有有效事实；不设三元组数量或语义准确率的统一阈值。试跑后逐项检查 `quality_inspection.json` 的纯噪音原因、概念标签的原词和类型分布、待复核边的证据，按数据决定下一次规则修订。

2026-09-28 最后一次小样本运行之后，新增了公司简称与第三方 ID 作用域修复。按项目负责人的分工要求，**此后的代码未由本任务执行测试或试跑**；独立执行 Agent 应先按《后续执行与交接清单.md》完成验证。
