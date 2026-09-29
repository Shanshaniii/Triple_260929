# 企业三元组生产线

本仓库保存 2026-09-29 十家公司基线的**代码开发版本**。当前分支从私有仓库 main 的骨架和交接快照中 35 个文件建立；它仍是旧实现种子，七模块新功能尚未完成。旧 v0928_A_sample_r2 只用于回放与反例，不能作为新基线。

## 开发与验证

- Python 3.10+；依赖见 requirements.txt，可选 L2 依赖见 requirements-l2.txt。
- 旧代码使用方式见 README_执行说明.md，其中功能与示例输出均须在新合同下重新验证。
- 旧测试命令：python -m unittest discover -s tests -p test_*.py -v。旧测试通过只证明种子未破坏，不代表新功能验收。
- 配置只提交 configs/llm_endpoint.example.yaml 和 .env.example；真实端点、新闻、模型、运行日志及全量结果均留在本地。

## 本轮治理

逻辑合同、脱敏 fixture 和各模块所有权将放在 contracts/ 与 docs/。开发者在独立分支/工作区修改独占文件；共享入口 run_pipeline.py、refine_output.py 由总控串行集成。正式谓词、concept、技术域和身份 KB 须有人工决议、版本与正反例。accepted 且谓词已审定的事实才能成为 KGE 正例；待审关系留在 review。

数据代次必须记录父代码提交、输入 SHA256、KB 版本、模型/提示词版本、输出目录和受影响重处理范围。禁止把旧 r2 图节点 ID 或旧 s5_out_v3 词表拼入新代次。
