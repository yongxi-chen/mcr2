# zentropy_project 上传落位说明

本目录用于接收论文一/论文二完整项目文件（代码 + 结果），供只读审计使用。
请保持原项目相对结构上传到本目录下，不要散落到仓库根目录（根目录是上游 MCR2 代码，勿覆盖）。

建议结构（与原 `zentropy_project/` 对应）：

```
zentropy_project/
  shared/            # coding_rate.py, generate_data.py, metrics.py ...
  paper1/            # extract_features.py, run_baselines.py, high_dim_go_no_go.py ...
  paper2/            # hierarchical_model.py, hybrid_root_model.py, direct_q_diagnostic.py ...
  results/
    paper1/          # *.json / *.md 结果
    paper2/          # *.json / *.md 结果
  data_manifest.json
  requirements*.txt / environment*.yml（依赖锁定，如有）
```

请上传：
- 全部 .py 源代码（含此前未交脚本：multiseed / sample-size / k-selection / symmetric 负对照等，如有）
- results/ 下的 JSON / MD 结果文件
- data_manifest.json、依赖锁定文件、README（如有）

请不要上传（体积大或与审计无关，且会受单文件/仓库限制）：
- data/**/*.npz 二进制数据（结构与形状以 data_manifest.json 记录即可；如个别小文件确有必要，先说明）
- __pycache__/、.git/、.DS_Store、检查点、虚拟环境
- 任何凭据/密钥文件（.env、token 等）

审计约定不变：文件到了分支上仍按只读审计处理，不改原代码、不跑新实验，
结论增补进 research/ 下的审计文档。
