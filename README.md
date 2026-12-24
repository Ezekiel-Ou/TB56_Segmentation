# TopBrain 2026 TB56 · E0–E3 分割实验

基线使用 nnU-Net v2 的 3D fullres 网络，联合训练 CTA 和 MRA，每次推理输入一份扫描。损失为 Dice + Cross-Entropy，训练与推理均关闭镜像翻转，以保留解剖左右关系。

## 消融实验设计

| 实验 | 算法 | 对照 |
| --- | --- | --- |
| E0 | nnU-Net v2.6.2 3D fullres，Dice + CE | 基线 |
| E1 | E0 + 稀有类别定向 patch 采样 | 与 E0 在相同折、训练预算、种子和网络计划下比较 |
| E2 | E0 + 类级 soft-clDice 损失 | 与 E0 在相同折、训练预算、种子和采样策略下比较 |
| E3 | 同一模型的置信度和物理体积引导的连通域过滤 | 与该模型后处理前的预测比较 |

E1 的稀有类别根据训练折统计获得，包含每种模态中出现比例不超过 50% 的类别，以及真值中位体积最小的四分之一类别。每个训练 patch 有 20% 概率从一个稀有类别的可用病例和前景坐标采样，其余沿用 nnU-Net 原有采样。验证加载器保持标准行为。

E2 保留基线所有深监督损失，在网络最高分辨率的输出上附加权重为 0.1 的 soft-clDice。候选类别取两种模态的小体积类别并集，只对当前 patch 中出现的候选类别计算。每个样本最多选两类，使用 5 轮 soft skeleton，真值边界框外扩 8 个体素以控制额外显存。膨胀、腐蚀和骨架计算可反向传播。 [Shit 等，clDice，CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html)

E3 使用 26 连通域，每个类别保留最大连通域。对其他连通域，只有其体积小于该模态训练折类别中位体积的 1%（限制在 0.5–5 mm³ 内），且平均 top-1 softmax 置信度低于 0.60 时才清除至背景。预测时逐通道重采样，累计最大值与 log-sum-exp，在原始空间得到类别掩膜和置信度，减少同时保存全部概率通道的内存开销。E3 不重新训练模型。

## 官方数据

TopBrain Challenge Organizers 发布的公开数据包含 25 对 CTA/MRA 和 56 个血管前景类别。数据包和解压目录均存放在 `data/` 下，源目录保留官方组织方式。 [TopBrain Challenge Data Release，Zenodo 25041249](https://zenodo.org/records/25041249)

| 路径 | 内容 |
| --- | --- |
| `imagesTr_topbrain/topcow_{ct\|mr}_{id}_0000.nii.gz` | 单扫描 3D NIfTI，signed int16，LPS+ |
| `labelsTr_TB56/topcow_{ct\|mr}_{id}.nii.gz` | 与对应影像同物理空间的整数分割掩膜 |
| `labelmap/labels_topbrain_v2_TB56.json` | 官方类别名称和 ID |
| `stenosis/topcow_{ct\|mr}_{id}.json` | 狭窄赛道随附标注，原样保留 |

背景为 0，1–36 适用于 CTA 和 MRA，37–48 仅适用于 CTA，49–56 仅适用于 MRA。数据检查会拒绝模态不适用的标签。推理也会在取 argmax 前排除这些标签。使用数据时按 Zenodo 记录及发布包的 `License.txt` 署名。

影像的 int16 指 NIfTI 磁盘存储类型。读取时应用 NIfTI 的缩放系数和截距，归一化使用解码后的实际强度。

## 环境与运行 E0

在训练主机上使用 Python 3.11 或 3.12，先安装与 CUDA 匹配的 PyTorch，再安装项目依赖。下载脚本同时支持使用已有的完整 ZIP 和续传先前的部分下载。校验通过后才会解压。

```bash
python -m venv .venv
source .venv/bin/activate
# 在 CUDA 训练主机上先安装对应的 PyTorch
python -m pip install -r requirements.txt

# 仅在尚未解压数据时下载
test -d data/TopBrain_Data_Release_TB56_Stenosis_121026 || python fetch_tb56.py
python prepare_tb56.py audit
python prepare_tb56.py prepare --fold 0
python baseline.py preprocess
python baseline.py train --device cuda
python baseline.py predict-fold --device cuda
python baseline.py score-fold
```

- `data/manifest.json` 保存病例、几何、各类体素数以及固定种子生成的五折。每折 40 个训练扫描、10 个验证扫描，同一患者两种模态始终在同一侧。
- 每折的 CTA 裁剪和标准化参数由该折的训练 CTA 估计。MRA 在单病例内估计强度参数。nnU-Net 仅用该折的训练病例规划网络和 spacing，然后对该折训练与验证扫描应用同一套变换。分割掩膜用最近邻重采样。
- `runs/e0-fold0/` 保存 fold 0 的数据、计划、模型与折外预测。用 `prepare --fold 1` 准备 fold 1。对后续命令加全局参数 `--run runs/e0-fold1` 来指定该折。
- 正式训练默认用 1000 epochs，也可用 `train --epochs N` 设定预算。恢复训练时用相同的 epochs 和 seed，再加 `--resume`。恢复 checkpoint 不保证随机增强序列逐步完全一致。
- 已完成较短预算的训练，可以将 `--extend-from` 指向原运行目录，并用新的 `--run` 目录续训到更大的总轮数。新目录复用原预处理数据，保留原模型和预测结果。续训恢复 `checkpoint_final.pth` 的模型、优化器和训练历史，学习率从 `--extension-lr`（默认 `0.001`）开始在剩余轮数上按多项式衰减；新 `checkpoint_best.pth` 按追加轮次中的验证 EMA pseudo Dice 选取。续训中断后，重复同一命令并加 `--resume`。
- 短跑用 `train --smoke-steps 100 --device cuda`，耗时和显存用于估算预算。短跑 checkpoint 写入独立的 `smoke_results`。小样本的 CPU 链路检查可用 `--device cpu --workers 0 --smoke-steps 2`。
- `predict-fold` 默认保存 NIfTI 掩膜和原空间的 top-1 置信度 MHA。若只需要标签图，可加 `--skip-confidence`，E3 需要置信度。
- `score-fold` 输出本地病例均值 Dice、CTA/MRA 汇总、逐类指标和拓扑指标。指标计算纳入预测或真值出现的前景类别，`--dice-only` 可跳过耗时的拓扑计算。

### 运行 E1、E2 和 E3

在同一个 `runs/e0-fold0` 下共享 E0 已完成的预处理。通过全局参数 `--experiment` 选择训练器，各实验使用独立的 checkpoint 和预测目录。

```bash
# E1
python baseline.py --experiment e1 train --epochs 1000 --device cuda
python baseline.py --experiment e1 predict-fold --device cuda
python baseline.py --experiment e1 score-fold

# 可选：E1 已完成 300 epochs，继续到总计 1000 epochs，独立保存
python baseline.py --run runs/e1-fold0-1000 --experiment e1 train \
  --epochs 1000 --extend-from runs/e0-fold0 --extension-lr 0.001 --device cuda
python baseline.py --run runs/e1-fold0-1000 --experiment e1 predict-fold --device cuda
python baseline.py --run runs/e1-fold0-1000 --experiment e1 score-fold

# E2
python baseline.py --experiment e2 train --epochs 1000 --device cuda
python baseline.py --experiment e2 predict-fold --device cuda
python baseline.py --experiment e2 score-fold

# E3 示例取 E1 的 checkpoint 进行后处理，也可选择 e0 或 e2
python baseline.py --experiment e1 postprocess-fold
python baseline.py score-fold --predictions runs/e0-fold0/predictions_e3_from_e1

# 课堂消融图与原始统计数据
python plot_results.py compare \
  --report E0=runs/e0-fold0/predictions \
  --report E1=runs/e0-fold0/predictions_e1 \
  --report E2=runs/e0-fold0/predictions_e2 \
  --report E3=runs/e0-fold0/predictions_e3_from_e1 \
  --output runs/presentation/comparison/fold0
```

如需调整训练预算，E0、E1、E2 统一使用相同的 `--epochs`。建议先分别运行 `train --smoke-steps 100 --device cuda` 测试显存和耗时。脚本会为短跑保存独立的模型，`predict-fold --results smoke_results` 和 `score-fold --results smoke_results` 可用于短跑推理与评估。E3 短跑使用 `postprocess-fold --results smoke_results`，随后指定 `smoke_predictions_e3_from_e1` 目录进行评分。

若 E2 的额外拓扑计算导致显存不足，可创建新的 fold 运行目录，用 `preprocess --gpu-memory-target 6` 重新规划较小的网络输入 patch，并使用该网络计划重新训练 E0、E1、E2。此参数是规划估计值，具体显存需要短跑实测。

E3 可通过 `--confidence-threshold` 调整置信度阈值，预先固定或在 Fold 0 上决定，并用 Fold 1 复核。每折的类别和体积阈值只由该折训练数据计算。不能将不同实验或不同训练阶段的预测混合评分。对多个折汇总时，重复添加同名实验的 `--report NAME=目录`，脚本会核对各方法的验证病例和折编号。

| 运行产物 | 目录或文件 |
| --- | --- |
| E0/E1/E2 模型 | `runs/e0-fold0/results/Dataset056_TB56/<trainer>__nnUNetPlans__3d_fullres/fold_0/` |
| E0/E1/E2 预测 | `predictions/`、`predictions_e1/`、`predictions_e2/` |
| E3 预测及去除统计 | `predictions_e3_from_e1/`、`postprocess_report.json` |
| 各实验折外指标 | `local_dice.json`、`local_metrics.json`（整体、模态、病例及逐类结果） |
| 对比图 | `experiment_comparison.png`、`experiment_comparison.svg`、`experiment_comparison.csv` |

单扫描推理接受 NIfTI 或 MHA，将离散标签图写回输入影像的原始几何。下面以 CTA MHA 为例。

```bash
python baseline.py predict input.mha output.mha --modality ct --device cuda
```

相关实现见 [nnU-Net v2.6.2](https://github.com/MIC-DKFZ/nnUNet/tree/v2.6.2) 和 [TopBrain 官方算法模板](https://github.com/CoWBenchmark/TopBrain_Algo_Submission)。

## 课堂展示图与原始数值

| 展示内容 | 建议讲解 | 输出 |
| --- | --- | --- |
| 数据与划分 | 25 位患者和 50 份扫描，CTA/MRA 按患者成对划分。结合覆盖图展示哪些血管类别的有效样本较少。 | `dataset_class_coverage.*` 及 `data/manifest.json` |
| 训练过程 | 训练和验证 patch 的总损失随 epoch 的变化，配合学习率和每轮耗时。E2 总损失包含拓扑项。单独标明验证 patch 的 pseudo Dice。 | `training_history.csv`、`loss_vs_epoch.*`、`training_diagnostics.*` |
| 折外结果 | CTA/MRA 的整例 Dice 对比，细线连接同一患者。汇总样本数、均值和样本标准差。逐血管 Dice 统计真值或预测出现该类别的扫描。 | `dice_by_modality.*`、`dice_summary.csv`、`dice_by_case.csv`、`dice_by_vessel.*` |
| 定性对比 | 选择一个接近中位表现的病例和一个困难病例，展示原图、真值、预测，以及漏检、误检与错分位置。 | `segmentation_<case>_<plane>_<slice>.*` |
| 消融结果 | 同一批留出患者上的 Dice、clDice、HD95、连通分量误差、稀有类别检出 F1 和误分体素数。 | `experiment_comparison.*` |

`train` 在本次启动后的第一轮结束、每次定期保存轮次（默认每 50 轮）和训练完成时，把训练 CSV 和图写到对应模型的 `fold_N/`，图在其 `figures/` 子目录。nnU-Net 的 `progress.png` 每轮更新。执行 `score-fold` 会把验证图和 CSV 保存到预测目录的 `figures/`。所有项目图同时输出 220 dpi PNG 和 SVG，训练曲线从第 1 轮开始编号。 [nnU-Net 日志说明](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/reference/logging.md)

已经启动的训练可以在另一个终端从最近保存的 checkpoint 导出快照。快照保存在对应 `fold_N/training_snapshot/`，其中 `training_history.csv` 记录已保存的轮次，`figures/` 保存损失和训练诊断图。

```bash
python baseline.py --run runs/e1-fold0-1000 --experiment e1 plot-training
```

只依赖公开标注即可生成类别覆盖图及输入/真值对照。默认截取真值血管面积最大的切片，可用 `--plane` 和 `--slice-index` 选择其他视角。

```bash
python plot_results.py dataset
python plot_results.py case --case topcow_ct_001
python plot_results.py case --case topcow_mr_001
```

折外预测完成后，从 `dice_by_case.csv` 选定验证病例，再加入预测和错误叠图。画图脚本也接受多个互不重叠的预测目录，用于汇总多折验证。

```bash
python plot_results.py validation --predictions runs/e0-fold0/predictions
python plot_results.py case --case topcow_ct_001 --predictions runs/e0-fold0/predictions
```

上例的病例 ID 需要出现在该预测目录中。类别覆盖图的 CSV 对模态不适用的标签留空，逐血管 Dice 图也跳过没有有效扫描的类别。

正式汇报以完整体积的折外结果为准。本地评测使用 3D Lee 骨架计算 clDice、双向表面距离第 95 百分位的最大值作为 HD95（毫米，单侧缺失赋 290 mm）、26 连通分量数量差的绝对值，并按训练折稀有类别定义统计 IoU ≥ 0.25 的检出 F1。另记录背景误检、前景漏检和跨类别错分体素数。每例逐血管等权平均，病例间再平均，检测 F1 按类别及病例累计 TP/FP/FN。两侧均缺失的标签不纳入重叠或拓扑评分。

公开官方评测仓库的默认配置仍为 TA36。当前本地指标用于实验对比，TB56 正式排名需采用该赛道的完整标签及邻接配置进行平台评测。 [官方评测常量](https://github.com/CoWBenchmark/TopBrain_Eval_Metrics/blob/master/topbrain25_eval/constants.py) · [TopBrain 论文](https://www.medrxiv.org/content/10.64898/2026.05.28.26354312v1.full) · [赛事指标](https://topbrain2026.grand-challenge.org/assessment/) · [CLAIM 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/) · [Metrics Reloaded](https://www.nature.com/articles/s41592-023-02151-z)
