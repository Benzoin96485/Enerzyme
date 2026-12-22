# 训练后的模型在截断面上发生了什么

**当前结果**见[公开变体与权重复核](../docs/user_guide/models/recipe_public_variants.rst)。
现在的 104 份配置中，72 份满足一阶局部条件、27 份有风险、5 份条件未知，还有 9 份可选修改建议。
旧的 EquFlashV2 告警随默认实现对齐消失，新增的 M3GNet MP 和两个 MatterSim v1.0.0 配置均通过。
原有 MatGL 和混合注意力变体的诊断保持不变。

### 公开权重的截断和周期复核

用 [复测脚本](audit_public_variants.py) 加载四份模型。MP 变量的导出方法和各权重链接见上方说明。
`A` 是下文的轨迹目录。`P` 是本地保存发布文件的目录。

```bash
python -m scripts.audit_public_variants public-variants.json \
    --mp "$P/mp.npz" --mp-config "$P/MP-2021.2.8-EFS/m3gnet.json" \
    --matter-1m "$P/mattersim-v1.0.0-1M.pth" --matter-5m "$P/mattersim-v1.0.0-5M.pth" \
    --flash "$P/equflashv2-oam.pt" \
    --trajectory "$A/flash-Si-1fs.npz" --trajectory "$A/flash-LiF-1fs.npz"
```

分别在 4 Å 三体边界、5 Å 材料模型边界和 6 Å OAM 边界重建邻居表。七组扫描的能量功残差在
$h=10^{-6}$ Å 时均小于 $4\times10^{-15}$ eV。另取 Si 和 LiF 的第 0、50、100 帧，
四组权重的具名模型和编译路径在 FP64、绝对与相对容差 $10^{-9}$ 下吻合。对 OAM 另用稠密
Clebsch–Gordan 收缩复核。最大能量差 $1.08\times10^{-8}$ eV，力分量差 $1.52\times10^{-8}$ eV/Å。
这些检查覆盖局部截断与固定几何，不足以断言任意邻居上限或长轨迹下稳定。

## 旧版基线与 MD17 实验

下面保留 `308848c` 的诊断、当时的候选修改和试验数据。复现实验时用
`enerzyme/config/legacy/equflashv2_biased.yaml`，旧权重无法直接载入当前默认结构。

在 [101 份配置的静态检查](audit_topology_catalog.py)中，径向投影的偏置和注意力分母都可能破坏连续性。这里分别在有标签的分子构型和公开材料模型的短程 NVE 轨迹上量化影响。所有结论限于列出的权重、几何和轨迹。

- **本地 EquFlashV2 示例。** 训练后，径向投影仍能在截断处产生有限跳变。四种初态均能复现。投影后乘窗并重训使能量偏移随步长减半约缩至四分之一。留出集力 MAE 从 4.162 升到 4.439 kcal/(mol·Å)。
- **公开 EquFlashV2-OAM。** 作者的径向网络无偏置。周期硅和 LiF 的 16 个定点复算没有检出超出舍入量级的跳变。MgO 在测试时段内没有切换。
- **公开 EquiformerV3 MPTrj。** 退出或进入的边确实能改变分段最大值。在 505 次切换上，估计的最大值平移影响很小。20 个定点复算的保留边权重差均小于 3e-16。保留结构警告，报告实际影响时同时给出分数差和分母。

## 历史基线的 28 份告警来源

[逐项核对表](../docs/user_guide/models/recipe_continuity_sources.rst)记录了每份 YAML 的触发路径、参考实现版本和适用边界。基线为 `308848c`，采用默认一阶检查。同一份配置只计一次。静态检查回答的是是否具备局部连续性的充分条件，不能据此判定迁移出错或某个公开检查点存在可测的能量跳变。

| 来源 | 配置数 | 处理方式 |
| --- | ---: | --- |
| 在指定上游代码中也能找到相应操作 | 19 | 保留原语义。比较时注明截断半径、邻居上限、径向投影及归一化方式等实际条件。仅核对触发路径，未据此认定整网等价。 |
| 需要区分本地实现、论文和发布版本 | 3 | 分别记录下列差异。凡涉及原方法的论文结论，先明确比较目标。 |
| 本地设计 | 6 | AllScAIP 是实验性改写，另外五份是独立算子示例。均不据此评价上游架构。 |

- **EquFlashV2。** 具名模型和 recipe 都用了带偏置的径向网络。[GGNN 两种卷积](https://github.com/SamsungDS/GGNN/blob/a25dfa4735582ade72b3e3a2dd33074c43d9fe73/GGNN/model/EquFlashV2/nn/convolution.py#L131-L210)均使用 e3nn 的无偏置网络。下文的 MD17 结果只说明本地变体的行为。给消息额外乘窗和恢复参考径向网络是两种不同实验。
- **M3GNet。** [原论文](https://doi.org/10.1038/s43588-022-00349-3)与[原版代码](https://github.com/materialyzeai/m3gnet/blob/c00c1be927ea60ab9708ac55c99953a7651d6f27/m3gnet/models/_m3gnet.py#L147-L159)采用平滑的两体基。[MatGL 的默认配置](https://github.com/materialyzeai/matgl/blob/12de876b2a4a557142bc07ffc9e9e95fe24d105b/src/matgl/models/_m3gnet.py#L55-L102)关闭了平滑选项。本地跟随后者，5 Å 处基函数值趋零，导数可以非零。4 Å 的三体窗不改变这个结论。
- **MatterSim。** 本地配置交错使用 M3GNet 和 Graphormer，论文补充材料 S1.2 和 S1.3 分开描述这两套架构。[公开 M3GNet](https://github.com/microsoft/mattersim/blob/65aab86a76f60bce5802f749ca99d5b0dab81a0c/src/mattersim/forcefield/m3gnet/m3gnet.py#L35-L51)使用平滑两体基。Graphormer 式 (3) 没有指定中心性线性层的偏置，本地启用了偏置。式 (4) 在 softmax 后乘窗，分母是否跳变还取决于参与归一化的键集合。三条告警均不能直接套到公开权重上。

### 旧版 EquFlashV2 只换径向层的对照

下面只替换两个块中从 `r1` 到 `weights` 的五条指令。CPU 使用 e3nn 0.5.6，固定种子分别初始化，转双精度后探测三原子体系。两侧位移各为 1e-5 Å 时，绝对功残差由 7.89e-2 降至 4.95e-15，单位为模型能量。这是结构对照，两次初始化不共享权重。它既不测重训精度，也不转换已有检查点。

```python
import torch
from scripts.audit_topology_limits import CONFIG, build_model, contact_scan, load_model_document

for reference_radial in (False, True):
    _, entry = load_model_document(CONFIG / "legacy/equflashv2_biased.yaml")
    params = entry["build_params"]
    if reference_radial:
        for name in ("hidden", "final"):
            ops = params["recipe"]["blocks"][name]["ops"]
            i = next(j for j, op in enumerate(ops) if op[0] == "r1")
            assert [op[0] for op in ops[i:i+5]] == ["r1", "a1", "r2", "a2", "weights"]
            ops[i:i+5] = [["weights", "radial_mlp", "rbf", {"widths": [32, 32, "3C"], "style": "e3nn"}]]
    torch.manual_seed(2026)
    model = build_model("recipe", entry["layers"], params, verbose=0).double().eval()
    result = contact_scan(model, 6.)
    print(reference_radial, result["audit"]["status"], result["curves"][-1])
```

## 编译器如何给出建议（历史基线）

对 101 份配置执行一阶静态诊断，68 份达到局部充分条件，28 份存在结构风险，5 份需要上游输入条件。相比初次检查，原有的 54 份通过和 26 份风险均保留。原来证据不足的 21 份中有 14 份满足局部条件，2 份检出结构风险。

编译器为 EquFlashV2、eSCN、FreeCG、M3GNet、ViSNet、CAMP 和下文 4 个独立示例提出了 10 份候选。逐一构建新管线、严格加载原始参数并复查，均满足同阶条件。只有 EquFlashV2 另做了成对训练，不能从权重兼容性推断准确度。

- eSCN 的独立偏置分支在归约前汇合。给最终球谐消息乘窗后，固定种子 2026、两侧位移各 1e-5 Å 的功残差从 1.84e-4 降至 2.56e-20，单位为模型能量。
- ViSNet-PiMA 的 5 Å 局部消息与 15 Å 多极场共用同一份外部邻居表。用 5 Å 截断整张表会在内边界制造假的场跳变。保留完整列表后，四原子对照在内边界的细探针残差约为 1.12e-15，在外边界仍为 1.63e-5。两种探针尺度都复现了外边界台阶。编译器单列外边界，拒绝只保护短程分支的候选。
- 这些探针使用固定种子的初始化权重。完整的回归和结构对照见[测试程序](../test/test_continuity_calibration.py)。静态诊断的 `guarded` 范围仅为已识别的局部路径。缺少邻居切换或无法隔离事件时，校准记录会明确给出覆盖状态。

```bash
python -m scripts.audit_topology_catalog results/contacts --suggest
python -m scripts.audit_topology_limits results/contacts/limits.json
python -m scripts.audit_topology_boundaries results/contacts/boundaries.json
```

### 逐项复查原来证据不足的 21 份配置

[边界探针](audit_topology_boundaries.py)固定种子 2026，以同一初始化状态分别测试原设计与对照。以下数值为两侧位移各 $10^{-6}$ Å 的绝对功残差，使用各自的模型能量单位。程序还输出 $10^{-3}$ Å 的结果及两侧最大力分量差。几何是合成的，不能把不同网络的绝对数值直接排序或当作训练误差。

| 配置 | 一阶诊断的依据 |
| --- | --- |
| CACE、CACE ethanol | RangeSeparation 未提供外部权重，实际使用内部三重零点多项式窗。 |
| REANN、EquiREANN、FACTO、Geodite | 追踪加权笛卡尔幂、标量和张量滤波器以及后续径向加窗。 |
| DPA3、CHGNet、GemNet-Q | 分别检查 4/6 Å 的两个开关、3/5 Å 的角与原子图、5/10 Å 的源边与桥边。 |
| E2Former-V3、E2Former-V3 Flash | 固定原子分区，检查源行压缩和无边时跳过的更新。无偏置输出使该更新随最后一条边趋零。 |
| PENNe、mobile_sites、TUCIP | 追踪分层核间距窗、移动位点的位移界，以及云图上的正归一化质量和记忆增量。PENNe 的二重零点无法单独保证 Hessian 连续。 |

在四原子对照中，上述 14 份的最大细尺度功残差小于 $2\times10^{-13}$。这组探针只覆盖选定的核间边界，未穷举移动中心的所有构型。

| 风险或条件 | 原配置 | 配对对照 |
| --- | ---: | ---: |
| CAMP 的 5 Å 径向 MLP，偏置位于窗之后 | 3.21e-3 | 候选在投影后保护消息，低于 1e-12 |
| GemNet-OC 的桥边第 8、9 名互换 | 4.44e-5 | 只去掉桥边上限，低于 1e-12 |
| channel_mixing 默认 GaussianRBF | 5.93e-2 | 余弦窗与独立候选均低于 3e-14 |
| species_feedback 默认 GaussianRBF | 3.39e-5 | 同上 |
| pair_response 默认 GaussianRBF | 2.74e-3 | 同上 |
| weighted_paths 默认 GaussianRBF | 4.05e-1 | 同上 |

GemNet-OC 的 10 原子实验令两个不同元素在 3.2 Å 交换顺序。程序检查了全部接收者，只有一个中心的第 8 个邻居改变，所有原子对都没有穿越 6 Å。只在外半径做四原子实验会漏掉此风险。去掉上限可能增加显存和运行时间，不会自动应用。

四个独立示例没有声明 RBF 的来源。静态结果保持 `unknown`，`design.input_contract` 指明在 5 Å 至少需要二重零点。批量报告的 `default_pipeline` 另行检查默认层栈。表中两项对照分别在上游打开余弦窗，或保留默认输入、采用生成的局部加窗候选，两者改变函数的范围可能不同。

最后一份 XPaiNN 还需要指定外部邻居表。使用可选的 XequiNet 嵌入时，可在上述边界探针命令后追加 `--xpainn`。本轮使用本机 XequiNet 源码版本 `23b902d` 的 XEmbedding、原始径向模块与预计算的 gfn2-xtb/aux56 特征，单独加载推理所需模块，未加载训练器。原始余弦窗超过 5 Å 后会重新增大。相同权重、同一外部建图方式下，输入表半径为 4.5、5.0、5.5 Å 时，细探针绝对残差依次为 4.52e-4、2.20e-15、6.03e-4。仅 5.0 Å 满足局部一阶条件。没有实际列表半径时，保留 `external_topology`。由上游指定的半径只能通过 `--external-cutoff` 声明，不能从短程层的半径推断。

## 分子实验

### 对照如何配对

使用 [MD17 aspirin](https://www.sgdml.org/#datasets) 的 21 个原子和原始单位。保留帧 0–255，随机从帧号至少 4096 的部分无放回抽取 950 个训练和 50 个验证构型。只用训练集计算能量均值和标准差。两个模型均从种子 2026 开始，AdamW、批量 8、3000 步，每 200 步检查验证力 MAE。两者都选中了第 3000 步。训练用 V100 和 FP32。重放与 NVE 使用 CPU FP64。一个训练种子无法估计跨训练运行的方差。

[两层 32 通道示例](../enerzyme/config/legacy/equflashv2_biased.yaml)的径向输入已经带有 5.5–6 Å 的 XPLOR 窗 $w$。记该输入为 $b$，三次带偏置仿射映射及中间的 SiLU 为 $g$。当 $r$ 趋近 6 Å 时，$b$ 趋近零，$g(0)$ 仍可非零。第二种设计在两个块内都把张量积的逐边权重从 $g(b)$ 改为 $w g(b)$。此举也改变了过渡区内的函数值。

[重放程序](audit_aspirin_contacts.py)在相同的 256 帧上比较三种情形。每行都探测了全部 50 个切换。能量单位为 kcal/mol，力单位为 kcal/(mol·Å)。最后两列使用下文的细探针。

| 径向权重与训练方式 | 能量 MAE | 力 MAE | 最大绝对跳变 | 最大力分量差 |
| --- | ---: | ---: | ---: | ---: |
| 原配置，独立训练 | 1.846 | 4.162 | 2.926 | 9.060 |
| 原权重，推理时直接乘窗 | 2.245 | 4.767 | 1.98e-13 | 4.70e-5 |
| 从初始化开始乘窗，独立训练 | 3.023 | 4.439 | 1.78e-13 | 5.35e-5 |

固定原权重只改窗后，能量与力相对原预测的平均绝对差分别为 2.069 和 2.096。后者和相对标签的 MAE 衡量不同问题。因此没有给已有模型自动加窗。力分量差也含跨越一小段平滑位移的贡献。探针缩短 1000 倍，重训版最大力差由 0.0535 降至 0.0000535，原配置则从 9.075 变到 9.060。

### 编译前后

在这 256 帧上固定权重，比较显式计算图以及打开 recipe 优化和静态层融合的计算图。两种执行方式均把原配置判为 `risk`，把投影后乘窗的配置判为 `guarded`。FP64 下逐帧能量一致，力分量最大差 1.12e-13，50 个探针的跳变变化至多 2.44e-21。FP32 下两种执行方式逐帧能量也一致，力分量最大差 7.63e-5。编译没有制造或掩盖这里观察到的台阶。这是固定帧的数值核查，未测量吞吐或校准搜索。

### 轨迹中的有符号跳变

取帧 0、64、128、192，分别配初速度种子 2026–2029。每个起点对两种训练配置、两种步长共用。初速度去除质心平动并重标至 300 K，使用无约束、无热浴的 velocity Verlet 独立演化 200 fs。只让按自身结构训练的两种模型传播。共 16 条轨迹，4 个起点来自同一分子轨迹，不能视作 4 个独立训练重复。

对每一步的直线插值，解 $|v_0+t(v_1-v_0)|^2=r_c^2$。一个无向接触包含两个有向边。即使步首尾的邻居数相同，也保留所有穿越，包括同一接触的两次穿越。令 $R_*$ 为交点，$d$ 为这一整步的构型位移。在 $R_\pm=R_*\pm h d$ 处重建实际邻居表。剔除两侧还有其他边改变的探针。用梯形功扣除平滑变化，并按时间方向保留符号。

$$
J_h=U(R_+)-U(R_-)+h(F(R_+)+F(R_-))\cdot d,\qquad h\in\{10^{-3},10^{-6}\}.
$$

令 $H=U+K$，单条轨迹的指标为 $\max_t|H(t)-H(0)|/N$。下表列出四组起点的中位数和范围，单位 kcal/(mol·atom)。切换数为四组之和。1,171 次事件的细探针均满足隔离条件。

| 配置 | 步长 fs | 切换数 | 中位数 | 范围 |
| --- | ---: | ---: | ---: | ---: |
| 原配置 | 0.5 | 294 | 0.19811 | 0.13618–0.51453 |
| 原配置 | 0.25 | 288 | 0.20530 | 0.14082–0.51867 |
| 乘窗重训 | 0.5 | 294 | 0.004792 | 0.003127–0.006244 |
| 乘窗重训 | 0.25 | 295 | 0.001144 | 0.000768–0.001594 |

在原配置的 8 条轨迹上，令 $D(t)=H(t)-H(0)$，计算 $D(t)-\sum_{t_i\le t}J_i$。剩余量的 RMS 为原 $D(t)$ 的 0.42%–5.56%。例如帧 0、0.5 fs 的 74 次切换累加为 +3.137 kcal/mol，终点总能量变化为 +3.127 kcal/mol。帧 64 同步长的累加值则为 −1.336 kcal/mol。单看终点可能受正负抵消影响。

## 两个公开检查点的周期实验

### 权重与实现的边界

[适配器](uno_crystal_models.py)核对原始文件 SHA-256，再用 `weights_only=True` 读取有名字的 `state_dict`，不按顺序替换 EMA。两套权重都以能量求导得到力。未在这里运行作者发布的完整训练环境，也没有给 Enerzyme 添加依赖。

| 模型 | 权重 | SHA-256 |
| --- | --- | --- |
| [EquiformerV3](https://github.com/atomicarchitects/equiformer_v3) | [MPTrj gradient](https://huggingface.co/mirror-physics/equiformer_v3/tree/main/checkpoint) | `59c6c23573a3b05b347662f473209d1bb1ccb5b85f6624a8f87072e7c397addf` |
| [EquFlashV2](https://github.com/SamsungDS/GGNN#checkpoints) | [OAM](https://ndownloader.figshare.com/files/65435007) | `068ce25767d5064fae41ffac352484ae59a8544ee671607a09dffdc6d62402a2` |

- EquiformerV3 使用 7 层、8 个头、最大阶 4、磁量子数上限 2，保留训练时的径向宽度、能量缩放和元素参考能。用确定性横轴建立边局部坐标系，避免删除一行后给其他边重新抽样。与[固定的上游模块](../test/fixtures/equiformer_v3_upstream)使用相同的坐标系，在三种受扰动的 8 原子晶胞上比较。固定晶胞下自镜像位移恒定，参考实现对这些位移停止坐标梯度，避免极轴方位角导数未定义。总能量一致，最大力分量差 1.38e-14 eV/Å。
- EquFlashV2-OAM 使用 10 层、128 通道、最大阶 4。[作者的卷积](https://github.com/SamsungDS/GGNN/blob/a25dfa4735582ade72b3e3a2dd33074c43d9fe73/GGNN/model/EquFlashV2/nn/convolution.py)以无偏置网络生成张量积权重，隐藏层保留各条耦合路径直至线性混合。[双线性门控](https://github.com/SamsungDS/GGNN/blob/a25dfa4735582ade72b3e3a2dd33074c43d9fe73/GGNN/model/EquFlashV2/nn/nonlinears.py)的权重顺序与输出顺序不同。适配器在 e3nn 中显式保留这两个顺序。[独立核对](check_crystal_models.py)在三种受扰动的 2 原子原胞上，用另一种分量布局和逐路径 Clebsch–Gordan 收缩实现，最大总能量差 2.74e-9 eV，最大力分量差 1.39e-10 eV/Å。两者共用球谐与径向激活库。这里未直接核对作者的 cuEquivariance CUDA 执行器。

### 周期镜像和定点复算

用 ASE 构造金刚石 Si、岩盐 MgO 和岩盐 LiF 的常规立方胞，各 8 个原子。晶格常数分别取 5.43、4.21 和 4.027 Å，给坐标添加标准差 0.025 Å 的高斯扰动，种子 42。每个体系使用种子 2026 的 300 K 初速，固定晶胞、无热浴，FP64 在 V100 上传播 100 fs。实际均温约 172–201 K。小晶胞重复的镜像彼此相关，不能把事件数当成独立样本数。

[事件程序](audit_real_contacts.py)以原子对和整数晶格位移标识接触，保留 6 Å 内所有镜像。以 2 Å 余量构造候选边，若原子位移超过余量的一半或触发作者邻居上限则停止。下表的每一格依次给出 1 fs 和 0.5 fs 的值。最大偏移采用与分子相同的定义，单位 meV/atom。

| 权重 | 晶体 | 无向切换数 | 最大能量偏移 |
| --- | --- | ---: | ---: |
| MPTrj | Si | 32 / 32 | 0.04086 / 0.01019 |
| MPTrj | MgO | 0 / 0 | 0.03339 / 0.00833 |
| MPTrj | LiF | 221 / 220 | 0.04010 / 0.01001 |
| OAM | Si | 30 / 30 | 0.03883 / 0.00971 |
| OAM | MgO | 0 / 0 | 0.03307 / 0.00825 |
| OAM | LiF | 219 / 219 | 0.03956 / 0.00988 |

共 1,003 次切换。对每条有切换的 1 fs 轨迹按事件顺序均匀抽取 8 次，MPTrj 额外选取每条有切换轨迹上分数差最大的事件，含两条 0.5 fs 轨迹。共 36 次。在完全相同的交点坐标保留或删除这一对有向边，其他边保持一致。最大总能量差 1.43e-14 eV，最大力差 1.00e-15 eV/Å。再以 $h=10^{-2},10^{-3}$ 复算两侧，1 fs 轨迹的最大力差由 0.00285 降至 0.000285 eV/Å。步长实验符合二阶积分误差的尺度。有限观测不能证明所有几何下都连续，也不能推出长期 NVE 或应力表现。

### 最大值平移的实测尺度

在 MPTrj 的每次切换中，取接触存在一侧的相邻保存帧，对两个方向、七层、每层八头逐一测量。共 56,560 个方向、层、头组合，其中 5,896 个由切换边严格取到最大值。设保留边的最高分数为 $m$，切换边的领先量为 $g=\max(0,s_{\rm exit}-m)$。把切换边的窗降为零，保持其他分数不变。令 $D=\sum_{j\in S}w_j\exp(s_j-m)+\epsilon$，$\epsilon=10^{-16}$。仅由最大值平移导致的保留边有效权重变化为

$$
|\Delta a_j|=\frac{w_j^2\exp(s_j-m)}{D}
\frac{\epsilon (\exp(g)-1)}{D+\epsilon (\exp(g)-1)}.
$$

这里保留了归一化前后两次窗。相邻帧的最大 $g$ 为 2.220，最大估计变化为 6.71e-17，两个最大值来自不同事件。LiF 的最大分差事件在交点处 $g=2.243$，估计变化 6.87e-18，完整重算对应的保留边最大权重差 2.50e-16。所有 20 个 MPTrj 定点重算的最大权重差为 2.78e-16。直接相减在这一尺度受舍入影响，不能用它精确验证更小的解析值。[分数差 40 的压力实验](audit_topology_limits.py)解释了风险来源，本组轨迹没有达到该条件。

## 复现与输出

从仓库根目录使用现有开发环境。分子训练和下方周期 MD 命令使用 CUDA，参考核对使用 CPU。训练的 GPU 归约顺序可能带来微小差异。示例用独立输出目录。若已保留同一数据切分和模型权重，可跳过下载或训练。

```bash
D=paper/enerzyme-uno/p0/md-public
A="$D/topology-real"
mkdir -p "$A"
python -m scripts.contact_md "$D"
for m in equflashv2 equflashv2_tapered; do
    python -m scripts.train_aspirin_contacts "$D/aspirin.npz" "$A/$m.pt" --model "$m"
done
python -m scripts.audit_aspirin_contacts "$D" "$A"
for frame in 64 128 192; do
    python -m scripts.audit_aspirin_contacts "$D" "$A" --replica "$frame"
done
python -m scripts.audit_aspirin_contacts "$D" "$A" --check-routes
python -m enerzyme.models.mp.recipe enerzyme/config/legacy/equflashv2_biased.yaml \
    --continuity --suggest --trajectory "$A/aspirin-raw-0.5fs.npz" \
    --checkpoint "$A/equflashv2.pt" --energy-scale std --energy-balance \
    --energy-tolerance 1e-5 > "$A/diagnosis.json"
```

两份本地权重的 SHA-256 分别为 `f33cf8fd23373c145db4944c204a61dd23f0f3b4ebd25c698c67ede602a1e05c` 和 `b4c84379c1f09d8888b40a885c751052f8059aeaaa7b0fc67789ee9afc243197`。核对后可直接复用。公开材料权重较大，下例只在临时目录中保留一份。实际集群运行将通过校验的张量和配置复制到计算节点可读的临时目录，跳过优化器和重复的编译模型副本。

```bash
scratch=$(mktemp -d)
curl -fL --retry 3 https://huggingface.co/mirror-physics/equiformer_v3/resolve/main/checkpoint/mptrj_gradient.pt -o "$scratch/mptrj.pt"
curl -fL --retry 3 https://ndownloader.figshare.com/files/65435007 -o "$scratch/flash.pt"
for m in mptrj flash; do
    python -m scripts.check_crystal_models "$m" "$scratch/$m.pt" "$A/$m-parity.json"
    python -m scripts.audit_real_contacts "$m" "$scratch/$m.pt" "$A"
done
python -m scripts.audit_real_contacts mptrj "$scratch/mptrj.pt" "$A" --replay-peaks --device cpu
rm -- "$scratch/mptrj.pt" "$scratch/flash.pt"
rmdir "$scratch"
python -m scripts.report_real_contacts "$A" --plot
python -m pytest -q test/test_continuity_calibration.py test/test_real_contacts.py test/test_recipe_continuity.py
```

[汇总程序](report_real_contacts.py)从 NPZ 独立重算最大能量偏移，还按逐步切换数核对每条轨迹的有向边数。去掉 `--plot` 可仅生成 CSV。可选绘图使用 Matplotlib。

| 文件 | 用途 |
| --- | --- |
| `aspirin.csv`、`crystals.csv` | 按轨迹汇总，空白表示没有对应探针 |
| `contact-balance.png` | 帧 0 的总能量变化与跳变累加，四组起点对步长减半的响应 |
| `*-replay.json`、`*-routes.json` | 留出构型、逐次跳变、编译前后比较和静态诊断 |
| `*fs.npz`、`*fs.json` | 坐标、速度、同步的势能与动能、温度、边数及有方向的切换记录 |
| `*-contacts.json`、`*-peak.json` | 同坐标双拓扑复算及两侧位移探针 |
| `*-parity.json` | 两种实现的初始能量和最大力分量差 |

复现已有模型时，保留原始配置和权重的计算语义。上游已有的风险记录触发条件和实测影响，不列入当前修复计划。若相同参考版本、参数和输入下只有本地实现新增风险，优先复查迁移路径。已有加窗、放宽上限等对照仅用于归因。接近空邻域、邻居替换和晶胞变化需要各自的证据。
