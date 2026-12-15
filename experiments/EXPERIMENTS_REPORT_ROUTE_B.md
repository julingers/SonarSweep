# 基于真实球面声呐成像模型的逆向平面扫描（方法 B）代码实验报告

本报告记录了基于 `idea/exact_spherical_sonarsweep_route_b.md` 在 `SonarSweep` 上的代码实现与完整对照/消融实验结果。

## 1. 新增代码与结果文件索引

- **核心模块**：
  - `models/exact_spherical_warper.py`：精确球面逆向平面扫描算子（支持 `polar` / `cartesian` 双模式、3D 视锥掩码、俯仰波束能量先验、内外参一致性校验预缓存）。
  - `models/PSNet_route_b.py`：集成方法 B 与任意法向候选平面深度期望回归的端到端 `PSNetRouteB` 网络。
- **测试与实验脚本**：
  - `test_exact_spherical_route_b.py`：球面投影零近似误差、前向平行/混合平面可微性与动态外参缓存刷新单元测试。
  - `experiments/exp1_geometry_and_latency.py`：几何误差量化、奇异性/双根解耦验证、预训练零样本测试与 GPU 延迟基准。
  - `experiments/exp2_wide_vfov_ablations.py`：宽垂直波束开角（12°/20°/30°/40°）、声呐特征域与高声学杂波下掩码/波束先验消融。
  - `experiments/exp3_real_dataset_and_planes.py`：原始真实 `vfov12hfov60` / `vfov12hfov60_test` 从零训练与微调对比，以及前向平行（90°）与混合平面族扩展实验。
  - `experiments/exp4_pitched_rig_turbidity.py`：±15° 非共面俯仰外参 + 浑浊水下退化下的宽波束对照实验。
  - `experiments/generate_figures.py`：图表与定性可视化生成脚本。
- **原始指标 JSON 与图表**：位于 `experiments/results/` 与 `experiments/results/figures/`。

---

## 2. 核心实验结论速览

![几何精度、奇异性消除与推理耗时基准](results/figures/fig1_geometry_and_latency.png)

1. **零正交近似误差与无奇异性**：正交投影在 $\text{VFOV} = 12^\circ / 20^\circ / 30^\circ / 40^\circ / 60^\circ$ 下的最大径向偏差分别达 `26.2 / 74.2 / 162.4 / 297.4 / 667.5 mm`，方法 B 在全波束角范围内误差恒小于 `0.001 mm`（浮点机器精度），且在前向平行竖直平面（$\alpha_{\text{doc}} = 90^\circ, \mathbf{n}_s = [0,0,1]^T$）处梯度完全平滑无奇异。
2. **661 倍算子加速与 3.11 倍端到端提速**：在 RTX 4090 上，48 层平面扫描算子耗时从原版逐像素 `3x3 torch.linalg.solve` 循环的 `60.77 ms` 降至 `1.52 ms`（未缓存）与 **`0.09 ms`（预缓存，660.9× 加速）**；全网络推理耗时从 `104.24 ms` 降至 **`33.50 ms`（~30 FPS）**。
3. **官方真实数据集（`vfov12hfov60_test` 296 帧）全面提升**：
   - **零样本直接替换**官方预训练权重（无需重训）：RMSE 由 `0.0970 m` 降至 **`0.0938 m`**，AbsRel 由 `0.0363` 降至 **`0.0352`**；微调后进一步降至 **`RMSE = 0.0871 m, AbsRel = 0.0317`**。
   - **跨轨迹/跨基线从零训练**：Polar 域方法 B 将测试集 RMSE 从正交基线的 `0.1860 m` 降至 **`0.1434 m`（-22.9%）**，AbsRel 从 `0.0744` 降至 **`0.0536`（-28.0%）**；且 Polar 域显著优于 Cartesian 扇形域（`0.1434 m` vs `0.1652 m`）。
4. **真实非共面俯仰外参（±15°）+ 浑浊视觉退化（Exp 4）**：在排除恒定共面外参 $\mathbf{R}_{sc}=\mathbf{I}$ 的像素行号记忆捷径后，方法 B 在 $\text{VFOV} = 12^\circ / 20^\circ / 30^\circ / 40^\circ$ 下将验证集 AbsRel 分别降低 **59.3% / 47.7% / 33.3% / 26.9%**，且在 $30^\circ \sim 40^\circ$ 宽波束下波束方向图先验通道 $\mathbf{G}^i$ 相比纯几何版进一步带来显著增益。
5. **视锥掩码与先验通道耦合机制（Exp 2C）**：实验揭示硬掩码 $M_i \odot \mathbf{F}_s$ 必须与几何先验通道 $\mathbf{G}^i$ 成对输入 3D Cost Volume，以帮助 3D CNN 区分“视锥内零回波自由水体”与“视锥外传感器盲区”。
6. **候选平面族扩展（Exp 3B）**：解除 $\alpha_{\text{doc}}=90^\circ$ 奇异性后，“水平倾角 + 前向平行混合平面族（`hybrid_hv`）”在未见测试集上将整体 RMSE 降低 **26.1%**（`0.5547 -> 0.4098 m`），陡峭/竖直结构区域 RMSE 降低 **40.4%**（`0.6137 -> 0.3656 m`）。

![综合消融实验结果](results/figures/fig2_wide_vfov_and_ablations.png)

![定性深度与绝对误差对比](results/figures/fig3_qualitative_depth_comparison.png)
