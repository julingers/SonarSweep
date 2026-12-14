# 基于真实球面声呐成像模型的逆向平面扫描方案（方法 B）

> [!NOTE]
> 本文档针对 *SonarSweep*（arXiv:2511.00392）中的**正交投影假设（$\cos\phi \approx 1$）**，给出保留前视声呐（FLS）真实球面几何模型的端到端改进方案——**逆向精确球面平面扫描（Exact Spherical Inverse Plane Sweeping）**。

---

## 1. 背景与核心动机

### 1.1 原版 SonarSweep 正交投影假设的局限
原版 SonarSweep 假设前视声呐垂直波束角极窄（$\phi \approx 0$），令 $\cos\phi \approx 1$，将声呐的等距仰角圆弧近似为竖直直线，从而将 2D 声呐图与 3D 候选平面及相机图像之间的变换简化为 $3 \times 3$ 线性单应矩阵（Homography）。该假设存在三个固有缺陷：

1. **宽波束/大俯仰角下的几何错位**：真实球面投影与正交近似之间存在径向误差 $d(1 - \cos\phi)$。当垂直波束总开角达到 $20^\circ \sim 40^\circ$ 且目标位于波束边缘或远距离时，声呐特征 warp 到相机视角会产生明显错位。
2. **竖直平面奇异性**：在正交假设下，候选平面法向量 $\mathbf{n}_s = [0, \cos\alpha, \sin\alpha]^T$ 要求 $\cos\alpha \neq 0$，无法直接采用 $\alpha = 90^\circ$ 的前向平行平面（fronto-parallel planes），限制了对竖直结构物（如桥墩、沉船、陡峭礁壁）的建模。
3. **丢弃了仰角物理先验**：正交模型忽略了 $\phi$，无法精确裁剪垂直视场角 $[\phi_{\min}, \phi_{\max}]$ 之外的虚假回波，也无法利用声呐垂直波束方向图（beam pattern）的能量衰减特性。

### 1.2 为何选择“逆向精确映射（方法 B）”而非“正向圆弧求交（方法 A）”
若直接从声呐像素 $(d, \theta)$ 出发，计算仰角圆弧与候选平面的交点再投影到相机（方法 A），会面临**陡峭平面双根分裂**、**圆弧-平面相切处 $\arcsin$ 导数爆炸**以及**非规则正向 Splatting 导致空洞/冲突**三大工程难题。

**方法 B 的核心思想**：反转映射方向（Inverse Warping）——从**相机像素网格 $(u, v)$** 出发，先沿相机射线与候选平面做**唯一线性求交**，再对交点执行**严格球面声呐正投影**，最后通过 `grid_sample` 可微采样声呐特征。该设计兼具**零正交近似误差**与**端到端无奇异可微性**。

---

## 2. 系统总体架构

```mermaid
flowchart LR
    CamImg["Camera Image (I_c)"] --> CamEnc["Visual Feature Extractor (F_c)"]
    SonImg["FLS Sonar Image (I_s)"] --> SonEnc["Sonar Feature Extractor (F_s)"]

    Planes["Candidate Planes (n_s, d_i)"] --> RayInt["Step 1-2: Camera Ray-Plane Intersection"]
    Calib["Intrinsics K_c & Extrinsics (R_sc, t_sc)"] --> RayInt
    RayInt --> P3D["3D Points in Sonar Frame (P_s^i)"]

    P3D --> SphProj["Step 3: Exact Spherical Projection (d^i, theta^i, phi^i)"]
    SphProj --> GridSamp["Differentiable Grid Sample (F_s -> F_s^i)"]
    SonEnc --> GridSamp

    SphProj --> MaskPrior["Step 4: 3D Frustum Mask (M_i) & Elevation Prior (phi^i)"]

    CamEnc --> CostVol["Step 5: Multi-Modal 4D Cost Volume"]
    GridSamp --> CostVol
    MaskPrior --> CostVol

    CostVol --> Reg3D["3D CNN Regularization"]
    Reg3D --> DepthOut["Dense Metric Depth Map (D_c)"]
```

---

## 3. 严格数学推导

### 3.1 坐标系与真实传感器模型

- **声呐坐标系 $\mathcal{S}$**：点坐标 $\mathbf{P}_s = [X_s, Y_s, Z_s]^T$，其中 $X_s$ 水平向右，$Y_s$ 为垂直俯仰轴，$Z_s$ 指向声呐正前方。
- **相机坐标系 $\mathcal{C}$**：点坐标 $\mathbf{P}_c = [X_c, Y_c, Z_c]^T$，相机内参矩阵为 $\mathbf{K}_c \in \mathbb{R}^{3\times 3}$。
- **刚体标定外参**：由相机系到声呐系的变换为：
  $$\mathbf{P}_s = \mathbf{R}_{sc} \mathbf{P}_c + \mathbf{t}_{sc}$$
- **真实前视声呐球面成像模型**：
  空间点 $\mathbf{P}_s$ 与球坐标 $(d, \theta, \phi)$ 严格满足：
  $$\mathbf{P}_s = d \begin{bmatrix} \cos\phi \sin\theta \\ \sin\phi \\ \cos\phi \cos\theta \end{bmatrix}, \qquad d \in [d_{\min}, d_{\max}],\;\theta \in [\theta_{\min}, \theta_{\max}],\;\phi \in [\phi_{\min}, \phi_{\max}]$$

---

### 3.2 Step 1：候选平面参数化与坐标系变换

在声呐坐标系下定义 $N$ 个候选平面 $\{\Pi_i\}_{i=1}^N$：
$$\mathbf{n}_s^T \mathbf{P}_s = d_i, \qquad \|\mathbf{n}_s\|_2 = 1$$

该方法兼容任意单位法向量配置：
- **沿用 SonarSweep 倾角平面**：$\mathbf{n}_s = [0, \cos\alpha, \sin\alpha]^T$，且 $d_i = d_0 \cdot k^{i-1}$；
- **相机/声呐前向平行平面**：$\alpha = 90^\circ$，即 $\mathbf{n}_s = [0, 0, 1]^T$（方法 B 无奇异性，可直接使用）；
- **多方向混合平面**：同时布置水平与竖直两组候选平面以覆盖复杂水下结构。

将 $\mathbf{P}_s = \mathbf{R}_{sc}\mathbf{P}_c + \mathbf{t}_{sc}$ 代入平面方程，把第 $i$ 个平面等价转换到相机坐标系：
$$\mathbf{n}_c^T \mathbf{P}_c = \tilde{d}_i$$
其中：
$$\mathbf{n}_c = \mathbf{R}_{sc}^T \mathbf{n}_s, \qquad \tilde{d}_i = d_i - \mathbf{n}_s^T \mathbf{t}_{sc}$$

---

### 3.3 Step 2：相机射线与候选平面的唯一线性求交

对于相机特征图上任意像素坐标 $(u, v)$，其齐次像素坐标为 $\tilde{\mathbf{p}}_c = [u, v, 1]^T$，对应的归一化相机射线方向为：
$$\mathbf{r}_c(u, v) = \mathbf{K}_c^{-1} \tilde{\mathbf{p}}_c$$

射线上的 3D 点可表示为 $\mathbf{P}_c(z) = z \cdot \mathbf{r}_c(u, v)$（$z$ 为相机坐标系下的深度 $Z_c$）。代入相机系平面方程 $\mathbf{n}_c^T \mathbf{P}_c = \tilde{d}_i$，唯一解出深度：
$$z_i(u, v) = \frac{\tilde{d}_i}{\mathbf{n}_c^T \mathbf{r}_c(u, v)}$$

> [!TIP]
> 数值稳定性处理：当相机射线与平面近似平行（$\mathbf{n}_c^T \mathbf{r}_c \approx 0$）时，对分母加入符号保持的小量 $\epsilon$（例如 $10^{-6}$），并在后续掩码中过滤 $z_i \notin [z_{\min}, z_{\max}]$ 的点。

将交点变换至声呐坐标系，得到精确 3D 坐标：
$$\mathbf{P}_s^i(u, v) = \mathbf{R}_{sc} \Big(z_i(u, v)\,\mathbf{r}_c(u, v)\Big) + \mathbf{t}_{sc} = \begin{bmatrix} X_s^i \\ Y_s^i \\ Z_s^i \end{bmatrix}$$

---

### 3.4 Step 3：真实球面正投影与双格式特征采样

直接对 $\mathbf{P}_s^i(u, v)$ 应用精确球面正投影，**完全不使用 $\cos\phi \approx 1$ 近似**：

$$d^i = \sqrt{(X_s^i)^2 + (Y_s^i)^2 + (Z_s^i)^2 + \epsilon}$$
$$\theta^i = \operatorname{atan2}(X_s^i,\; Z_s^i)$$
$$\phi^i = \operatorname{atan2}\!\left(Y_s^i,\; \sqrt{(X_s^i)^2 + (Z_s^i)^2 + \epsilon}\right)$$

根据网络前端声呐特征图 $\mathbf{F}_s$ 的表示形式，分两种情况计算 `grid_sample` 采样坐标：

#### 模式 1：极坐标声呐特征图 $\mathbf{F}_s^{\text{polar}}(d, \theta)$（推荐）
原始声呐回波本身位于极坐标网格，无极转笛卡尔插值失真，直接线性归一化至 $[-1, 1]$：
$$u_s^i = 2 \cdot \frac{\theta^i - \theta_{\min}}{\theta_{\max} - \theta_{\min}} - 1, \qquad v_s^i = 2 \cdot \frac{d^i - d_{\min}}{d_{\max} - d_{\min}} - 1$$

#### 模式 2：笛卡尔扇形声呐特征图 $\mathbf{F}_s^{\text{cart}}(x_{\text{img}}, z_{\text{img}})$
若沿用 SonarSweep 的笛卡尔扇形图输入（其中像素坐标由极坐标按 $x_{\text{img}} = d\sin\theta,\; z_{\text{img}} = d\cos\theta$ 展开得到），则真实球面点对应的精确采样坐标为：
$$\begin{bmatrix} x_{\text{img}}^i \\ z_{\text{img}}^i \end{bmatrix} = \begin{bmatrix} d^i \sin\theta^i \\ d^i \cos\theta^i \end{bmatrix} = \underbrace{\frac{\sqrt{(X_s^i)^2 + (Y_s^i)^2 + (Z_s^i)^2}}{\sqrt{(X_s^i)^2 + (Z_s^i)^2 + \epsilon}}}_{1 / \cos\phi^i} \begin{bmatrix} X_s^i \\ Z_s^i \end{bmatrix}$$

再按扇形图视野范围 $[x_{\min}, x_{\max}] \times [z_{\min}, z_{\max}]$ 归一化到 $[-1, 1]$ 进行双线性采样：
$$\mathbf{F}_{s \to c}^i(u, v) = \operatorname{GridSample}\!\big(\mathbf{F}_s,\; (u_s^i, v_s^i)\big)$$

> [!IMPORTANT]
> **与原版正交假设的精确数学关系**：
> 原版正交投影假设直接用 $(X_s^i, Z_s^i)$ 去采样笛卡尔扇形图；方法 B 精确补回了非线性的径向拉伸因子 $\frac{1}{\cos\phi^i}$，彻底消除了俯仰角引起的几何偏差。

---

### 3.5 Step 4：精确 3D 视锥掩码与俯仰角几何先验

#### 1. 精确物理视锥掩码（3D Frustum Validity Mask）
利用 Step 3 算出的真实 $(d^i, \theta^i, \phi^i)$，构造严格有效的 3D 掩码：
$$M_i(u, v) = \mathbb{I}\!\left(z_{\min} < z_i < z_{\max}\right) \cdot \mathbb{I}\!\left(d_{\min} \le d^i \le d_{\max}\right) \cdot \mathbb{I}\!\left(\theta_{\min} \le \theta^i \le \theta_{\max}\right) \cdot \mathbb{I}\!\left(\phi_{\min} \le \phi^i \le \phi_{\max}\right)$$

**双根歧义的天然解耦机制**：
对于陡峭平面（如竖直墙面），同一个声呐像素 $(d, \theta)$ 对应的两个真实交点（例如 $+\phi$ 与 $-\phi$）位于空间中不同高度，它们自然对应相机图像上的**两个不同像素** $(u_1, v_1)$ 和 $(u_2, v_2)$。二者分别从 $(d, \theta)$ 拉取声呐特征后，由相机侧的视觉纹理特征与 3D Cost Volume 上下文正则化共同判别真实表面位置，无需任何分枝求解逻辑。

#### 2. 俯仰角与波束能量先验编码（Beam-Pattern Aware Encoding）
真实声呐的垂直波束主瓣能量随 $|\phi|$ 增大而衰减。可将精确仰角编码为额外几何通道 $\mathbf{G}^i(u, v)$：
$$\mathbf{G}^i(u, v) = \Big[\tilde{\phi}^i,\; \cos\phi^i,\; w_{\text{beam}}(\phi^i),\; M_i(u, v)\Big]^T$$
其中归一化仰角 $\tilde{\phi}^i = \frac{\phi^i}{\phi_{\max}}$，高斯近似波束增益先验 $w_{\text{beam}}(\phi^i) = \exp\!\left(-\frac{(\phi^i)^2}{2\sigma_\phi^2}\right)$（或直接代入传感器标定的垂直波束方向图）。

---

### 3.6 Step 5：4D Cost Volume 构建与深度回归

将相机特征 $\mathbf{F}_c \in \mathbb{R}^{C_c \times H \times W}$、掩码加权后的采样声呐特征 $\tilde{\mathbf{F}}_{s \to c}^i = M_i \odot \mathbf{F}_{s \to c}^i \in \mathbb{R}^{C_s \times H \times W}$ 与几何先验 $\mathbf{G}^i \in \mathbb{R}^{4 \times H \times W}$ 沿通道维拼接，堆叠全部 $N$ 个候选平面构成 4D Cost Volume：
$$\mathbf{V} \in \mathbb{R}^{(C_c + C_s + 4) \times N \times H \times W}, \qquad \mathbf{V}[:, i, u, v] = \Big[\mathbf{F}_c(u,v);\; M_i(u,v)\cdot \mathbf{F}_{s \to c}^i(u,v);\; \mathbf{G}^i(u,v)\Big]$$

经 3D U-Net / 3D CNN 正则化网络输出每个像素在 $N$ 个平面上的概率分布 $P_i(u, v) = \operatorname{Softmax}_i\!\big(\mathbf{C}(i, u, v)\big)$，通过可微期望回归最终相机视角稠密深度图：
$$\hat{D}_c(u, v) = \sum_{i=1}^{N} P_i(u, v) \cdot z_i(u, v)$$

> [!TIP]
> **可选几何一致性损失**：除标准深度监督损失（如 Smooth-L1 / Scale-Invariant Log Loss）外，还可以将预测的 $\hat{D}_c(u, v)$ 反投影为 3D 点 $\hat{\mathbf{P}}_s(u, v)$，检查其真实球面仰角 $\hat{\phi}$ 是否落在 $[\phi_{\min}, \phi_{\max}]$ 内，并在声呐重叠区域施加声呐回波强度一致性约束。

---

## 4. PyTorch 核心实现参考

下面给出方法 B 的核心可微映射模块伪代码，可直接替换原版 SonarSweep 中的单应矩阵 Warp 模块：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExactSphericalWarper(nn.Module):
    """
    方法 B：基于真实球面声呐成像模型的逆向精确平面扫描 Warper
    支持极坐标 (polar) 与笛卡尔扇形图 (cartesian) 两种声呐特征表示
    """
    def __init__(
        self,
        d_range=(0.5, 10.0),
        theta_range=(-1.0472, 1.0472),   # 例如 [-60°, +60°]
        phi_range=(-0.1745, 0.1745),     # 例如 [-10°, +10°]
        cart_x_range=(-6.0, 6.0),
        cart_z_range=(0.0, 10.0),
        z_cam_range=(0.2, 15.0),
        sonar_mode="polar",              # "polar" 或 "cartesian"
        beam_sigma=0.12,                 # 波束方向图高斯标准差 (rad)
        eps=1e-6,
    ):
        super().__init__()
        self.d_min, self.d_max = d_range
        self.th_min, self.th_max = theta_range
        self.ph_min, self.ph_max = phi_range
        self.cx_min, self.cx_max = cart_x_range
        self.cz_min, self.cz_max = cart_z_range
        self.zc_min, self.zc_max = z_cam_range
        self.sonar_mode = sonar_mode
        self.beam_sigma = beam_sigma
        self.eps = eps

    def forward(self, sonar_feat, K_c, R_sc, t_sc, n_s, d_planes, cam_hw):
        """
        Args:
            sonar_feat: [B, C_s, H_s, W_s] 声呐特征图
            K_c:        [B, 3, 3] 相机特征图尺度下的内参矩阵
            R_sc:       [B, 3, 3] 相机系 -> 声呐系旋转矩阵
            t_sc:       [B, 3, 1] 相机系 -> 声呐系平移向量
            n_s:        [B, N, 3] 或 [1, N, 3] 候选平面单位法向量 (声呐系)
            d_planes:   [B, N]    候选平面到声呐原点的距离 d_i
            cam_hw:     (H_c, W_c) 相机特征图空间分辨率
        Returns:
            warped_feat: [B, C_s, N, H_c, W_c] 精确采样并掩码后的声呐特征体
            geo_prior:   [B, 4,   N, H_c, W_c] 几何先验 [norm_phi, cos_phi, beam_w, mask]
            z_planes:    [B, N, H_c, W_c]      每个候选平面对应的相机深度 z_i(u, v)
        """
        B, C_s, _, _ = sonar_feat.shape
        H_c, W_c = cam_hw
        N = d_planes.shape[1]
        device, dtype = sonar_feat.device, sonar_feat.dtype

        # 1. 构造相机像素齐次网格 [1, 3, H_c*W_c]
        yy, xx = torch.meshgrid(
            torch.arange(H_c, device=device, dtype=dtype),
            torch.arange(W_c, device=device, dtype=dtype),
            indexing="ij",
        )
        ones = torch.ones_like(xx)
        pix_hom = torch.stack([xx, yy, ones], dim=0).reshape(1, 3, -1)

        # 归一化相机射线 r_c = K_c^{-1} p_c -> [B, 3, HW]
        K_inv = torch.linalg.inv(K_c)
        rays_c = torch.bmm(K_inv, pix_hom.expand(B, -1, -1))

        # 2. 将候选平面转换到相机系: n_c = R_sc^T n_s, d_tilde = d_i - n_s^T t_sc
        # n_s: [B, N, 3]
        if n_s.shape[0] == 1 and B > 1:
            n_s = n_s.expand(B, -1, -1)
        n_c = torch.bmm(n_s, R_sc)                                    # [B, N, 3]
        d_tilde = d_planes - torch.bmm(n_s, t_sc).squeeze(-1)         # [B, N]

        # 3. 相机射线与平面求交: z_i = d_tilde / (n_c^T r_c) -> [B, N, HW]
        denom = torch.bmm(n_c, rays_c)                                # [B, N, HW]
        safe_denom = torch.where(
            denom.abs() < self.eps,
            torch.where(denom >= 0, torch.full_like(denom, self.eps), torch.full_like(denom, -self.eps)),
            denom,
        )
        z_i = d_tilde.unsqueeze(-1) / safe_denom                      # [B, N, HW]

        # 计算声呐系 3D 点: P_s = R_sc (z_i * r_c) + t_sc -> [B, N, 3, HW]
        P_c = z_i.unsqueeze(2) * rays_c.unsqueeze(1)                  # [B, N, 3, HW]
        P_s = torch.einsum("bij,bnjk->bnik", R_sc, P_c) + t_sc.unsqueeze(1)

        X_s = P_s[:, :, 0, :]                                         # [B, N, HW]
        Y_s = P_s[:, :, 1, :]
        Z_s = P_s[:, :, 2, :]

        # 4. 真实球面正投影 (无正交近似)
        r_xz = torch.sqrt(X_s * X_s + Z_s * Z_s + self.eps)
        d_s = torch.sqrt(X_s * X_s + Y_s * Y_s + Z_s * Z_s + self.eps)
        theta_s = torch.atan2(X_s, Z_s)
        phi_s = torch.atan2(Y_s, r_xz)

        # 5. 计算 [-1, 1] 采样网格
        if self.sonar_mode == "polar":
            u_norm = 2.0 * (theta_s - self.th_min) / (self.th_max - self.th_min) - 1.0
            v_norm = 2.0 * (d_s - self.d_min) / (self.d_max - self.d_min) - 1.0
        elif self.sonar_mode == "cartesian":
            # 精确补回 1 / cos(phi) 径向拉伸项: (d*sin(theta), d*cos(theta)) = (d/r_xz) * (X_s, Z_s)
            scale = d_s / r_xz
            x_img = X_s * scale
            z_img = Z_s * scale
            u_norm = 2.0 * (x_img - self.cx_min) / (self.cx_max - self.cx_min) - 1.0
            v_norm = 2.0 * (z_img - self.cz_min) / (self.cz_max - self.cz_min) - 1.0
        else:
            raise ValueError(f"Unsupported sonar_mode: {self.sonar_mode}")

        grid = torch.stack([u_norm, v_norm], dim=-1).reshape(B, N * H_c, W_c, 2)

        # 6. 可微双线性采样
        warped = F.grid_sample(
            sonar_feat,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )                                                             # [B, C_s, N*H_c, W_c]
        warped = warped.reshape(B, C_s, N, H_c, W_c)

        # 7. 精确 3D 物理视锥掩码与俯仰角几何先验
        valid_mask = (
            (z_i > self.zc_min) & (z_i < self.zc_max) &
            (d_s >= self.d_min) & (d_s <= self.d_max) &
            (theta_s >= self.th_min) & (theta_s <= self.th_max) &
            (phi_s >= self.ph_min) & (phi_s <= self.ph_max)
        ).to(dtype)

        norm_phi = (phi_s / max(abs(self.ph_min), abs(self.ph_max))).clamp(-1.0, 1.0)
        cos_phi = torch.cos(phi_s)
        beam_w = torch.exp(-0.5 * (phi_s / self.beam_sigma) ** 2)

        mask_4d = valid_mask.reshape(B, 1, N, H_c, W_c)
        warped = warped * mask_4d

        geo_prior = torch.stack(
            [norm_phi, cos_phi, beam_w, valid_mask], dim=1
        ).reshape(B, 4, N, H_c, W_c)
        z_planes = z_i.reshape(B, N, H_c, W_c)

        return warped, geo_prior, z_planes
```

### 工程性能优化提示
当相机-声呐刚体标定外参 $(\mathbf{R}_{sc}, \mathbf{t}_{sc})$、相机内参 $\mathbf{K}_c$ 以及候选平面集 $(\mathbf{n}_s, d_i)$ 固定时，上述 **Step 1 至 Step 4 的采样网格 `grid`、几何先验 `geo_prior` 和深度表 `z_planes` 均与图像内容无关**，可在初始化阶段**一次性离线预计算并缓存为张量缓冲区（buffer）**。推理阶段只需执行单次 `F.grid_sample`，运行开销与原版正交单应 Warp 完全持平。

---

## 5. 三种方案综合对比

| 评估维度 | 原版 SonarSweep（正交假设） | 方法 A（正向圆弧 $\cap$ 平面） | 方法 B（逆向精确球面投影） |
| :--- | :--- | :--- | :--- |
| 声呐投影模型 | 近似（$\cos\phi \approx 1$） | 精确球面模型 | **精确球面模型** |
| 宽垂直波束角精度 | 边缘存在 $d(1-\cos\phi)$ 错位 | 精确无错位 | **精确无错位** |
| 双根歧义处理 | 不存在（强行化弧为直） | 需显式维护双分支交点 | **天然解耦至不同相机像素** |
| 梯度/数值稳定性 | $\alpha \to 90^\circ$ 除零奇异 | 切点处 $\arcsin$ 导数爆炸 | **任意倾角无奇异、全程光滑** |
| 特征 Warp 方式 | 单应矩阵 + `grid_sample` | 非规则正向 Splatting | **直接 `grid_sample`（可预缓存）** |
| 仰角波束先验利用 | 无法直接获取真实 $\phi$ | 可获取，但伴随多根与空洞 | **逐像素逐平面精确注入 Cost Volume** |

---

## 6. 建议的消融实验设计（Ablation Study）

若将方法 B 用于实验验证或论文撰写，建议围绕以下四个维度设计对照实验：

1. **几何模型消融（核心验证）**：固定网络主干与候选平面参数，对比**正交单应 Warp** vs **方法 B 精确球面 Warp**。建议在仿真环境（如 HoloOcean / Stonefish / Gazebo）中扫描垂直波束开角 $12^\circ / 20^\circ / 30^\circ / 40^\circ$，重点观察大仰角区域和远距离边缘的 RMSE / AbsRel 改善幅度。
2. **声呐特征域对比**：对比方法 B 在 **Polar 极坐标特征图** 与 **Cartesian 笛卡尔扇形特征图** 上的精度差异，验证去除极转笛卡尔预插值是否能进一步保留远近距声学细节。
3. **掩码与仰角先验消融**：依次加入精确 $\phi \in [\phi_{\min}, \phi_{\max}]$ 视锥掩码与波束能量通道 $\mathbf{G}^i$，评估其对水下悬浮颗粒噪声、波束边缘伪影的抑制效果。
4. **候选平面族扩展验证**：利用方法 B 解除 $\alpha \neq 90^\circ$ 限制的优势，对比“单一倾角平面” vs “相机前向平行平面（$\alpha = 90^\circ$）” vs “水平+竖直混合平面”在包含竖直墙体/沉船/礁柱等复杂三维场景中的重建表现。
