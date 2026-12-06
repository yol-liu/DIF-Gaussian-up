# DIF-Gaussian 概率模型整体网络架构

> 对应当前实验配置：`gt_cvae` 模式 + FBP prior（`prob-gt-cvae-pyramid-fbp128-128.yaml` / `prob-gt-cvae-pyramid-128.yaml`），
> `global_dim=128`、金字塔特征 `scales=[4,8,16]`、`film_init_std=0.05`、`free_bits=0.05`。
> 括号内为真实张量维度；`B`=batch，`K`=anchor 数（12³=1728），`N`=稠密查询点数。

## 1. 整体架构图

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 输入 C：稀疏视角投影 projs [B,6,1,H,W]          输入 GT 体素 [B,1,256³]（仅训练期 posterior 用）
        │                                              │
        ▼                                              ▼
┌─────────────────────────────┐              ┌──────────────────────┐
│ image_encoder (UNet)        │              │ GTEncoder (out=32)   │
│ · 逐视角共享权重             │              │ 全卷积+全局池化       │
│ · feats    256ch, stride 1  │              │ 尺寸无关(256³/128³)   │
│ · feats_ds 1024ch, stride16 │              └──────────┬───────────┘
│ · 金字塔特征 scales[4,8,16] │                         │ gt_global_feat [B,32]
└──────────────┬──────────────┘                         │
               │ feats_proj [B,6,256,H,W]               │
               ▼                                        │
   1728 个 anchor（12³ 网格, points_gs）                 │
   GeometryAdapter 投影到各视角取像素对齐特征            │
               │                                        │
               ▼                                        │
   MultiViewGeometryEncoder（金字塔多视角融合）          │
               │                                        │
               ▼                                        │
   anchor_feats p_feats [B,1024,1728]                   │
       │              │                                 │
       │              │ pooled = cat(mean(p_feats),     │
       │              │          角度覆盖描述 7 维)      │
       │              │        = [B,1031]               │
       │              │              └────────┬─────────┤
       │              │                       ▼         │
       │              │        ┌──────────────────────────────┐
       │              │        │ posterior_head               │
       │              │        │ BoundedGaussianHead          │
       │              │        │ 1031+32 → global_dim=128     │
       │              │        └──────────────┬───────────────┘
       │              │                       │ (μ_q, σ_q) [B,128]
       │              │                       ▼
       │              │              z ~ N(μ_q, σ_q)  ←重参数化采样
       │              │                       │
━━━━━━━│━━━━━━━━━━━━━━│━━━━━━━━━━━━━━━━━━━━━━━│━━━━━━━━━━━━━━━━━━━━━━━━━━━
 prior │ 分支（部署期唯一潜变量来源）            │
       │              │                       │
       │              │ pooled [B,1031]       │
       │              │      │                │
       │              │      ▼                │
       │              │ ┌─────────────────┐   │
       │              │ │ FBP 重建 128³   │   │   ← prior_fbp=true
       │              │ │ (锥束 FDK)      │   │
       │              │ └────────┬────────┘   │
       │              │          ▼            │
       │              │ ┌─────────────────┐   │
       │              │ │ GTEncoder       │   │   ← 与 posterior 同一个 encoder
       │              │ └────────┬────────┘   │
       │              │          │ fbp feat 32│
       │              └──────────┴────┬───────┘
       │                              ▼
       │              ┌──────────────────────────────┐
       │              │ prior_head                   │
       │              │ 1031+32=1063 → 128           │
       │              └──────────────┬───────────────┘
       │                             │ (μ_p, σ_p) [B,128]
       │                             ▼
       │                    z ~ N(μ_p, σ_p)   （部署期直接采样/MC 平均）
       │                             │
━━━━━━━│━━━━━━━━━━━━━━━━━━━━━━━━━━━━━│━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
       │                             ▼
       │              ┌──────────────────────────────────────────┐
       │              │ ★ FiLM（z 注入解码的唯一通路）            │
       │              │ net: Linear(128→256)→SiLU→Linear(256→512)│
       │              │ 输出 γ(z), β(z) 各 [B,256]               │
       │              │ 末层 N(0, film_init_std) 初始化          │
       │              └──────────────────────┬───────────────────┘
       │                                     │ f' = (1+γ(z))⊙f + β(z)
       ├──────────────┐                      │
       │              ▼                      │
       │   ┌────────────────────┐            │
       │   │ gs_feats_mlp       │            │
       │   │ 1024→256→256       │            │
       │   └─────────┬──────────┘            │
       │             ▼                       │
       │   gs_params['feats'] [B,256,1728] ──┴──► 调制后 feats [B,256,1728]
       │
       │   ┌────────────────────┐
       ├──►│ gs_params_mlp      │  几何头【不经过 FiLM，z 摸不到】
       │   │ 1024→256→10        │
       │   └─────────┬──────────┘
       │             ▼
       │   offsets [B,1728,3]（sigmoid 限幅）
       │   scales / rotation(四元数) → Cov、det、inv、log_det [B,1728,3,3]
       │             │
━━━━━━━│━━━━━━━━━━━━━│━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 解码  │             │            对 256³ 稠密查询点（volume_extent 409.6mm）
       ▼             ▼
 ① query_view_feats(feats_proj, max 融合)       → 视角特征 [B,256,N]
    （ctx_drop：训练期按 case 概率置零此路 → 强制走 z）
 ② query_gs：anchor 高斯核 KNN(k=3) 加权插值     → interp_feats [B,256,N]
    （用的是 ★FiLM 调制后的 f'）→ LeakyReLU
    （可选 z_point_proj：p_feats += W_z·z，零初始化加性注入）
 ③ cat([视角特征, 高斯插值]) → [B,512,N]
                │
                ▼
      ┌──────────────────┐
      │ PointDecoder     │  residual MLP（mid_ch*2=512 入口）
      └────────┬─────────┘
               ▼
      每点密度/衰减预测 → 组装成重建体素 [B,1,256³]

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 Loss = volume_nll(重建, GT; σ=0.1)  +  β(t) · KL_g( N(μ_q,σ_q) ‖ N(μ_p,σ_p) )
        β: warmup 500 步 → beta_final 2e-2      per-dim clamp_min(free_bits=0.05)
 训练：MC 采样多次 posterior z；部署：只看 C，z 全部来自 prior 分支
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

## 2. 三条信息流的分工

| 通路 | 内容 | 是否经过 z/FiLM |
|---|---|---|
| **几何流** | `gs_params_mlp` → offsets/scales/rotation → 协方差矩阵 | 否，纯确定性 |
| **外观流（anchor）** | `gs_feats_mlp` → feats [B,256,1728] → **FiLM 调制** → `query_gs` 高斯插值 | 是（唯一通路） |
| **证据流（dense point）** | `query_view_feats` 视角 max 融合 → 与插值特征拼接 → PointDecoder | 否（`z_point_proj` 开启时才加性注入） |

设计意图：**确定性主干负责"这个 case 长什么样"（几何+结构），z 通过 FiLM 负责"在 C 信息不足处如何补"（外观/密度细节）**——训练时 posterior 从 GT 学细节，部署时 prior（pooled + FBP 粗重建）负责猜出这些细节。

## 3. FiLM 模块细节

定义于 `code/models/latent_np.py`（`FeatureFiLM` 类）：

```python
class FeatureFiLM(nn.Module):
    '''FiLM modulation: f' = (1 + γ(z)) ⊙ f + β(z).
    Last linear layer is zero-initialized so γ=0, β=0 ⇒ f'=f at init.'''
    def __init__(self, feat_dim, latent_dim, hidden_dim=None):
        hidden_dim = hidden_dim or max(latent_dim, feat_dim)
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, feat_dim * 2))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, feats, z):
        gamma, beta = self.net(z).chunk(2, -1)
        return (1.0 + gamma) * feats + beta
```

- 构造与初始化：`code/models/dense_probability.py` L110-112（末层权重重初始化为 `N(0, film_init_std)`）
- 核心调用点：`code/models/dense_probability.py` L218（`sample_state` 内，decode 之前）
- 逐通道仿射：256 个通道各有独立的 γ、β；末层零初始化保证起步时 z 只是确定性基线的微扰

## 4. 关键节点对应代码

| 节点 | 位置 |
|---|---|
| 共享主干 / anchor 融合 / GS 参数头 | `code/models/model.py` `encode_projs`（L126-241） |
| 高斯插值解码 | `code/models/model.py` `forward_points`（L243-276） |
| context 编码 + pooled 拼接 | `code/models/dense_probability.py` `encode_context`（L136-143） |
| FBP prior 分支 | `code/models/dense_probability.py` `infer_prior`（L145-153） |
| GT posterior 分支 | `code/models/dense_probability.py` `infer_posterior`（L170-184） |
| z 采样 + FiLM + ctx_drop | `code/models/dense_probability.py` `sample_state`（L192-236） |
| 训练循环（MC 采样 + prior 部署分支） | `code/models/dense_probability.py` `forward`（L270-367） |
| Loss（volume_nll / KL_g / free_bits / β warmup） | `code/probabilistic_loss.py` |
| FBP 重建 | `code/models/fbp.py` |
| GT 编码器 | `code/models/gt_encoder.py` |

## 5. 诊断指标（监控 z 通路是否生效）

| 指标 | 含义 | 期望 |
|---|---|---|
| `film_residual_norm` | FiLM 调制残差大小 | 与 \|feat\| 相比有意义的占比 |
| `film_gamma_abs_mean` / `film_shift_abs_mean` | γ、β 平均幅度 | > 0 且随训练增长 |
| `shuffled_z_intervention_l1` | 交换两个 case 的 z 后输出变化 | 越大说明 decoder 越依赖 z |
| `q_g_std` / `p_g_std` | 后验/先验 σ（初始 0.5） | 偏离初始值，先验应学出 case 差异 |
| `KL_g_effective` | clamp free_bits 后的 KL | 脱离 floor（0.05×128=6.4） |
| `prior_mu_between_case_variance` | μ_p 的 case 间方差 | > 0，说明先验区分不同 case |
