# 近三年稀疏角 CBCT 重建 SCI 论文综述（3 区及以上）

> 检索时间：2026-11-19 ｜ 时间范围：2024–2026（部分延伸至 2023 底正式刊出）
> 主题：**稀疏角（sparse-view）/ 有限角（limited-angle）锥束 CT（CBCT）重建**
> 筛选标准：SCI 期刊，JCR 分区 Q1–Q3（对应中科院 1–3 区）

---

## 一、检索说明与方法

| 项目 | 内容 |
|---|---|
| 检索主题 | sparse-view / limited-angle / few-view CBCT reconstruction |
| 检索词（中英） | sparse-view CBCT、limited-angle CT、稀疏视角/有限角 锥束CT 重建、diffusion model、NeRF/神经衰减场、双域/多域重建 |
| 覆盖信源 | PubMed、ScienceDirect、IEEE Xplore、Google Scholar、DBLP、CNGBdb、arXiv |
| 时间范围 | 2024–2026 年正式发表（含部分 2023 底在线） |
| 分区口径 | JCR 分区为主，辅以中科院分区；**分区为近似值，建议以最新 JCR/中科院升级版为准** |

---

## 二、核心论文清单（CBCT 专用，Q1–Q3）

### 第一梯队：1 区 Top 期刊（IEEE TMI / Medical Image Analysis）

| # | 论文 | 期刊（年） | 方法核心 | DOI |
|---|---|---|---|---|
| 1 | **DeepSparse: A Foundation Model for Sparse-View CBCT Reconstruction**（Lin, Chen, Wang, Yang, Guo, Zhang, Li） | IEEE Trans. Medical Imaging (2026) | 首个稀疏 CBCT 重建**基础模型**，DiCE 双维跨尺度嵌入 + HyViP 混合视角采样预训练，8407 个 CT 子体积预训练，2 步微调 | 10.1109/TMI.2026.3674948 |
| 2 | **FDA-Recon: Feature and Data Alignment Reconstruction for Sparse-View CBCT**（Zhang, Wang, Wu, Hu, Lyu, Xi, Xu, Yang, Chen） | Medical Image Analysis (2025) | 物理驱动的仿真数据集对齐 + **Vision-LSTM** 无监督域自适应 | 10.1016/j.media.2025.103928 |
| 3 | **Geometry-Aware Attenuation Learning for Sparse-View CBCT Reconstruction**（Liu, Fang 等） | IEEE Trans. Medical Imaging (2025) | 几何感知编解码器，多视角 2D 特征反投影到 3D 体空间 + 3D CNN 解码，支持 5/10 视角 | 10.1109/TMI.2024.3473970 |
| 4 | **2V-CBCT: Two-Orthogonal-Projection Based CBCT Reconstruction and Dose Calculation for Radiation Therapy**（Zhang, Hu 等） | IEEE Trans. Medical Imaging (2025, 44(1)) | 双正交投影 CBCT 重建 + 剂量计算，真实投影数据 | — |

### 第二梯队：2 区期刊

| # | 论文 | 期刊（年） | 方法核心 | DOI |
|---|---|---|---|---|
| 5 | **VVBPNet: Deep learning model in view-by-view backprojection (VVBP) domain for sparse-view CBCT reconstruction**（Zhao, Du, Peng） | Biomedical Signal Processing and Control (2025) | 首个 **VVBP 域**深度学习模型，双注意力 Res-UNet + 内容-噪声互补学习，1/4、1/8、1/16 稀疏 | 10.1016/j.bspc.2024.107195 |
| 6 | **DLPVI: Deep learning framework integrating projection, view-by-view backprojection, and image domains**（Zhao, Du, Peng） | Computerized Medical Imaging and Graphics (2025) | 投影–VVBP–图像**三域联合**框架，Transformer 图像域精修，真实患者数据 | 10.1016/j.compmedimag.2025.102508 |
| 7 | **CR-SDM: Condition-refined score-based diffusion model with perceptual loss for limited-angle CBCT** | Biomedical Signal Processing and Control (2026) | 条件精炼**分数扩散模型**，小波变换 + 交叉注意力 + 感知损失 | S1746809426011857 |
| 8 | **Prior frequency guided diffusion model (PFGDM) for limited-angle CBCT**（Xie, Shao, Li, Zhang） | Physics in Medicine and Biology (2024) | 高频**先验频率引导扩散**模型，利用患者特异性 CT 先验（120°/90°/30°） | 10.1088/1361-6560/ad580d |
| 9 | **Cas-PRED: Cascaded Prior-based Residual Encoder-Decoder Network**（Gao, Zhang 等） | IEEE Trans. Instrumentation and Measurement (2024) | 级联先验残差编解码网络，全角度 CT 结果作先验 | 10.1109/TIM.2023.3335513 |
| 10 | **Cone-Beam CT Limited-Angle Reconstruction Using Planning CT-Guided Deep Diffusion Model**（Wu, Yang, Hu 等） | IEEE Trans. Instrumentation and Measurement (2025) | 计划 CT 引导的**深度扩散模型**，用于 IGRT 有限角重建 | 10.1109/TIM.2025.3568976 |
| 11 | **Deep residual network-based projection interpolation and post-processing for thoracic patient CBCT**（Lu, Zhang, Ren, Yin） | Medical Physics (2025, 52(7)) | 深度残差 U-Net **投影插值 + 后处理**，剂量降低 86%，真实患者投影 | PMID 40660879 |

### 第三梯队：3 区期刊

| # | 论文 | 期刊（年） | 方法核心 | DOI |
|---|---|---|---|---|
| 12 | **Deep Learning-Based Multi-View Projection Synthesis for Sparse-View CBCT in IGRT**（Zhao, Du, Peng） | Journal of Imaging Informatics in Medicine (2025) | 多视角投影合成，面向图像引导放疗 | — |
| 13 | **DE-NAF: Decoupled Neural Attenuation Fields for Sparse-View CBCT**（Zhao, Ding 等） | Pattern Analysis and Applications (2025) | 解耦神经衰减场，哈希编码 + 3D 特征网格分别建模骨与软组织 | 10.1007/s10044-025-01416-x |
| 14 | **JRM-ADM: Adaptive Diffusion Models for Sparse-View Motion-Corrected Head CBCT**（De Paepe, Bousse 等） | IEEE Trans. Radiation and Plasma Medical Sciences (2025) | 联合重建 + 运动估计 + **小波域自适应扩散**，稀疏视角头部 CBCT | 10.1109/TRPMS.2025.3637124 |

---

## 三、补充：高度相关的稀疏视角 CT 方法（方法可迁移，1 区）

以下论文技术路线与 CBCT 稀疏重建高度同源（研究对象为平行束/扇束 CT，但方法常用于 CBCT 场景），供方法参考：

| # | 论文 | 期刊（年） | 方法核心 | DOI |
|---|---|---|---|---|
| S1 | **CT-SDM: A sampling diffusion model for sparse-view CT reconstruction across various sampling rates**（Yang, Huang, Yang, Zhang） | IEEE TMI (2025, 44(6)) | 采样率可变的**采样扩散模型**，突破固定采样率泛化限制 | 10.1109/TMI.2025.… |
| S2 | **SWORD: Stage-by-Stage Wavelet Optimization Refinement Diffusion Model**（Xu, Lu, Huang, Wu, Liu） | IEEE TMI (2024, 43(10)) | 分阶段**小波域优化扩散**，低频生成 + 高频精修 | 10.1109/TMI.2024.3355455 |
| S3 | **CDDM: Mitigating data consistency induced discrepancy in cascaded diffusion models**（Chen, Hao, Guo, Xiao） | IEEE TMI (2025) | 级联扩散 + 数据一致性**偏差缓解**，潜空间/像素空间双阶段 | — |

---

## 四、方法分类与趋势分析

### 4.1 技术路线分布

| 技术路线 | 代表工作 | 特点 |
|---|---|---|
| **扩散/生成式模型** | CR-SDM、PFGDM、CT-SDM、SWORD、CDDM、JRM-ADM、Planning CT-Guided DDPM | 生成能力最强，处理极稀疏/有限角表现突出；代价是计算开销大、存在训练-采样偏差 |
| **神经隐式表征 / NeRF（神经衰减场）** | DE-NAF、FDA-Recon（部分）、FACT、ρ-NeRF、Geometry-Aware | 无需配对训练数据，逐例优化；支持 5–10 个极稀疏视角；早期收敛慢 |
| **双域 / 多域联合** | VVBPNet、DLPVI、FDA-Recon | 投影域 + 图像域（+ VVBP 域）联合，兼顾伪影抑制与细节保留 |
| **基础模型（Foundation Model）** | DeepSparse | 预训练-微调范式，跨解剖部位/扫描几何泛化，7.2M 参数、秒级重建 |
| **几何感知 / 反投影学习** | Geometry-Aware Attenuation Learning、2V-CBCT | 显式利用锥束几何，2D 特征反投影到 3D 空间 |
| **投影插值 / 后处理** | DRU projection interpolation、cGAN 校正 | 轻量、临床可部署，剂量降幅大 |

### 4.2 关键趋势

1. **从监督 CNN 走向生成式与基础模型**：2024 年以前以 U-Net/Res-UNet 双域方法为主，2024–2026 年扩散模型（分数模型、小波域扩散、条件扩散）与**首个稀疏 CBCT 基础模型（DeepSparse）**成为主流方向。
2. **极稀疏化（≤10 视角）成为研究焦点**：NeRF/神经衰减场与基础模型路线都在攻克 5–10 个投影的极稀疏场景。
3. **真实患者数据与临床可部署性受重视**：VVBPNet/DLPVI（真实患者 163+30+30 例）、Medical Physics 的投影插值（真实投影、剂量降 86%）均强调临床落地。
4. **物理一致性约束与生成先验的平衡**：多项研究指出，在数据极度缺失时生成先验价值大，但视角增多后应回归物理/优化约束。
5. **有限角（LA-CBCT）与运动校正**：IGRT 场景下 C 臂/直线加速器机械限制催生有限角重建（PFGDM、Planning CT-Guided DDPM、JRM-ADM）。

---

## 五、说明与建议

- **分区口径**：上表分区基于 JCR 近似值（IEEE TMI / Medical Image Analysis 为 1 区；Medical Physics / PMB / IEEE TIM / CMIG / BSPC 为 1–2 区；JIIM / PAA / TRPMS 为 2–3 区）。**正式使用前请以最新版 JCR 分区表或中科院分区升级版复核**，尤其 2025/2026 年新刊出的论文。
- **CBCT vs 泛 CT**：第三节补充论文研究对象为平行束/扇束 CT，非严格 CBCT，但方法与稀疏 CBCT 重建高度同源，按需引用。
- **未纳入**：纯会议论文（如 CBCTformer @ CISP-BMEI、CBCT-Pose @ ISBI）、中文核心期刊（如 FMA-Net @ 计算机应用研究）、尚未正式见刊的 arXiv 预印本（FACT、ρ-NeRF、DeepPriorCBCT 等）未计入正表。
- **扩展检索建议**：如需更全，可进一步用关键词 `sparse-view dental CBCT`、`4D-CBCT sparse`、`intraoperative CBCT sparse`、`C-arm CBCT limited-angle` 深挖，并用 Web of Science 精筛分区。

---

*报告由 WorkBuddy 深度研究模式生成，检索数据截至 2026-11-19。*
