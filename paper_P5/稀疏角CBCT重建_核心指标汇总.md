# 稀疏角 CBCT 重建论文核心指标汇总（视角数 / PSNR / SSIM）

> 对应综述《稀疏角CBCT重建_近三年SCI论文综述.md》中的每一篇论文
> 检索时间：2026-11-19
> ⚠️ 说明：部分论文**摘要与公开信息未披露绝对 PSNR/SSIM 数值**（仅给相对提升或定性结论），已在表中明确标注「摘要未提供」。此类数值需查阅原文正文表格获取。

---

## 一、CBCT 专用论文（Q1–Q3）

| # | 论文（期刊, 年） | 视角数 / 稀疏设置 | PSNR | SSIM | 备注 |
|---|---|---|---|---|---|
| 1 | **DeepSparse**（IEEE TMI, 2026） | 预训练 6–24 投影；核心评测 **6 视角** | **30.22 dB**（LUNA16 胸部, 6 views） | **0.900**（89.96%） | 头/胸/腹增益 1–2 dB，盆/膝 3–4 dB；7.2M 参数，秒级重建 |
| 2 | **FDA-Recon**（Medical Image Analysis, 2025） | 稀疏视角（2 个真实 CBCT 系统：肺 + 猪腿） | 摘要未提供 | 摘要未提供 | 无监督域自适应，定性展示伪影抑制 |
| 3 | **Geometry-Aware Attenuation Learning**（IEEE TMI, 2025） | **5 / 10 / 20 视角** | **5 views: 27.48 ± 1.12 dB**；20 views: 31.44 dB | **5 views: 0.823 ± 0.028**；20 views: 0.891 | 牙科数据集；5 视角重建 <1 s |
| 4 | **2V-CBCT**（IEEE TMI, 2025） | **2 个正交投影** | 摘要未提供（正文图有） | 摘要未提供 | 视角 2→225 变化；>72 views 性能稳定，>48 views 误差基本不变 |
| 5 | **VVBPNet**（Biomed. Signal Process. Control, 2025） | **1/4、1/8、1/16** 稀疏采样 | 摘要仅给相对：1/8 **+0.3 dB**、1/16 **+0.6 dB** | 摘要仅给相对：1/8 **+0.005**、1/16 **+0.009** | 首个 VVBP 域模型，比较 14 个 SOTA |
| 6 | **DLPVI**（Computerized Medical Imaging and Graphics, 2025） | **1/8、1/16** 稀疏采样 | 摘要仅给相对（优于 15 个 SOTA） | 摘要仅给相对 | 投影–VVBP–图像三域联合 |
| 7 | **CR-SDM**（Biomed. Signal Process. Control, 2026） | 有限角（LA-CBCT）；49 患者（头 + 腹部） | 摘要未提供 | 摘要未提供 | 分数扩散 + 小波 + 感知损失 |
| 8 | **PFGDM**（Physics in Medicine and Biology, 2024） | **120° / 90° / 30°** 正交视角扫描 | PFGDM-A: **27.97 / 26.63 / 23.81 dB**；PFGDM-B: **28.20 / 26.68 / 23.72 dB** | PFGDM-A: **0.949 / 0.937 / 0.896**；PFGDM-B: **0.954 / 0.941 / 0.894** | 对应 120°/90°/30° 三档；30° 时 DiffusionMBIR 仅 19.61 dB / 0.807 |
| 9 | **Cas-PRED**（IEEE Trans. Instrum. Meas., 2024） | **[0°, 150°] 有限角** | **33.69 ± 0.90 dB** | **0.9557 ± 0.0029** | 级联先验残差编解码 |
| 10 | **Planning CT-Guided DDPM**（IEEE Trans. Instrum. Meas., 2025） | 有限角（LA-CBCT, IGRT） | 摘要未提供 | 摘要未提供 | 计划 CT 引导扩散模型 |
| 11 | **DRU 投影插值**（Medical Physics, 2025） | **76 / 98 / 136 投影**（半扇几何，从 680 提取） | 摘要未提供 | 摘要未提供 | 剂量降 **86%**，重建 ~15 s |
| 12 | **Multi-View Projection Synthesis**（J. Imaging Informatics in Medicine, 2025） | 稀疏视角（IGRT） | 摘要未提供 | 摘要未提供 | 多视角投影合成 |
| 13 | **DE-NAF**（Pattern Analysis and Applications, 2025） | 稀疏视角（VOLVIS / LIDC-IDRI 数据集） | 摘要未提供 | 摘要未提供 | 解耦神经衰减场（骨 + 软组织） |
| 14 | **JRM-ADM**（IEEE Trans. Radiation and Plasma Medical Sciences, 2025） | 稀疏视角（高度欠采样，头部 CBCT） | 相对 baseline **PSNR +>4 dB** | 相对 baseline **SSIM +0.10** | 联合重建 + 运动估计 + 小波域扩散；无绝对视角数 |

---

## 二、补充：高度相关泛 CT 方法（Q1，方法可迁移）

| # | 论文（期刊, 年） | 视角数 / 稀疏设置 | PSNR | SSIM | 备注 |
|---|---|---|---|---|---|
| S1 | **CT-SDM**（IEEE TMI, 2025） | 训练 60 投影；测试 **23–116 投影**（8 档采样率） | LDCT **40.61 ± 1.98 dB**；TCGA-KIRC **40.81 ± 1.53 dB** | LDCT **0.952**；TCGA-KIRC **0.966** | 单模型跨采样率泛化 |
| S2 | **SWORD**（IEEE TMI, 2024） | **60 / 90 / 120 / 180 视角** | 60: **38.49**；90: **41.27**；120: **42.49**；180: **45.08 dB** | 60: **0.9778**；90: **0.9862**；120: **0.9895**；180: **0.9941** | AAPM Challenge 数据 |
| S3 | **CDDM**（IEEE TMI, 2025） | 稀疏视角 | 摘要未提供 | 摘要未提供 | 级联扩散 + 数据一致性偏差缓解 |

---

## 三、横向对比要点（仅列有绝对数值的论文）

| 论文 | 视角数 | PSNR (dB) | SSIM | 说明 |
|---|---|---|---|---|
| SWORD (TMI'24) | 60 | 38.49 | 0.978 | 泛 CT，AAPM |
| CT-SDM (TMI'25) | 60（训练） | 40.61 | 0.952 | 泛 CT，LDCT |
| Cas-PRED (TIM'24) | 150° 有限角 | 33.69 | 0.956 | LA-CBCT |
| Geometry-Aware (TMI'25) | 5 | 27.48 | 0.823 | 极稀疏 CBCT |
| Geometry-Aware (TMI'25) | 20 | 31.44 | 0.891 | 极稀疏 CBCT |
| DeepSparse (TMI'26) | 6 | 30.22 | 0.900 | 极稀疏 CBCT 基础模型 |
| PFGDM-A (PMB'24) | 120° | 27.97 | 0.949 | LA-CBCT |
| PFGDM-B (PMB'24) | 120° | 28.20 | 0.954 | LA-CBCT |

> **注意**：不同论文在**数据集、视角定义（角度 vs 投影数）、几何（平行束/扇束/锥束）、噪声水平**上差异很大，PSNR/SSIM **不可直接横向比较**，仅作量级参考。跨论文比较应回到各自原文的同数据集对照实验。

---

## 四、说明

1. **视角数口径不一**：有的用「投影数量」（如 5、6、60、98），有的用「稀疏比例」（1/4、1/8、1/16），有的用「扫描角度范围」（120°、90°、30°、150°）。表中均按论文原始表述标注。
2. **「摘要未提供」的论文**（FDA-Recon、2V-CBCT、CR-SDM、DLPVI、VVBPNet、Planning CT-Guided DDPM、DRU、Multi-View Projection Synthesis、DE-NAF、CDDM 的绝对数值）需下载原文，正文「Results / Table」部分可查到完整 PSNR/SSIM 表格。
3. **SSIM 单位**：DeepSparse 原文 SSIM 以百分制报出（89.96 = 0.8996），其余论文均为 0–1 小数。

*报告由 WorkBuddy 深度研究模式生成，检索数据截至 2026-11-19。*
