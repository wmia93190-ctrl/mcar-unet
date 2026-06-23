# MCAR U-Net

本仓库公开论文中从“已裁剪好的 10 cm 股骨近端 ROI”开始的分割方法，不包含
RetinaNet、股骨头/小转子定位、尺度标定，也不负责从完整髋关节或骨盆片中裁剪 ROI。

模型以原始灰度和 CLAHE 增强图像组成双通道输入，输出背景、髓腔和皮质骨三类分割。
推理采用高斯加权滑窗融合。论文数据实际使用的后处理依次包括：面积/亮度加权保留两个
皮质连通域、填充皮质孔洞、限制髓腔位于左右皮质之间、保留最大髓腔连通域、对骨区执行
半径 10 像素的圆盘闭运算并填充封闭区域，最后以“填充骨区减去皮质”重建髓腔。
最终输出整段 10 cm ROI 以及四个 2.5 cm 分区的 MCAR：

```text
MCAR = 髓腔像素面积 / 皮质骨像素面积
```

## 安装

请先按照显卡和 CUDA 版本安装 PyTorch，然后执行：

```bash
python -m pip install -e .
```

## 数据目录

```text
DATA_ROOT/
├── images/case001.nrrd
└── labels/case001_label.nrrd
```

标签编码为：`0` 背景、`1` 髓腔、`2` 皮质骨。ROI 顶部应对应近端，图像行方向应由
近端指向远端，股骨干大致保持竖直。

## 训练

```bash
python train.py --data-root 数据目录 --output-dir checkpoints
```

如需仅使用论文明确报告的旋转、剪切和 gamma 增强，而不使用原训练脚本中的遮挡条及
皮质厚度扰动：

```bash
python train.py \
  --data-root 数据目录 \
  --disable-source-extra-augmentations
```

## 推理

仓库包含原始实现使用的约 22 MB 模型权重：
`checkpoints/best_unet_dual.pth`。

```bash
python infer.py \
  --input-dir ROI目录 \
  --weights checkpoints/best_unet_dual.pth \
  --output-dir outputs \
  --closing-radius 10
```

输出包括 NRRD 分割结果和 `mcar_results.csv`。

详细的方法边界见 [docs/METHOD_SCOPE.md](docs/METHOD_SCOPE.md)，公开前的检查事项见
[RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md)。

本项目仅供科研使用，不可直接用于临床诊断或治疗决策。

## 许可证与引用

代码采用 MIT 许可证：他人可以使用、修改和再发布，但必须保留版权和许可证声明，作者
不对软件使用后果提供担保。

论文目前仍在投稿和同行评审阶段，因此仓库中使用“manuscript under review, 2026”
作为临时引用，不填写尚不存在的期刊、卷期、页码或 DOI。论文正式发表后应更新引用。

论文当前 Methods 对上述形态学重建描述不完整。建议在修回或校样前补充
[docs/MANUSCRIPT_METHODS_CORRECTION.md](docs/MANUSCRIPT_METHODS_CORRECTION.md)
中的英文段落，使论文、代码和已报告数据保持一致。
