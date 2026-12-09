# 魔方智能还原系统 · 方块向导

本课设为一次集成 YOLO-Pose 训练，CNN（ResNet）训练与强化学习（RL）的综合部署尝试。项目所使用的由团队拍摄与标注的图片训练集、最终权重和未训练权重等资源，均上传至此百度网盘。

**[百度网盘 · 魔方系统：训练集与权重](https://pan.baidu.com/s/16W9_bQ6Qk-NM9xq42ml10w?pwd=1234)**，提取码 **`1234`**。

从二阶或三阶魔方的六张照片开始，系统定位魔方面、识别贴纸颜色、检查状态，再把还原动作画成逐步播放的动画。上传前后均可单独替换照片。识别完成后，可以在网页旋转某一面或手动纠正一个格子的颜色。

![网页识别六面和色格预览](文档图片/六面识别与纠正.png)

![逐步动画及背面视角](文档图片/三维还原动画.png)

## 1. 从哪里开始

| 目的 | 网盘中需要的内容 | 操作 |
| --- | --- | --- |
| 运行网页、看动画 | `04_模型权重与训练日志/01_最终推理权重`，可选 `05_网页演示_三阶完整六面` | 先走下文的快速启动 |
| 练习标注或增加样本 | `01_YOLO_原图与可编辑标注` | 用 X-AnyLabeling 打开原图文件夹 |
| 复训 YOLO | `02_YOLO_240张训练集`，以及 `04` 中的官方 YOLO 底模 | 使用既有切分跑 YOLO26s-Pose |
| 复训颜色模型 | `03_CNN_色块训练资料` 的真实训练集和合成补充集 | 先训练六分类基线，再微调抗闪光版本 |
| 复训二阶 RL | 可选 `04` 中的随机初始化权重 | 训练脚本会自己生成打乱状态 |

目录结构如下。源代码采用中文目录，`outputs` 和 `data` 沿用脚本与网盘中的相对路径约定。

```text
魔方智能还原系统/
├─ 网页端/          本地 HTTP 服务、六面导入、纠色、动画和三阶求解
├─ 模型源码/        颜色网络、二阶状态转移、策略价值网络和搜索
├─ 训练脚本/        数据转换、三套训练入口、验证与六面命令行识别
├─ 标注配置/        X-AnyLabeling 导出所需的类别与关键点顺序
├─ 文档图片/        网页及标注示例
├─ requirements.txt
└─ README.md
```

## 2. 快速启动网页

推荐 Python **3.11**。在仓库根目录打开终端创建虚拟环境，然后安装 PyTorch 和依赖。以下以 CPU 版为例，装好 CUDA 版 PyTorch 的电脑也可运行，后端会自动检测 CUDA。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

在 macOS 或 Linux 上用 `source .venv/bin/activate` 激活环境。想用 NVIDIA 显卡训练，请根据本机驱动从 [PyTorch 安装页](https://pytorch.org/get-started/locally/)选 CUDA 对应的版本。本项目在 Python 3.11、PyTorch 2.11、torchvision 0.26、Ultralytics 8.4.155 下验证了网页推理。建议先用官方配套版本加载发布的检查点。

下载 `01_最终推理权重`。打开其中的 `dual_cube_system`，将其内部的 `outputs` 文件夹复制到当前仓库根目录。目录应包含这三个文件。

```text
outputs/
├─ yolo_pose/cube2_cube3_yolo26s_pose_300/weights/best.pt
├─ color_resnet34_flash.pt
└─ 2x2_policy_value.pt
```

```powershell
python "训练脚本/test_core.py"
python "网页端/server.py"
```

网页默认打开在 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。也可加 `--no-browser` 手动打开。终端按 `Ctrl+C` 停止。推理期间照片发送给本机进程，在内存中解码和处理。服务绑定本机回环地址。

### 用示例跑完一次

1. 网页切到三阶。想先了解动画时，点击「试用打乱示例」，它直接生成一个合法打乱状态。
2. 测试照片识别时，下载网盘里的「同一状态六面」，通过「导入文件夹」一次选择该文件夹。里面只有 `1.jpg` 到 `6.jpg`，依次是前、右、后、左、上、下。抗闪光回归例 `易错图.jpg` 单独存放，可用来替换底面。
3. 每张照片识别后检查格子的颜色和方向。点色格修改颜色，点旋转按钮调整朝向。点击「开始还原」，按照画面的亮边和两种视角转动实物。

用自己的魔方时，先选定前面和上边。六张照片中间只旋转整个魔方，保持内部打乱状态一致。拍完四个侧面后，上面照片的画面上边朝后，下面照片的画面上边朝前。网页左侧动画会示意如何拿魔方。保持四角都在画面里，尽量减少强反光、镜像和相邻面干扰。

## 3. 从像素到动作，系统如何工作

```mermaid
flowchart LR
    A[六个目标面的照片] --> B[YOLO-Pose 预测边框和四角]
    B --> C[OpenCV 透视校正和切格]
    C --> D[ResNet34 六色分类]
    D --> E[网页校正和状态合法性检查]
    E --> F[二阶策略价值网络和搜索]
    E --> G[三阶 cubejs 两阶段求解]
    F --> H[回放校验和三维动画]
    G --> H
```

### 3.1 YOLO-Pose 找到目标面和真实四角

类别 `face_2x2` 和 `face_3x3` 区分阶数。每个实例输出一个边框和四个有固定顺序的关键点。预测时按用户选择的阶数筛选目标面，用置信度选择候选框，然后检查关键点形状和面积。四个角点用于计算透视变换，目标面被拉正为 384 × 384 的正方形。边框的四个顶点无法代替倾斜的实际面角点。

切格时根据阶数得到 4 或 9 个色块，每格取中间区域，以减少黑缝和边框进入分类模型。

### 3.2 CNN 判断贴纸是哪一种颜色

每格转 RGB，缩放到 96 × 96 并用固定均值、标准差归一化，再批量送入 ResNet34。项目将原输出层替换为 6 个类别，按 `blue, green, orange, red, white, yellow` 排序。分类概率用 softmax 计算。它能帮助定位误判，但高概率也可能来自反光或裁剪错误，网页提供纠色入口。

抗闪光版本在基线上加了一个窄残差块，并混用真实色块、模拟眩光和合成色块微调。项目内原测试集上，基线为 208/209，新版为 209/209。对该测试集施加模拟闪光后分别是 43/209 和 173/209。模拟结果只反映这套扰动下的性能，真实光源和拍摄角度仍需单独验证。

### 3.3 二阶 RL 如何学习与求解

二阶状态用 24 个贴纸编号表示，面顺序为 `U/R/F/D/L/B`。因为二阶没有固定中心，本项目按白、红、绿、黄、橙、蓝映射到这六个面。网络用颜色嵌入、位置嵌入和残差 MLP，输出 18 个动作分数及一个估算剩余步数的价值。

训练环境知道每一个转动会如何置换贴纸。脚本从一个已经还原的魔方随机打乱，在线生成状态，并枚举 18 个下一状态。打乱深度逐步增加。目标网络估计下一状态的剩余步数，取最小值对应的动作作为策略训练目标。未完成状态的价值目标为 `1 + min(下一状态价值)`，完成态价值固定为 0。这一训练方式属于模型驱动的价值迭代。

推理依次尝试策略贪心、价值引导的束搜索和深度受限的双向 BFS，只有通过动作回放验证的解才返回。搜索有预算上限，困难状态可能需要更久或求解失败。

### 3.4 三阶求解与动画

三阶用六个中心块建立颜色到 `U/R/F/D/L/B` 的映射，并检查贴纸数、角块和棱块合法性。随后由浏览器 Web Worker 运行 cubejs 的 Kociemba 两阶段求解。浏览器逐步模拟动作序列并校验是否还原，动画会呈现正面和背面视角。三阶不需要加载 RL 权重。

## 4. 第一次用 X-AnyLabeling 标注

[打开 X-AnyLabeling 官方发布页](https://github.com/CVHub520/X-AnyLabeling/releases)，下载符合自己操作系统的版本。项目使用过 Windows CPU 版 **4.0.6**。不同版本的按钮名字可能略有差异，可对照 [官方使用指南](https://github.com/CVHub520/X-AnyLabeling/blob/main/docs/en/user_guide.md)。手工标四个点不需要下载预标注模型。

![同一个二阶目标面的一个矩形与四个关键点](文档图片/X-AnyLabeling四角标注.png)

1. 从网盘 `01_YOLO_原图与可编辑标注` 复制一个二阶或三阶目录到自己的工作区。原仓库的示例图和同名 JSON 可以一起打开。想从头学时另建目录，只复制 JPG。
2. 打开该图片目录。用 **矩形** 工具框住要识别的目标面，二阶标签用 `face_2x2`，三阶用 `face_3x3`。可见多个面时，先标你这一张照片要采集的目标面。
3. 用 **点** 工具落下四个角。标签依次为 `top_left`、`top_right`、`bottom_right`、`bottom_left`。从正对照片的读图方向确定左右和上下。矩形和四个点须使用同一个分组 ID，比如 `1`。
4. 保存后检查图像旁边生成的同名 JSON。重新打开一张确认点没有错位。遮住的角建议补拍，也要检查点标签是否重复。
5. 用软件的 YOLO Pose 导出功能选择本仓库的 `标注配置/pose_classes.yaml`。检查导出的 TXT 是否和 JPG 同名。每个对象的行有 17 个字段，由类别编号、4 个归一化框参数和 4 组 `x y 可见性` 构成。类别与角点顺序需保持一致。

也可以直接用 JSON 转换脚本。把二阶和三阶目录放在同一个 `raw_pose` 父目录下，文件名应能跨目录区分，同名 JSON 与 JPG 保持配对。历史发布数据里的二阶 `1 (93)`、`1 (120)` 和三阶 `2 (14)` 有缺点，严格转换前请在工作副本里修正或排除。重新拍摄时建议按拍摄批次划分，让相近场景少跨训练集与测试集。

```powershell
python "训练脚本/prepare_pose_dataset.py" --source-images raw_pose --output data/cube_face_pose_rebuilt
```

## 5. 从头复训三个模型

以下命令都在仓库根目录运行。网盘下载的不同目录按下文所列位置摆放。推荐把复训结果输出到单独目录，保留已经下载且能运行网页的发布权重。

### 5.1 训练 YOLO26s-Pose

将网盘的 `cube_face_pose_all_240` 放进 `data`，并从「官方预训练底模」将 `yolo26s-pose.pt` 放到仓库根目录。历史切分是训练 168、验证 36、测试 36。使用重新整理的数据时，将 `--data` 指到新生成的配置。

```powershell
python "训练脚本/train_pose.py" --data data/cube_face_pose_all_240/data.yaml --model yolo26s-pose.pt --epochs 300 --imgsz 960 --batch 8 --workers 0 --device 0 --patience 60 --name cube_pose_repro
```

使用 CPU 时把 `--device 0` 改为 `--device cpu`，训练会更慢。显存较少时可以先降 `--batch`。脚本会把模型检查点和曲线写到 `outputs/yolo_pose/cube_pose_repro`，筛选合适权重后才替换网页的 `best.pt`。

### 5.2 训练 ResNet34 颜色分类和抗闪光版本

将真实色块训练集解压到 `data/color`，应该看到按六种颜色分目录的 `train`、`val`、`test`。现有切分为 1025/202/209。同一原图的色块按来源分组，可防止相邻的格子同时进入训练集与测试集。

从原图自行制作颜色数据时，将 JPG 和 JSON 成对保存在 `raw_pose/二阶` 与 `raw_pose/三阶`，按下面的方式切图。第一次运行使用空的输出目录，第二次追加另一个阶数。

```powershell
python "训练脚本/prepare_color_patches.py" --source-images "raw_pose/二阶" --cube-type 2x2 --output data/color_review
python "训练脚本/prepare_color_patches.py" --source-images "raw_pose/三阶" --cube-type 3x3 --output data/color_review
```

打开 `contact_sheets` 审核网格是否切准。把每格小图按实际颜色复制到 `data/color_pool/blue` 等六个目录，保留小图文件名，简化它与 `manifest.csv` 的匹配。排除错误裁剪、无法确认颜色的反光格。再运行拆分脚本。使用网盘的正式切分时，可跳过切图、人工归类和拆分。

```powershell
python "训练脚本/prepare_color_dataset.py" --manifest data/color_review/manifest.csv --pool data/color_pool --output data/color
python "训练脚本/train_color.py" --data data/color --epochs 80 --batch-size 64 --output outputs/color_resnet34_scratch.pt
```

想比较 ImageNet 初始化时，可以在训练命令加 `--pretrained`，同时换一个输出文件名。网盘的 `resnet34-b627a593.pth` 可复制到 `outputs/torch_cache/checkpoints`，避免训练时重复下载。

最后把合成补充集放到 `data/color_flash_synthetic`，保留其 `train` 目录。也可以用随附脚本重新生成。已有网盘合成集时，跳过下一段。

```powershell
python "训练脚本/generate_color_patches.py" --out data/color_flash_synthetic --shades 80 --variants 3 --size 96 --p-flash .73 --p-dark .07 --p-cast .08 --margin-min -.16 --margin-max .06 --workers 6 --seed 52
```

```powershell
python "训练脚本/finetune_color_flash.py" --epochs 8 --seed 77 --output outputs/repro/color_resnet34_flash.pt
```

先看正常光和模拟闪光的验证分数，再用固定照片检查误判。项目保存了各轮训练日志。PyTorch、驱动、运行设备和随机性都会影响复训数值。

### 5.3 训练二阶策略价值网络

RL 只依赖模拟器。可以先验证状态置换，再做一小段训练验证环境。

```powershell
python "训练脚本/test_core.py"
python "训练脚本/train_2x2.py" --updates 40 --batch-size 16 --eval-interval 40 --eval-episodes 4 --output outputs/repro/2x2_smoke.pt
```

历史训练先运行到第 3,000 次更新，再从最后一次检查点续到第 10,000 次。下面使用独立的输出路径。控制台打印各打乱深度的评估结果，`_last.pt` 包含继续训练所需的优化器状态。固定种子有助于对照复训，新训练并不保证重现同样的最佳检查点。

```powershell
python "训练脚本/train_2x2.py" --updates 3000 --batch-size 128 --max-depth 11 --warmup-depth 2 --depth-stage-updates 300 --target-interval 100 --eval-interval 300 --eval-episodes 40 --output outputs/repro/2x2_policy_value.pt
python "训练脚本/train_2x2.py" --resume outputs/repro/2x2_policy_value_last.pt --updates 10000 --batch-size 128 --max-depth 11 --warmup-depth 2 --depth-stage-updates 300 --target-interval 100 --eval-interval 500 --eval-episodes 40 --output outputs/repro/2x2_policy_value.pt
```

## 6. 常见问题

| 现象 | 先检查 |
| --- | --- |
| 启动提示找不到权重 | 权重是否来自「最终推理权重」，以及 `outputs` 是否位于仓库根目录 |
| 验证集图片找不到 | 是否完整复制了 YOLO 数据集，`data.yaml` 是否就在 `images` 和 `labels` 的父目录 |
| 面框出来了，颜色整体错位 | 四个角点的顺序与位置、照片有没有镜像、网页是否需要旋转该面 |
| 反光导致绿或红被判成白 | 尝试均匀照明与重新拍摄，或在网页手动纠正对应格 |
| 贴纸数正确却还原失败 | 检查六面是否同一次打乱，确认上下照片方向，以及二阶配色是否与项目约定一致 |
| 没有 NVIDIA 显卡 | 安装 CPU 版 PyTorch，可以运行网页。完整训练预计更耗时 |

## 7. 许可与来源

项目团队自写的源码与说明使用 [MIT 许可证](LICENSE)。第三方依赖、预训练模型和其他第三方材料沿用各自的授权条款。

- YOLO-Pose 依赖 [Ultralytics](https://github.com/ultralytics/ultralytics)。该库及相关 YOLO 模型的许可应查阅 [Ultralytics 官方许可说明](https://www.ultralytics.com/license)。使用或再分发集成作品、YOLO 代码及权重时需遵守适用的第三方条款。
- ResNet34 使用 [Torchvision 实现](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet34.html)。ImageNet 初始化文件来自其公开模型库。
- 三阶求解使用 [cubejs](https://github.com/ldez/cubejs)，随仓库保留 [上游许可](网页端/package/LICENSE)。
- 标注工具是独立的 [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling)。按官方发布页面获取程序。
