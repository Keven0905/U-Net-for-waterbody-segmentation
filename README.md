# U-Net 水体分割

[论文](https://doi.org/10.3390/biomimetics10110732) · [实施计划、公式对照、假设与验证记录](IMPLEMENTATION.md)

## 环境

在仓库根目录使用 PowerShell 7。本机已安装 CUDA 版 PyTorch 的解释器如下。系统默认 python 没有安装 torch。

~~~powershell
$python = 'D:\condaData\envs_dirs\myenv\python.exe'
& $python -B -c "import torch; print(torch.__version__, torch.cuda.is_available())"
& $python -B -m unittest discover -s tests -v
~~~

在其他电脑上，将 $python 设置为对应 Python 3.11 解释器。先安装与显卡匹配的 torch 和 torchvision，再执行以下命令。requirements.txt 覆盖分割主流程。原仓库的标注转换、贝叶斯、ONNX 和视频工具有单独的可选依赖。

~~~powershell
& $python -m pip install -r requirements.txt
~~~

## 数据

默认目录为 VOCdevkit/VOC2007，JPEGImages 下的 jpg 与 SegmentationClass 下的 png 同名。水体用 1 或 255，背景用 0。命令仅重建图块坐标清单 patches.json。首次训练会自动生成缺失的清单，数据改变后需要手动重建。指定新数据时，生成和训练命令都传入相同的 --root 参数。

~~~powershell
& $python -B voc_annotation.py --seed 11
~~~

## 快速检查

以下命令使用真实数据，只跑少量批次。输出目录与正式训练隔离。默认加载预训练编码器，ResNet50 优先使用 model_data/resnet50-19c8e357.pth。缺少权重时会尝试下载，离线检查可追加 --no-pretrained。

~~~powershell
& $python -B train_joint.py --population 3 --generations 3 --epochs 1 --steps 1 --val-steps 1 --batches 1 2 --optimizer both --tune-loss --out runs/check
& $python -B predict.py --model runs/check/ensemble.json --image VOCdevkit/VOC2007/JPEGImages/tif1.jpg --output runs/check/mask.png
~~~

## 正式训练

联合模式默认搜索 4 × 20 × 5 = 400 个候选，每个候选训练 1 轮，随后每个分支从头训练 200 轮。每轮使用完整训练集和验证集。显存不足时可减小 --batches 和 --val-batch。不要把快速检查的 --steps 和 --val-steps 带入正式实验。重复使用同一 --out 会更新同名文件，请为不同实验指定独立目录。

~~~powershell
& $python -B train_joint.py --out runs/joint
~~~

| 入口或参数 | 用途 |
|---|---|
| train.py | 固定参数训练，预训练 ResNet50、Adam、Focal + Dice、增强注意力 |
| train_joint.py 或 train.py --mode joint | GA、ACO、PSO、AE 联合搜索，逐像素融合四组概率 |
| train_GA.py、train_ACO.py、train_pso.py、train_alpha.py | 相同训练条件下分别使用单一搜索算法 |
| --backbone resnet50 / vgg / densenet / mobilenet | 选择 ResNet50、VGG16、DenseNet121、MobileNetV2 |
| --optimizer adam / sgd | 固定优化器。搜索模式下可用 both 同时搜索优化器 |
| --loss ce 或 --loss focal | 选择分类损失，--beta 0 关闭 Dice，--no-attention 关闭注意力 |
| --lambda-cls、--beta | 指定分类损失与 Dice 系数，默认各 1 |
| --tune-loss | 进化搜索时同时优化两个损失系数 |
| --adapt-loss ga 或 --adapt-loss pso | 正式训练期逐轮调权，增加每轮计算开销 |
| --population、--generations、--trial-epochs | 每组种群大小、代数、每次候选训练轮数 |

固定参数和消融示例可分别运行。

~~~powershell
& $python -B train.py --backbone resnet50 --optimizer adam --out runs/resnet_adam
& $python -B train.py --no-attention --loss ce --beta 0 --out runs/ce
& $python -B train.py --no-attention --loss focal --beta 0 --out runs/focal
& $python -B train_pso.py --tune-loss --out runs/pso
~~~

## 推理和输出

每次训练保存 config.json、分支最佳权重及 ensemble.json。搜索模式另存 search.json、trial.json 和各组候选最佳权重。search.json 包含各代候选、验证 F1、阶段融合权重及最终选择。移动 ensemble.json 时要一起移动同目录下对应的 .pth。推理也支持直接指定本版本的单个 .pth。

~~~powershell
& $python -B predict.py --model runs/joint/ensemble.json --image VOCdevkit/VOC2007/JPEGImages/tif1.jpg --output runs/joint/tif1.png
~~~

PNG 保留原图尺寸，像素值是 0 和 1，普通看图软件中接近全黑。单独运行 get_miou.py --model runs/joint/ensemble.json --split test 才会评估测试集。旧版完整分割权重与新结构不兼容。train_bayes_loss.py 和本地旧实验脚本不属于上述流程。

## 参考项目

- [ggyyzm/pytorch_segmentation](https://github.com/ggyyzm/pytorch_segmentation)
- [bonlime/keras-deeplab-v3-plus](https://github.com/bonlime/keras-deeplab-v3-plus)
- [bubbliiiing/unet-pytorch](https://github.com/bubbliiiing/unet-pytorch)
