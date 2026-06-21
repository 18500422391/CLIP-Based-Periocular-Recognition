# 使用说明
## 环境说明
Python3.11

```pip install -r requirements.txt```安装该项目所需的Python库

## train.py使用
需要将数据集D_RR与train.py放置同一目录下，在该目录下启动终端，并输入如下指令：
```py
 python train.py --data_root D_RR
 ```
 若环境内没有CLIP相关模型，代码会先从github上下载对应模型，之后便开始训练模型。
 
 训练结束后，会在该路径下生成一个`checkpoint`文件其中保存了整个训练过程的ROC曲线与存储lora参数的文件。

 ## ui.py使用
 使用```python ui.py```运行该文件，会弹出窗口显示选择pt文件，选择由train.py生成的lora.pt文件，会进入界面。在界面上可以选择权重以及识别的两张图片。选择两张待识别图片，点击验证下面会显示是否为同一个人，并输出相似度分数。