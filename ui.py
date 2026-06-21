import sys
import os
import torch
import torch.nn.functional as F
from PIL import Image
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QLineEdit, QMessageBox,
    QGroupBox, QSlider, QDoubleSpinBox, QComboBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap

# 直接从训练文件导入模型和 LoRA 相关类（确保 __getattr__ 等代理方法生效）
from train_cross_device_ult import CLIPLoRAWithEyeCls


def build_inference_transform(clip_preprocess, image_size=256, crop_size=224):
    import torchvision.transforms as transforms
    test_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(crop_size),
        transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=1),  # 固定锐化
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    clip_norm = clip_preprocess.transforms[-1]  # CLIP 自带的归一化
    def transform(img):
        tensor = test_transform(img)
        tensor = clip_norm(tensor)
        return tensor.unsqueeze(0)  # 添加 batch 维度
    return transform


class ModelLoaderThread(QThread):
    finished = pyqtSignal(object, object)
    error = pyqtSignal(str)

    def __init__(self, model_path, clip_model_name, device):
        super().__init__()
        self.model_path = model_path
        self.clip_model_name = clip_model_name
        self.device = device

    def run(self):
        try:
            print(f"Loading CLIP model: {self.clip_model_name} ...")
            # 直接使用训练文件中的模型类
            model = CLIPLoRAWithEyeCls(
                model_name=self.clip_model_name,
                device=self.device,
                lora_r=64, lora_alpha=128, lora_dropout=0.1,
                target_modules=["out_proj", "c_fc", "c_proj"],
                use_rslora=True
            )
            model.to(self.device)
            model.eval()

            # 加载训练好的权重（仅包含 LoRA 参数或完整模型）
            if os.path.exists(self.model_path):
                state_dict = torch.load(self.model_path, map_location=self.device)
                model.load_state_dict(state_dict, strict=False)
                print(f"Loaded weights from {self.model_path}")
            else:
                raise FileNotFoundError(f"Model file not found: {self.model_path}")

            transform = build_inference_transform(model.preprocess)
            self.finished.emit(model, transform)
        except Exception as e:
            import traceback
            self.error.emit(traceback.format_exc())

# -------------------------- 主窗口 --------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("眼周识别系统")
        self.setMinimumSize(1000, 600)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.transform = None
        self.threshold = 0.7

        self.init_ui()
        self.ask_model_path()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # 模型状态栏
        self.status_label = QLabel("模型未加载")
        main_layout.addWidget(self.status_label)



        # 阈值调节区域
        thresh_group = QGroupBox("判定阈值调节")
        thresh_layout = QHBoxLayout()
        thresh_layout.addWidget(QLabel("相似度阈值:"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1.0)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setValue(self.threshold)
        self.threshold_spin.valueChanged.connect(self.update_threshold)
        thresh_layout.addWidget(self.threshold_spin)
        thresh_layout.addStretch()
        thresh_group.setLayout(thresh_layout)
        main_layout.addWidget(thresh_group)

        # 两个图片区域
        image_layout = QHBoxLayout()
        self.img_widgets = []
        for i in range(2):
            group = QGroupBox(f"图片 {i+1}")
            layout = QVBoxLayout()
            label_img = QLabel()
            label_img.setAlignment(Qt.AlignCenter)
            label_img.setMinimumSize(300, 300)
            label_img.setStyleSheet("border: 1px solid gray; background-color: #f0f0f0;")
            layout.addWidget(label_img)
            btn = QPushButton("选择图片")
            btn.clicked.connect(lambda checked, idx=i: self.select_image(idx))
            layout.addWidget(btn)
            info_label = QLabel("未选择图片")
            layout.addWidget(info_label)
            group.setLayout(layout)
            image_layout.addWidget(group)
            self.img_widgets.append({
                "label": label_img,
                "info": info_label,
                "path": None
            })
        main_layout.addLayout(image_layout)

        # 验证按钮及结果
        verify_btn = QPushButton("验证是否为同一人")
        verify_btn.clicked.connect(self.verify)
        main_layout.addWidget(verify_btn)

        self.result_label = QLabel("等待验证")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("font-size: 14pt; font-weight: bold;")
        main_layout.addWidget(self.result_label)

        self.similarity_label = QLabel("")
        main_layout.addWidget(self.similarity_label)

    def ask_model_path(self):
        selected_model = "ViT-B/16"
        model_path, _ = QFileDialog.getOpenFileName(
            self, "选择训练好的模型文件 (.pt)", "",
            "PyTorch模型 (*.pt);;所有文件 (*)"
        )
        if model_path:
            self.load_model(model_path, selected_model)
        else:
            QMessageBox.warning(self, "警告", "未选择模型文件，程序将退出。")
            sys.exit(1)

    def load_model(self, model_path, clip_model_name):
        self.status_label.setText("正在加载模型，请稍候...")
        self.loader_thread = ModelLoaderThread(model_path, clip_model_name, self.device)
        self.loader_thread.finished.connect(self.on_model_loaded)
        self.loader_thread.error.connect(self.on_model_error)
        self.loader_thread.start()

    def on_model_loaded(self, model, transform):
        self.model = model
        self.transform = transform
        self.status_label.setText(f"模型加载成功 (设备: {self.device})")

    def on_model_error(self, err_msg):
        QMessageBox.critical(self, "加载失败", f"模型加载出错:\n{err_msg}")
        self.status_label.setText("模型加载失败")
        self.model = None

    def update_threshold(self, value):
        self.threshold = value

    def select_image(self, idx):
        file_path, _ = QFileDialog.getOpenFileName(
            self, f"选择图片 {idx+1}", "",
            "图像文件 (*.png *.jpg *.jpeg *.bmp);;所有文件 (*)"
        )
        if file_path:
            self.img_widgets[idx]["path"] = file_path
            pixmap = QPixmap(file_path)
            pixmap = pixmap.scaled(300, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.img_widgets[idx]["label"].setPixmap(pixmap)
            self.img_widgets[idx]["info"].setText(os.path.basename(file_path))

    def verify(self):
        if self.model is None:
            QMessageBox.warning(self, "错误", "模型尚未加载完成，请稍后再试。")
            return

        paths = [self.img_widgets[i]["path"] for i in range(2)]
        if None in paths:
            QMessageBox.warning(self, "提示", "请先选择两张图片。")
            return

        try:
            img1 = Image.open(paths[0]).convert("RGB")
            img2 = Image.open(paths[1]).convert("RGB")

            tensor1 = self.transform(img1).to(self.device)
            tensor2 = self.transform(img2).to(self.device)

            with torch.no_grad():
                feat1 = self.model.encode_image(tensor1)
                feat2 = self.model.encode_image(tensor2)
                feat1 = F.normalize(feat1, dim=1)
                feat2 = F.normalize(feat2, dim=1)

            similarity = torch.dot(feat1[0], feat2[0]).item()
            is_same = similarity >= self.threshold
            result_text = "同一人" if is_same else "不同人"
            self.result_label.setText(f"判定结果: {result_text}")
            self.similarity_label.setText(f"相似度分数: {similarity:.4f}  (阈值: {self.threshold:.2f})")
        except Exception as e:
            QMessageBox.critical(self, "推理错误", f"处理图片时出错:\n{str(e)}")

# -------------------------- 启动应用 --------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())