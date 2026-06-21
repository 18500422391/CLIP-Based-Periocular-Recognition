import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from PIL import Image
from tqdm import tqdm
import argparse
from typing import List, Dict
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from collections import defaultdict


# ======================== LoRA 模块 ========================
class LoRALinear(nn.Module):
    def __init__(self, original_linear: nn.Linear, r: int, lora_alpha: int,
                 lora_dropout: float, use_rslora: bool = True):
        super().__init__()
        self.original_linear = original_linear
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / (r ** 0.5) if use_rslora else lora_alpha / r

        # 冻结原始 linear 参数
        self.original_linear.weight.requires_grad = False
        if self.original_linear.bias is not None:
            self.original_linear.bias.requires_grad = False

        in_features = original_linear.in_features
        out_features = original_linear.out_features
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout > 0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        result = self.original_linear(x)
        lora_out = self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return result + lora_out * self.scaling

    def __getattr__(self, name):
        # 对于未在 LoRALinear 中定义的属性，尝试从 original_linear 中获取
        if name == 'original_linear':
            # 防止递归调用
            return super().__getattr__(name)
        try:
            return getattr(self.original_linear, name)
        except AttributeError:
            return super().__getattr__(name)

    def __setattr__(self, name, value):
        # 当设置属性时，如果 LoRALinear 自身没有该属性，则设置到 original_linear 上
        if name in ('original_linear', 'r', 'lora_alpha', 'scaling', 'lora_A', 'lora_B', 'lora_dropout'):
            super().__setattr__(name, value)
        else:
            setattr(self.original_linear, name, value)

def apply_lora_to_model(model, target_modules: List[str], r: int,
                        lora_alpha: int, lora_dropout: float, use_rslora: bool = True):
    replaced = 0
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if any(t in module_name for t in target_modules):
                parent = model
                child_name = module_name
                if "." in module_name:
                    parent_path, child_name = module_name.rsplit(".", 1)
                    parent = model.get_submodule(parent_path)
                lora_linear = LoRALinear(module, r, lora_alpha, lora_dropout, use_rslora)
                setattr(parent, child_name, lora_linear)
                replaced += 1
                print(f"  LoRA applied to: {module_name}")
    if replaced == 0:
        print("  WARNING: No linear layers matched target_modules.")
        print("  Available linear layers:")
        for n, m in model.named_modules():
            if isinstance(m, nn.Linear):
                print(f"    {n}")
    else:
        print(f"  Total LoRA layers replaced: {replaced}")


# ======================== 数据集（Subject-Centric）========================
class SubjectCentricDataset(Dataset):
    def __init__(self, data_root: str, clip_preprocess, clip_type: str = "openai",
                 split: str = "train", use_erase: bool = True,
                 image_size: int = 256, crop_size: int = 224):
        self.data_root = data_root
        self.clip_preprocess = clip_preprocess
        self.clip_type = clip_type
        self.split = split
        self.use_erase = use_erase

               
        self.train_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomCrop(crop_size),
            transforms.RandomHorizontalFlip(p=0.5),

            # 专门增强低光/模糊图
            transforms.RandomAdjustSharpness(sharpness_factor=2.0, p=0.5),
            transforms.RandomEqualize(p=0.4),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05
            ),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=3)
            ], p=0.2),

            transforms.ToTensor(),
            # 归一化前做去噪/提亮
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        # self.test_transform = transforms.Compose([
        #     transforms.Resize(image_size),
        #     transforms.CenterCrop(crop_size),
        #     transforms.ToTensor(),
        # ])
        self.test_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(crop_size),
            # 测试阶段也增强清晰度
            transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
        ])
        self.erase_transform = transforms.RandomErasing(
            p=0.5, scale=(0.02, 0.1), ratio=(0.3, 3.3))

        split_dir = os.path.join(data_root, split)
        self.samples = []
        self.subject_to_indices: Dict[str, List[int]] = defaultdict(list)

        for subject_id in os.listdir(split_dir):
            subject_path = os.path.join(split_dir, subject_id)
            if not os.path.isdir(subject_path):
                continue
            for device in os.listdir(subject_path):
                device_path = os.path.join(subject_path, device)
                if not os.path.isdir(device_path):
                    continue
                for eye_side in os.listdir(device_path):
                    eye_path = os.path.join(device_path, eye_side)
                    if not os.path.isdir(eye_path):
                        continue
                    for ethnicity in os.listdir(eye_path):
                        eth_path = os.path.join(eye_path, ethnicity)
                        if not os.path.isdir(eth_path):
                            continue
                        for img_name in os.listdir(eth_path):
                            if img_name.lower().endswith((".png", ".jpg", ".jpeg")):
                                full_path = os.path.join(eth_path, img_name)
                                idx = len(self.samples)
                                self.samples.append({
                                    "path": full_path,
                                    "subject_id": subject_id,
                                    "device": device,
                                    "eye_side": eye_side,
                                    "eye_label": 0 if eye_side == "Left_eye" else 1,
                                    "ethnicity": ethnicity,
                                })
                                self.subject_to_indices[subject_id].append(idx)

        # 过滤样本数不足的 subject（训练时需要 >= 2 个样本才能配对）
        if split == "train":
            valid_subjects = {sid: indices for sid, indices in self.subject_to_indices.items()
                              if len(indices) >= 2}
            removed = len(self.subject_to_indices) - len(valid_subjects)
            if removed > 0:
                print(f"  移除 {removed} 个样本不足的 subject（< 2 样本）")
            self.subject_to_indices = valid_subjects

        self.all_subjects = sorted(self.subject_to_indices.keys())
        print(f"  {split} set: {len(self.samples)} images, "
              f"{len(self.all_subjects)} subjects, "
              f"avg {len(self.samples) / max(len(self.all_subjects), 1):.1f} imgs/subject")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        try:
            image = Image.open(sample["path"]).convert("RGB")
            if self.split == "train":
                image_tensor = self.train_transform(image)
                if self.use_erase:
                    image_tensor = self.erase_transform(image_tensor)
                image_tensor = self.clip_preprocess.transforms[-1](image_tensor)
            else:
                image_tensor = self.test_transform(image)
                image_tensor = self.clip_preprocess.transforms[-1](image_tensor)
        except Exception as e:
            print(f"Error loading {sample['path']}: {e}")
            image_tensor = torch.zeros(3, 224, 224)

        return {
            "image": image_tensor,
            "subject_id": sample["subject_id"],
            "subject_idx": self.all_subjects.index(sample["subject_id"]),
            "eye_label": torch.tensor(sample["eye_label"], dtype=torch.long),
            "device": sample["device"],
            "eye_side": sample["eye_side"],
            "ethnicity": sample["ethnicity"],
        }


# ======================== Subject Batch Sampler ========================
class SubjectBatchSampler(Sampler):
    def __init__(self, dataset: SubjectCentricDataset, batch_size: int,
                 samples_per_subject: int = 4):
        super().__init__(None)
        self.dataset = dataset
        self.batch_size = batch_size
        self.samples_per_subject = samples_per_subject
        self.subjects_per_batch = batch_size // samples_per_subject

        if batch_size % samples_per_subject != 0:
            raise ValueError(
                f"batch_size ({batch_size}) must be divisible by "
                f"samples_per_subject ({samples_per_subject})")
        
        

    def __iter__(self):
        subjects = list(self.dataset.subject_to_indices.keys())
        random.shuffle(subjects)

        for i in range(0, len(subjects), self.subjects_per_batch):
            batch_subjects = subjects[i:i + self.subjects_per_batch]
            if len(batch_subjects) < self.subjects_per_batch:
                continue  # 丢弃不完整的最后一批

            batch_indices = []
            for sid in batch_subjects:
                pool = self.dataset.subject_to_indices[sid]
                if len(pool) < self.samples_per_subject:
                    chosen = random.choices(pool, k=self.samples_per_subject)
                else:
                    chosen = random.sample(pool, self.samples_per_subject)
                batch_indices.extend(chosen)

            yield batch_indices

    def __len__(self):
        n_subjects = len(self.dataset.all_subjects)
        return n_subjects // self.subjects_per_batch


# ======================== SupCon Loss ========================
class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor):
        features = F.normalize(features, dim=1)
        batch_size = features.shape[0]
        device = features.device

        similarity = features @ features.T
        similarity = similarity / self.temperature

        label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
        positive_mask = label_eq.float()
        positive_mask.fill_diagonal_(0)

        exp_sim = torch.exp(similarity)
        exp_sim = exp_sim * (1 - torch.eye(batch_size, device=device))
        denom = exp_sim.sum(dim=1, keepdim=True)

        log_prob = similarity - torch.log(denom + 1e-8)
        pos_per_row = positive_mask.sum(dim=1)
        pos_per_row = torch.clamp(pos_per_row, min=1)

        mean_log_prob = (positive_mask * log_prob).sum(dim=1) / pos_per_row
        loss = -mean_log_prob.mean()
        return loss


# ======================== 模型（CLIP + LoRA + Eye Classifier）========================
class CLIPLoRAWithEyeCls(nn.Module):
    def __init__(self, clip_type: str = "openai", model_name: str = "ViT-B/32",
                 local_weight_path: str = None, device: str = "cuda",
                 lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.1,
                 target_modules: List[str] = None, use_rslora: bool = True):
        super().__init__()
        self.device = device
        self.clip_type = clip_type

        if target_modules is None:
            target_modules = ["out_proj", "c_fc", "c_proj"]

        import clip
        if local_weight_path and os.path.exists(local_weight_path):
            model, preprocess = clip.load(model_name, device=device,
                                          download_root=os.path.dirname(local_weight_path))
            if local_weight_path.endswith(".pt"):
                state_dict = torch.load(local_weight_path, map_location=device)
                model.load_state_dict(state_dict, strict=False)
        else:
            model, preprocess = clip.load(model_name, device=device)

        self.model = model.float()
        self.preprocess = preprocess

        for param in self.model.parameters():
            param.requires_grad = False

        apply_lora_to_model(self.model, target_modules, lora_r, lora_alpha,
                            lora_dropout, use_rslora)

        self.embed_dim = self.model.visual.output_dim

        self.eye_classifier = nn.Sequential(
            nn.Linear(self.embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        )

        self._print_trainable()

    def _print_trainable(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"  Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    def encode_image(self, image):
        return self.model.encode_image(image)

    def forward(self, image):
        feat = self.encode_image(image)
        eye_logits = self.eye_classifier(feat)
        return feat, eye_logits

    def get_parameter_groups(self, lr_backbone: float, lr_head: float):
        backbone_params = []
        head_params = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "eye_classifier" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ]


# ======================== 训练 ========================
def train_epoch(model, dataloader, optimizer, supcon_criterion, ce_criterion,
                device, cls_weight: float, grad_clip: float):
    model.train()
    total_supcon = 0.0
    total_cls = 0.0
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        images = batch["image"].to(device)
        subject_indices = batch["subject_idx"].to(device)
        eye_labels = batch["eye_label"].to(device)

        feat, eye_logits = model(images)
        supcon_loss = supcon_criterion(feat, subject_indices)
        cls_loss = ce_criterion(eye_logits, eye_labels)
        loss = supcon_loss + cls_weight * cls_loss

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_supcon += supcon_loss.item()
        total_cls += cls_loss.item()
        n = max(pbar.n, 1)
        pbar.set_postfix({
            "supcon": total_supcon / n,
            "cls": total_cls / n,
        })

    n_batches = len(dataloader)
    return total_supcon / n_batches, total_cls / n_batches


# ======================== 评估 ========================
def calculate_metrics(similarities, labels):
    fpr, tpr, thresholds = roc_curve(labels, similarities)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0

    threshold = thresholds[eer_idx]
    pred = (similarities >= threshold).astype(int)
    far = np.sum((pred == 1) & (labels == 0)) / max(np.sum(labels == 0), 1)
    frr = np.sum((pred == 0) & (labels == 1)) / max(np.sum(labels == 1), 1)
    hter = (far + frr) / 2.0
    acc = np.sum(pred == labels) / len(labels)
    roc_auc = auc(fpr, tpr)

    return {
        "HTER": hter, "EER": eer, "Accuracy": acc, "AUC": roc_auc,
        "FPR": fpr, "TPR": tpr, "Threshold": threshold,
    }


@torch.no_grad()
def evaluate_verification(model, dataloader, device, num_pairs: int = 20000,
                          protocols: Dict = None):
    model.eval()
    all_features = []
    all_subject_ids = []
    all_metadata = []

    for batch in tqdm(dataloader, desc="Extracting features"):
        images = batch["image"].to(device)
        feat, _ = model(images)
        feat = F.normalize(feat, dim=1)
        all_features.append(feat.cpu())
        all_subject_ids.extend(batch["subject_id"])
        all_metadata.extend([
            {"device": d, "eye_side": e}
            for d, e in zip(batch["device"], batch["eye_side"])
        ])

    all_features = torch.cat(all_features, dim=0)

    # 协议筛选
    if protocols is not None:
        keep = [i for i, m in enumerate(all_metadata)
                if all(m.get(k) == v for k, v in protocols.items())]
        if not keep:
            raise ValueError("No samples match protocols.")
        all_features = all_features[keep]
        all_subject_ids = [all_subject_ids[i] for i in keep]

    # 构建 subject -> indices 映射
    id_to_indices = defaultdict(list)
    for idx, sid in enumerate(all_subject_ids):
        id_to_indices[sid].append(idx)

    unique_ids = list(id_to_indices.keys())
    pairs = []
    labels = []

    for _ in range(num_pairs):
        if random.random() < 0.5:
            pid = random.choice(unique_ids)
            if len(id_to_indices[pid]) >= 2:
                i1, i2 = random.sample(id_to_indices[pid], 2)
                pairs.append((i1, i2))
                labels.append(1)
            else:
                pid1, pid2 = random.sample(unique_ids, 2)
                i1 = random.choice(id_to_indices[pid1])
                i2 = random.choice(id_to_indices[pid2])
                pairs.append((i1, i2))
                labels.append(0)
        else:
            pid1, pid2 = random.sample(unique_ids, 2)
            i1 = random.choice(id_to_indices[pid1])
            i2 = random.choice(id_to_indices[pid2])
            pairs.append((i1, i2))
            labels.append(0)

    similarities = []
    for i1, i2 in pairs:
        sim = torch.dot(all_features[i1], all_features[i2]).item()
        similarities.append(sim)

    metrics = calculate_metrics(np.array(similarities), np.array(labels))
    return metrics


# ======================== 主函数 ========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str,
                        default=r"D_RR")
    parser.add_argument("--clip_type", type=str, default="openai")
    parser.add_argument("--model_name", type=str, default="ViT-B/32")
    parser.add_argument("--local_weight", type=str, default=None)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--samples_per_subject", type=int, default=4,
                        help="每个 subject 在每个 batch 中的采样数 (K)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr_backbone", type=float, default=2e-5)
    parser.add_argument("--lr_head", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--cls_weight", type=float, default=0.3)
    parser.add_argument("--temperature", type=float, default=0.07,
                        help="SupCon 温度参数")
    parser.add_argument("--save_dir", type=str, default="./checkpoints/result")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no_erase", action="store_true")
    parser.add_argument("--no_rslora", action="store_true")
    parser.add_argument("--target_modules", nargs="+",
                        default=["out_proj", "c_fc", "c_proj"])
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Device: {args.device}")
    print(f"Batch size: {args.batch_size}, Samples/subject: {args.samples_per_subject}, "
          f"Subjects/batch: {args.batch_size // args.samples_per_subject}")

    print("\nLoading CLIP model...")
    model = CLIPLoRAWithEyeCls(
        clip_type=args.clip_type, model_name=args.model_name,
        local_weight_path=args.local_weight, device=args.device,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout, target_modules=args.target_modules,
        use_rslora=not args.no_rslora,
    )
    model.to(args.device)

    print("\nLoading datasets...")
    train_dataset = SubjectCentricDataset(
        data_root=args.data_root, clip_preprocess=model.preprocess,
        clip_type=args.clip_type, split="train", use_erase=not args.no_erase,
    )
    val_dataset = SubjectCentricDataset(
        data_root=args.data_root, clip_preprocess=model.preprocess,
        clip_type=args.clip_type, split="val", use_erase=False,
    )
    test_dataset = SubjectCentricDataset(
        data_root=args.data_root, clip_preprocess=model.preprocess,
        clip_type=args.clip_type, split="test", use_erase=False,
    )

    train_sampler = SubjectBatchSampler(
        train_dataset, args.batch_size, args.samples_per_subject)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=4, pin_memory=True)

    param_groups = model.get_parameter_groups(args.lr_backbone, args.lr_head)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=args.warmup_epochs)
    main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs - args.warmup_epochs)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, main_scheduler],
        milestones=[args.warmup_epochs])

    supcon_criterion = SupConLoss(temperature=args.temperature).to(args.device)
    ce_criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(args.device)

    train_supcon_losses = []
    train_cls_losses = []
    best_eer = 1.0
    patience_counter = 0

    protocols_list = [
        {"name": "SDPR_APPLE_Left",
         "filter": {"device": "APPLE", "eye_side": "Left_eye"}},
        {"name": "SDPR_APPLE_Right",
         "filter": {"device": "APPLE", "eye_side": "Right_eye"}},
        {"name": "SDPR_HUAWEI_Left",
         "filter": {"device": "HUAWEI", "eye_side": "Left_eye"}},
        {"name": "SDPR_HUAWEI_Right",
         "filter": {"device": "HUAWEI", "eye_side": "Right_eye"}},
        {"name": "SDPR_SAMSUNG_Left",
         "filter": {"device": "SAMSUNG", "eye_side": "Left_eye"}},
        {"name": "SDPR_SAMSUNG_Right",
         "filter": {"device": "SAMSUNG", "eye_side": "Right_eye"}},
         {"name": "SDPR_ZHANXUN_Left",
         "filter": {"device": "ZHANXUN", "eye_side": "Left_eye"}},
        {"name": "SDPR_ZHANXUN_Right",
         "filter": {"device": "ZHANXUN", "eye_side": "Right_eye"}},
    ]

    for epoch in range(args.epochs):
        print(f"\n{'=' * 50}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"LR: backbone={optimizer.param_groups[0]['lr']:.6f}, "
              f"head={optimizer.param_groups[1]['lr']:.6f}")

        supcon_loss, cls_loss = train_epoch(
            model,
            DataLoader(train_dataset, batch_sampler=train_sampler,
                       num_workers=4, pin_memory=True),
            optimizer, supcon_criterion, ce_criterion,
            args.device, args.cls_weight, args.grad_clip,
        )
        train_supcon_losses.append(supcon_loss)
        train_cls_losses.append(cls_loss)
        scheduler.step()

        print(f"  Train Loss - SupCon: {supcon_loss:.4f}, CLS: {cls_loss:.4f}")

        # 按协议评估
        for proto in protocols_list:
            metrics = evaluate_verification(
                model, val_loader, args.device,
                num_pairs=10000, protocols=proto["filter"],
            )
            print(f"  [{proto['name']:22s}] EER: {metrics['EER']:.4f}, "
                  f"HTER: {metrics['HTER']:.4f}, "
                  f"ACC: {metrics['Accuracy']:.4f}, AUC: {metrics['AUC']:.4f}")

        overall = evaluate_verification(
            model, val_loader, args.device, num_pairs=20000, protocols=None)
        print(f"  [Overall              ] EER: {overall['EER']:.4f}, "
              f"HTER: {overall['HTER']:.4f}, "
              f"ACC: {overall['Accuracy']:.4f}, AUC: {overall['AUC']:.4f}")

        if overall["EER"] < best_eer:
            best_eer = overall["EER"]
            lora_state = {k: v for k, v in model.state_dict().items() if "lora" in k}
            torch.save(lora_state, os.path.join(args.save_dir, "best_lora.pt"))
            print(f"  >> Saved best model (EER={best_eer:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping after {epoch + 1} epochs")
                break

    final_metrics = evaluate_verification(
        model, test_loader, args.device, num_pairs=20000, protocols=None)
    print(f"\n{'=' * 50}")
    print(f"Final Test Results:")
    print(f"  EER: {final_metrics['EER']:.4f}, HTER: {final_metrics['HTER']:.4f}")
    print(f"  ACC: {final_metrics['Accuracy']:.4f}, AUC: {final_metrics['AUC']:.4f}")

    # Loss 曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(train_supcon_losses) + 1)
    ax1.plot(epochs, train_supcon_losses, marker="o", color="b")
    ax1.set_title("SupCon Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.grid(True)
    ax2.plot(epochs, train_cls_losses, marker="o", color="r")
    ax2.set_title("Eye Classification Loss")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss"); ax2.grid(True)
    plt.tight_layout()
    loss_path = os.path.join(args.save_dir, "loss_curve.png")
    plt.savefig(loss_path, dpi=300, bbox_inches="tight")
    plt.close()

    # ROC 曲线
    plt.figure()
    plt.plot(final_metrics["FPR"], final_metrics["TPR"],
             label=f"ROC (AUC = {final_metrics['AUC']:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title("ROC Curve - Cross-Device Verification")
    plt.legend()
    plt.savefig(os.path.join(args.save_dir, "roc_curve.png"))
    plt.close()

    print(f"\nResults saved to {args.save_dir}")
    print("Training completed.")


if __name__ == "__main__":
    main()
