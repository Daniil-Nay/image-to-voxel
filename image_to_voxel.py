"""Обучение и инференс модели "изображение -> воксельная 3D-модель".

Сделано по мотивам seminar_04/Image_to_Voxel.ipynb.

UNet-подобная сеть: 2D-энкодер (4 уровня; SE-attention на уровнях 1-2 и
пространственный self-attention на уровнях 3-4), мост в куб 4x4x4, затем
3D-декодер (ConvTranspose3d + skip-связи) и логиты воксельной сетки 64^3.
Лосс 0.6*BCE + 0.4*Dice, метрики IoU/Dice, экспорт в .stl через marching cubes.

Запуск:
    python image_to_voxel.py train --data_dir data_3dmodel --epochs 20
    python image_to_voxel.py infer --data_dir data_3dmodel --ckpt best.pt --index 0 --export_stl out.stl

Данные: пары <name>.png + <name>.stl в --data_dir. Если своих пар нет, можно
сгенерировать датасет из примитивов: python image_to_voxel.py synth. На 6 ГБ
VRAM ставьте --voxel_size 48/32 и --batch_size 2. Нужен trimesh.
"""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# Данные: меш в воксельную сетку
def load_mesh(mesh_path: Path):
    import trimesh

    mesh = trimesh.load(mesh_path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        if len(mesh.geometry) == 0:
            raise ValueError(f"Empty scene: {mesh_path}")
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
    return mesh


def mesh_to_voxel_grid(mesh_path: Path, grid_size: int = 64, pad: int = 2) -> np.ndarray:
    """Меш -> плотная воксельная сетка [grid_size^3] из 0/1 (заполненный объём)."""
    mesh = load_mesh(mesh_path).copy()

    verts = mesh.vertices
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-6)

    # нормируем в куб [0, grid_size-1-2*pad] с отступом pad
    verts = (verts - vmin) / span.max()
    scale = grid_size - 1 - 2 * pad
    mesh.vertices = verts * scale + pad

    vox = mesh.voxelized(pitch=1.0).fill()
    points = np.round(vox.points).astype(np.int32)

    grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)
    valid = np.all((points >= 0) & (points < grid_size), axis=1)
    points = points[valid]
    grid[points[:, 0], points[:, 1], points[:, 2]] = 1.0
    return grid


class ImageToVoxelDataset(Dataset):
    def __init__(self, pairs, voxel_size=64, image_size=128, cache_dir: Path | None = None):
        self.pairs = pairs
        self.voxel_size = voxel_size
        self.image_size = image_size
        self.cache_dir = cache_dir
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.pairs)

    def _cache_file(self, stl_path: Path) -> Path:
        return self.cache_dir / f"{stl_path.stem}_vox{self.voxel_size}.npy"

    def __getitem__(self, idx):
        img_path, stl_path = self.pairs[idx]

        img = Image.open(img_path).convert("L").resize((self.image_size, self.image_size))
        img = np.asarray(img, dtype=np.float32) / 255.0
        img = torch.from_numpy(img).unsqueeze(0)  # [1, H, W]

        if self.cache_dir is not None:
            cache_path = self._cache_file(stl_path)
            if cache_path.exists():
                vox = np.load(cache_path)
            else:
                vox = mesh_to_voxel_grid(stl_path, grid_size=self.voxel_size)
                np.save(cache_path, vox)
        else:
            vox = mesh_to_voxel_grid(stl_path, grid_size=self.voxel_size)

        vox = torch.from_numpy(vox).unsqueeze(0)  # [1, D, D, D]
        return img, vox


def collect_pairs(data_dir: Path):
    """Ищет пары <name>.png + <name>.stl в каталоге."""
    pairs = []
    for img_path in sorted(data_dir.glob("*.png")):
        stl_path = img_path.with_suffix(".stl")
        if stl_path.exists():
            pairs.append((img_path, stl_path))
    return pairs


# Модель
class ConvBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SEBlock2d(nn.Module):
    """Squeeze-and-Excitation: канальное внимание."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class SpatialSelfAttention2d(nn.Module):
    """Пространственный self-attention по H*W токенам (как в ViT-блоке)."""

    def __init__(self, channels: int, num_heads: int = 4, ffn_mult: int = 2):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        hid = channels * ffn_mult
        self.mlp = nn.Sequential(
            nn.Linear(channels, hid),
            nn.GELU(),
            nn.Linear(hid, channels),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        n = self.norm1(seq)
        seq = seq + self.attn(n, n, n, need_weights=False)[0]
        seq = seq + self.mlp(self.norm2(seq))
        return seq.transpose(1, 2).reshape(b, c, h, w)


class UNetLikeImageToVoxel(nn.Module):
    """2D-энкодер с attention -> мост -> 3D-декодер со skip-связями."""

    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8

        self.enc1 = ConvBlock2D(in_ch, c1)
        self.enc2 = ConvBlock2D(c1, c2)
        self.enc3 = ConvBlock2D(c2, c3)
        self.enc4 = ConvBlock2D(c3, c4)
        self.pool = nn.MaxPool2d(2)

        self.se1 = SEBlock2d(c1)
        self.se2 = SEBlock2d(c2)
        self.att3 = SpatialSelfAttention2d(c3, num_heads=4)
        self.att4 = SpatialSelfAttention2d(c4, num_heads=8)

        self.bridge = nn.Sequential(
            nn.Conv2d(c4, c4, 3, padding=1),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),  # -> [B, c4, 4, 4]
        )

        # 3D-декодер: 4x4x4, далее 8, 16, 32, 64 (при voxel_size=64)
        self.up1 = nn.ConvTranspose3d(c4, c3, 2, stride=2)
        self.dec1 = ConvBlock3D(c3, c3)
        self.up2 = nn.ConvTranspose3d(c3, c2, 2, stride=2)
        self.dec2 = ConvBlock3D(c2, c2)
        self.up3 = nn.ConvTranspose3d(c2, c1, 2, stride=2)
        self.dec3 = ConvBlock3D(c1, c1)
        self.up4 = nn.ConvTranspose3d(c1, c1, 2, stride=2)
        self.dec4 = ConvBlock3D(c1, c1)

        # проекции skip-связей (2D-карта в 3D-объём)
        self.skip3 = nn.Conv2d(c3, c3, 1)
        self.skip2 = nn.Conv2d(c2, c2, 1)
        self.skip1 = nn.Conv2d(c1, c1, 1)

        self.head = nn.Conv3d(c1, out_ch, 1)

    @staticmethod
    def _to_3d(feat2d: torch.Tensor, depth: int) -> torch.Tensor:
        """2D-карта [B,C,H,W] в 3D-объём [B,C,depth,depth,depth] (повтор по глубине)."""
        b, c, h, w = feat2d.shape
        x = F.adaptive_avg_pool2d(feat2d, depth)         # [B, C, d, d]
        x = x.unsqueeze(2).repeat(1, 1, depth, 1, 1)     # [B, C, d, d, d]
        return x

    def forward(self, x):
        e1 = self.se1(self.enc1(x))          # [B, c1, H,   W  ]
        e2 = self.se2(self.enc2(self.pool(e1)))   # [B, c2, H/2, W/2]
        e3 = self.att3(self.enc3(self.pool(e2)))  # [B, c3, H/4, W/4]
        e4 = self.att4(self.enc4(self.pool(e3)))  # [B, c4, H/8, W/8]

        b = self.bridge(e4)                  # [B, c4, 4, 4]
        d = b.unsqueeze(2).repeat(1, 1, 4, 1, 1)  # [B, c4, 4, 4, 4]

        d = self.dec1(self.up1(d) + self._to_3d(self.skip3(e3), 8))
        d = self.dec2(self.up2(d) + self._to_3d(self.skip2(e2), 16))
        d = self.dec3(self.up3(d) + self._to_3d(self.skip1(e1), 32))
        d = self.dec4(self.up4(d))
        return self.head(d)  # логиты [B, 1, 64, 64, 64]


# Лосс и метрики
def dice_loss_with_logits(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3, 4)
    num = 2 * (probs * targets).sum(dim=dims)
    den = probs.sum(dim=dims) + targets.sum(dim=dims) + eps
    return (1 - num / den).mean()


def combined_loss(logits, targets):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    dsc = dice_loss_with_logits(logits, targets)
    return 0.6 * bce + 0.4 * dsc


def iou_dice(pred_bin: np.ndarray, gt_bin: np.ndarray):
    inter = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()
    iou = inter / (union + 1e-8)
    dice = (2 * inter) / (pred_bin.sum() + gt_bin.sum() + 1e-8)
    return float(iou), float(dice)


# Train / Infer
def build_loaders(data_dir: Path, voxel_size: int, image_size: int, batch_size: int):
    pairs = collect_pairs(data_dir)
    if not pairs:
        raise SystemExit(
            f"Не найдено пар .png/.stl в {data_dir}. "
            f"Сгенерируйте игрушечный датасет: python image_to_voxel.py synth --data_dir {data_dir}"
        )
    idx = list(range(len(pairs)))
    random.shuffle(idx)
    split = max(int(0.9 * len(idx)), 1)
    train_pairs = [pairs[i] for i in idx[:split]]
    val_pairs = [pairs[i] for i in idx[split:]] or [pairs[idx[0]]]

    cache = data_dir / f"_voxel_cache_{voxel_size}"
    train_ds = ImageToVoxelDataset(train_pairs, voxel_size, image_size, cache)
    val_ds = ImageToVoxelDataset(val_pairs, voxel_size, image_size, cache)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=max(batch_size // 2, 1), shuffle=False, num_workers=0)
    return train_loader, val_loader, val_ds


def train(args):
    data_dir = Path(args.data_dir)
    train_loader, val_loader, _ = build_loaders(
        data_dir, args.voxel_size, args.image_size, args.batch_size
    )
    model = UNetLikeImageToVoxel(base=args.base).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val = float("inf")
    ckpt = Path(args.ckpt)
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    print(f"Device={DEVICE} VOXEL={args.voxel_size} IMG={args.image_size} "
          f"batch={args.batch_size} base={args.base}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tl = 0.0
        for imgs, vox in train_loader:
            imgs, vox = imgs.to(DEVICE), vox.to(DEVICE)
            opt.zero_grad()
            loss = combined_loss(model(imgs), vox)
            loss.backward()
            opt.step()
            tl += loss.item()
        tl /= max(len(train_loader), 1)

        model.eval()
        vl = 0.0
        iou_sum, dice_sum, n = 0.0, 0.0, 0
        with torch.no_grad():
            for imgs, vox in val_loader:
                imgs, vox = imgs.to(DEVICE), vox.to(DEVICE)
                logits = model(imgs)
                vl += combined_loss(logits, vox).item()
                pred = (torch.sigmoid(logits) > 0.5).cpu().numpy()
                gt = (vox > 0.5).cpu().numpy()
                for k in range(pred.shape[0]):
                    iou, dice = iou_dice(pred[k], gt[k])
                    iou_sum += iou
                    dice_sum += dice
                    n += 1
        vl /= max(len(val_loader), 1)
        iou_m, dice_m = iou_sum / max(n, 1), dice_sum / max(n, 1)

        if vl < best_val:
            best_val = vl
            torch.save({"state_dict": model.state_dict(),
                        "voxel_size": args.voxel_size,
                        "image_size": args.image_size,
                        "base": args.base}, ckpt)
        print(f"Epoch {epoch:02d}/{args.epochs} | train={tl:.4f} | val={vl:.4f} | IoU={iou_m:.4f} | Dice={dice_m:.4f}")
    print("Best checkpoint:", ckpt, "| best_val:", round(best_val, 4))


def infer(args):
    data_dir = Path(args.data_dir)
    ck = torch.load(args.ckpt, map_location=DEVICE)
    vsize = ck.get("voxel_size", args.voxel_size)
    isize = ck.get("image_size", args.image_size)
    base = ck.get("base", args.base)

    pairs = collect_pairs(data_dir)
    ds = ImageToVoxelDataset(pairs, vsize, isize, data_dir / f"_voxel_cache_{vsize}")
    model = UNetLikeImageToVoxel(base=base).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    img, gt = ds[args.index]
    with torch.no_grad():
        logits = model(img.unsqueeze(0).to(DEVICE))
        pred = (torch.sigmoid(logits)[0, 0].cpu().numpy() > args.threshold).astype(np.uint8)
    gt = gt[0].numpy().astype(np.uint8)

    iou, dice = iou_dice(pred, gt)
    print(f"Sample #{args.index} | IoU={iou:.4f} | Dice={dice:.4f} | voxels_pred={int(pred.sum())}")

    if args.export_stl:
        import trimesh
        from trimesh.voxel import ops as voxel_ops

        if pred.sum() == 0:
            print("Пустое предсказание, нечего экспортировать. Понизьте --threshold.")
            return
        mesh = voxel_ops.matrix_to_marching_cubes(pred.astype(bool), pitch=1.0)
        mesh.export(args.export_stl)
        print("Saved mesh:", args.export_stl)


def make_synthetic_dataset(args):
    """Генерирует игрушечные пары .png/.stl из примитивов, без внешних данных."""
    import trimesh

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    n = args.n
    for i in range(n):
        kind = i % 3
        if kind == 0:
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        elif kind == 1:
            mesh = trimesh.creation.box(extents=(1.5, 1.0, 1.0))
        else:
            mesh = trimesh.creation.cylinder(radius=0.6, height=1.6)
        name = f"obj_{i:03d}"
        mesh.export(data_dir / f"{name}.stl")

        # простой "рендер": силуэт проекции на плоскость XY
        pts = mesh.sample(20000)[:, :2]
        H = 128
        img = np.zeros((H, H), dtype=np.uint8)
        p = pts - pts.min(0)
        p = (p / (p.max() + 1e-6) * (H - 8) + 4).astype(int)
        img[p[:, 1], p[:, 0]] = 255
        Image.fromarray(img).save(data_dir / f"{name}.png")
    print(f"Создано {n} пар .png/.stl в {data_dir}")


def build_argparser():
    p = argparse.ArgumentParser(description="Image -> Voxel 3D")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data_dir", default="data_3dmodel")
    common.add_argument("--voxel_size", type=int, default=64)
    common.add_argument("--image_size", type=int, default=128)
    common.add_argument("--base", type=int, default=32, help="базовое число каналов (16/24/32)")

    pt = sub.add_parser("train", parents=[common])
    pt.add_argument("--epochs", type=int, default=20)
    pt.add_argument("--batch_size", type=int, default=4)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--ckpt", default="best_image_to_voxel.pt")
    pt.set_defaults(func=train)

    pi = sub.add_parser("infer", parents=[common])
    pi.add_argument("--ckpt", default="best_image_to_voxel.pt")
    pi.add_argument("--index", type=int, default=0)
    pi.add_argument("--threshold", type=float, default=0.4)
    pi.add_argument("--export_stl", default=None)
    pi.set_defaults(func=infer)

    ps = sub.add_parser("synth", parents=[common])
    ps.add_argument("--n", type=int, default=40)
    ps.set_defaults(func=make_synthetic_dataset)
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    args.func(args)
