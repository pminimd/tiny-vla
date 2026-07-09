"""训练器与损失函数。"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from tiny_vla.data.dataset import ToyPickPlaceDataset, collate_fn
from tiny_vla.models.tiny_vla import TinyVLA
from tiny_vla.utils.config import Config, resolve_device


class Trainer:
    """简洁的训练循环，注释清晰，便于初学者修改实验。

    训练目标: Flow Matching 速度场回归 (MSE loss)
    优化器:   AdamW + 梯度裁剪
    """

    def __init__(self, model: TinyVLA, config: Config):
        self.model = model
        self.config = config
        self.device = resolve_device(config.inference.device)

        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )

    def build_dataloader(self) -> tuple[DataLoader, DataLoader | None]:
        """构建训练/验证 DataLoader。"""
        ds = ToyPickPlaceDataset(
            root=self.config.data.dataset_path,
            chunk_size=self.config.model.action_expert.chunk_size,
            image_size=self.config.model.vision.image_size,
            proprio_dim=self.config.model.proprio.state_dim,
            action_dim=self.config.model.action_expert.action_dim,
        )

        train_size = int(len(ds) * self.config.data.train_split)
        val_size = len(ds) - train_size
        if val_size > 0:
            train_ds, val_ds = random_split(ds, [train_size, val_size])
        else:
            train_ds, val_ds = ds, None

        train_loader = DataLoader(
            train_ds,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=self.config.data.num_workers,
            collate_fn=collate_fn,
        )
        val_loader = None
        if val_ds is not None:
            val_loader = DataLoader(
                val_ds,
                batch_size=self.config.training.batch_size,
                shuffle=False,
                num_workers=self.config.data.num_workers,
                collate_fn=collate_fn,
            )
        return train_loader, val_loader

    def train_step(self, batch: dict) -> float:
        """单步训练，返回 loss 值。"""
        self.model.train()
        pixel_values = batch["pixel_values"].to(self.device)
        proprio = batch["proprio"].to(self.device)
        actions = batch["actions"].to(self.device)

        output = self.model(
            pixel_values=pixel_values,
            texts=batch["instructions"],
            proprio_state=proprio,
            actions=actions,
        )

        assert output.loss is not None
        self.optimizer.zero_grad()
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.training.gradient_clip
        )
        self.optimizer.step()
        return output.loss.item()

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> float:
        """验证集平均 loss。"""
        self.model.eval()
        total_loss = 0.0
        count = 0
        for batch in val_loader:
            pixel_values = batch["pixel_values"].to(self.device)
            proprio = batch["proprio"].to(self.device)
            actions = batch["actions"].to(self.device)
            output = self.model(
                pixel_values=pixel_values,
                texts=batch["instructions"],
                proprio_state=proprio,
                actions=actions,
            )
            total_loss += output.loss.item()
            count += 1
        return total_loss / max(count, 1)

    def train(self, output_dir: str | Path = "checkpoints") -> None:
        """完整训练流程。"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        train_loader, val_loader = self.build_dataloader()
        global_step = 0

        print(f"设备: {self.device}")
        print(f"训练样本: {len(train_loader.dataset)}")
        params = self.model.count_parameters()
        print(f"参数量: total={params['total']:,}, trainable={params['trainable']:,}")

        for epoch in range(self.config.training.num_epochs):
            epoch_loss = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{self.config.training.num_epochs}")

            for batch in pbar:
                loss = self.train_step(batch)
                epoch_loss += loss
                global_step += 1
                pbar.set_postfix(loss=f"{loss:.4f}")

                if global_step % self.config.training.log_every == 0:
                    avg = epoch_loss / (pbar.n or 1)
                    pbar.set_description(f"Epoch {epoch + 1} | avg_loss={avg:.4f}")

                if global_step % self.config.training.save_every == 0:
                    self.save_checkpoint(output_dir / f"step_{global_step}.pt")

            avg_epoch_loss = epoch_loss / len(train_loader)
            print(f"Epoch {epoch + 1} 训练 loss: {avg_epoch_loss:.4f}")

            if val_loader is not None:
                val_loss = self.validate(val_loader)
                print(f"Epoch {epoch + 1} 验证 loss: {val_loss:.4f}")

        self.save_checkpoint(output_dir / "final.pt")
        print(f"训练完成，模型保存至 {output_dir}")

    def save_checkpoint(self, path: Path) -> None:
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "config": self.config,
                "timestamp": time.time(),
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path, config: Config | None = None) -> tuple[TinyVLA, Config]:
        """加载检查点。"""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = config or ckpt["config"]
        model = TinyVLA(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        return model, cfg
