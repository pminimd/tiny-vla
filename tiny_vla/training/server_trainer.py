"""服务器 GPU 训练器 — 支持 AMP、DDP、warmup、归一化。"""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, random_split
from tqdm import tqdm

from tiny_vla.data.dataset import ToyPickPlaceDataset, collate_fn
from tiny_vla.models.tiny_vla import TinyVLA
from tiny_vla.training.normalizer import DatasetNormStats, compute_norm_stats
from tiny_vla.training.trainer import Trainer
from tiny_vla.utils.config import Config, resolve_device
from tiny_vla.utils.gpu import apply_hardware_overrides, resolve_profile


class ServerTrainer(Trainer):
    """面向 NVIDIA 服务器的增强训练器。

    特性:
      - 自动 GPU 档案 (4090 / A100 / H100)
      - AMP 混合精度 (bf16/fp16)
      - Linear warmup + cosine LR
      - 梯度累积
      - 多卡 DDP
      - 动作/本体归一化
    """

    def __init__(self, model: TinyVLA, config: Config, *, local_rank: int = -1):
        self.local_rank = local_rank
        self.is_distributed = local_rank >= 0
        self.is_main = (not self.is_distributed) or local_rank == 0

        # 硬件档案覆盖
        hw_profile = getattr(config, "hardware", None)
        profile_name = hw_profile.profile if hw_profile else "auto"
        if profile_name == "auto" or (hw_profile and hw_profile.auto_tune):
            resolved = resolve_profile(profile_name)
            apply_hardware_overrides(config, resolved)
            if self.is_main:
                print(f"GPU 档案: {resolved.name} | batch={resolved.batch_size} | precision={resolved.precision}")

        super().__init__(model, config)

        self.hw = getattr(config, "hardware", None)
        self.precision = self.hw.precision if self.hw else "fp32"
        self.grad_accum = self.hw.grad_accum_steps if self.hw else 1
        self.use_amp = self.precision in ("bf16", "fp16")
        self.amp_dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.precision == "fp16")
        self._accum_step = 0

        self.norm_stats: DatasetNormStats | None = None
        norm_path = getattr(config.data, "norm_stats_path", None)
        if norm_path and Path(norm_path).exists():
            self.norm_stats = DatasetNormStats.load(norm_path)

        # LR scheduler with warmup
        total_steps = self._estimate_total_steps()
        warmup = config.training.warmup_steps
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    self.optimizer, start_factor=0.01, end_factor=1.0, total_iters=max(warmup, 1)
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer, T_max=max(total_steps - warmup, 1)
                ),
            ],
            milestones=[warmup],
        )

        if self.is_distributed:
            self.model = DDP(self.model, device_ids=[local_rank])

        if self.hw and self.hw.compile_model and hasattr(torch, "compile") and not self.is_distributed:
            if self.is_main:
                print("启用 torch.compile ...")
            self.model = torch.compile(self.model)  # type: ignore[assignment]

    def _estimate_total_steps(self) -> int:
        ds = ToyPickPlaceDataset(
            root=self.config.data.dataset_path,
            chunk_size=self.config.model.action_expert.chunk_size,
            image_size=self.config.model.vision.image_size,
            proprio_dim=self.config.model.proprio.state_dim,
            action_dim=self.config.model.action_expert.action_dim,
        )
        steps_per_epoch = max(len(ds) // self.config.training.batch_size, 1)
        return steps_per_epoch * self.config.training.num_epochs

    def build_dataloader(self) -> tuple[DataLoader, DataLoader | None]:
        train_loader, val_loader = super().build_dataloader()
        pin = self.hw.pin_memory if self.hw else False

        if self.is_distributed:
            train_ds = train_loader.dataset
            sampler = DistributedSampler(train_ds, shuffle=True)
            train_loader = DataLoader(
                train_ds,
                batch_size=self.config.training.batch_size,
                sampler=sampler,
                num_workers=self.config.data.num_workers,
                collate_fn=collate_fn,
                pin_memory=pin,
                persistent_workers=self.config.data.num_workers > 0,
            )
        elif pin:
            train_loader.pin_memory = True
            if val_loader:
                val_loader.pin_memory = True

        return train_loader, val_loader

    def _normalize_batch(self, batch: dict) -> dict:
        if self.norm_stats is None:
            return batch
        batch = dict(batch)
        batch["proprio"] = self.norm_stats.proprio.normalize(batch["proprio"])
        batch["actions"] = self.norm_stats.actions.normalize(batch["actions"])
        return batch

    def train_step(self, batch: dict) -> float:
        batch = self._normalize_batch(batch)
        self.model.train()
        pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
        proprio = batch["proprio"].to(self.device, non_blocking=True)
        actions = batch["actions"].to(self.device, non_blocking=True)

        model = self.model.module if self.is_distributed else self.model

        with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
            output = model(
                pixel_values=pixel_values,
                texts=batch["instructions"],
                proprio_state=proprio,
                actions=actions,
            )
            assert output.loss is not None
            loss = output.loss / self.grad_accum

        self.scaler.scale(loss).backward()

        if (self._accum_step + 1) % self.grad_accum == 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.config.training.gradient_clip
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            self.scheduler.step()

        self._accum_step = (self._accum_step + 1) % self.grad_accum
        return loss.item() * self.grad_accum

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> float:
        model = self.model.module if self.is_distributed else self.model
        model.eval()
        total_loss = 0.0
        count = 0
        for batch in val_loader:
            batch = self._normalize_batch(batch)
            pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
            proprio = batch["proprio"].to(self.device, non_blocking=True)
            actions = batch["actions"].to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                output = model(
                    pixel_values=pixel_values,
                    texts=batch["instructions"],
                    proprio_state=proprio,
                    actions=actions,
                )
            total_loss += output.loss.item()
            count += 1
        return total_loss / max(count, 1)

    def train(self, output_dir: str | Path = "checkpoints") -> None:
        output_dir = Path(output_dir)
        if self.is_main:
            output_dir.mkdir(parents=True, exist_ok=True)

        self._accum_step = 0
        train_loader, val_loader = self.build_dataloader()

        # 计算并保存 norm stats
        if self.norm_stats is None and self.is_main:
            if self.is_main:
                print("计算归一化统计 ...")
            self.norm_stats = compute_norm_stats(train_loader)
            stats_path = output_dir / "norm_stats.json"
            self.norm_stats.save(stats_path)
            print(f"归一化统计已保存: {stats_path}")

        global_step = 0
        if self.is_main:
            print(f"设备: {self.device}")
            print(f"训练样本: {len(train_loader.dataset)}")
            print(f"精度: {self.precision} | 梯度累积: {self.grad_accum}")
            params = (self.model.module if self.is_distributed else self.model)
            if hasattr(params, "count_parameters"):
                p = params.count_parameters()
                print(f"参数量: total={p['total']:,}, trainable={p['trainable']:,}")

        for epoch in range(self.config.training.num_epochs):
            if self.is_distributed:
                train_loader.sampler.set_epoch(epoch)  # type: ignore[union-attr]

            epoch_loss = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}", disable=not self.is_main)

            for batch in pbar:
                loss = self.train_step(batch)
                epoch_loss += loss
                global_step += 1
                if self.is_main:
                    pbar.set_postfix(loss=f"{loss:.4f}", lr=f"{self.scheduler.get_last_lr()[0]:.2e}")

                if self.is_main and global_step % self.config.training.save_every == 0:
                    self._save(output_dir / f"step_{global_step}.pt")

            if self.is_main:
                avg = epoch_loss / len(train_loader)
                print(f"Epoch {epoch + 1} 训练 loss: {avg:.4f}")
                if val_loader:
                    val_loss = self.validate(val_loader)
                    print(f"Epoch {epoch + 1} 验证 loss: {val_loss:.4f}")

        if self.is_main:
            self._save(output_dir / "final.pt")
            print(f"训练完成 → {output_dir}")

    def _save(self, path: Path) -> None:
        model = self.model.module if self.is_distributed else self.model
        ckpt = {
            "model_state_dict": model.state_dict(),
            "config": self.config,
            "timestamp": time.time(),
        }
        if self.norm_stats:
            ckpt["norm_stats"] = {
                "proprio": {"mean": self.norm_stats.proprio.mean, "std": self.norm_stats.proprio.std},
                "actions": {"mean": self.norm_stats.actions.mean, "std": self.norm_stats.actions.std},
            }
        torch.save(ckpt, path)


def setup_distributed() -> int:
    """初始化 DDP，返回 local_rank。单卡时返回 -1。"""
    if "LOCAL_RANK" not in os.environ:
        return -1
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return local_rank
