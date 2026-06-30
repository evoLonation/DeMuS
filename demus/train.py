import sys
from typing import Any, Callable, Iterable, Iterator, Literal, Sized, cast, override
from dataclasses import dataclass, field
import dataclasses
from pathlib import Path
import cv2
from torch import Tensor, cdist, device, zeros_like
import torch.nn.functional as F
from jaxtyping import Float, jaxtyped, Int, Bool
from torch.utils.data.sampler import Sampler
import typer

from common.image_tool import aggregate_images
from data.background import BgMaskSampleBatch, MVTecADWithBgMask
from data.align import (
    AlignType,
    AlignedDataset,
    AlignedMVTecAD,
    AlignedSampleBatch,
    AlignedVisA,
)
from data.cached_impl import MPDD, BTech, RealIAD
from data.combine import CombinedDataset
from data.detection_dataset import (
    DetectionDataset,
    TensorSample,
    TensorSampleBatch,
)
from common.image import Image
from data.mixed import (
    MixedBatchSampler,
    MixedDataset,
    MixedSampleBatch,
)
from data.split import SplitVisA
from data.utils import ImageResize, ImageSize, RandomAffineConfig, Transform
from evaluator.sampler import SamplerMode, get_sampler_getter_by_name
from model.dinov3 import DINOv3VisionTransformer
from .model import InceptionVit, AdaptedModel
from .eval import DeMuSConfig, MuScDetector4
from evaluator.evaluation import (
    evaluate_namer,
    evaluation_detection,
)
from model.image_normalize import DINO_NORMALIZE
from train.loss import binary_dice_loss, focal_loss
from common import repro
from train.trainer import BaseTrainer, BaseTrainConfig
from common.utils import (
    NoneType,
    inject_func_parameters,
    inject_parameters,
    generate_call_signature,
    may_redirect_stdout_stderr,
    string_to_seed,
)
from train.checkpoint import StateMapper, TrainCheckpointState
import torch
from torch.utils.data import DataLoader
from data import MVTecAD, VisA, RealIADDevidedByAngle
from tqdm import tqdm


@dataclass
class TrainConfig(BaseTrainConfig):
    image_resize: int = 512
    stage: Literal["match", "identify"] = "match"
    residual: bool = False
    mlp: bool = False
    depthwise: bool = False
    bottleneck: bool = False
    match_candidate_size: int = 2
    match_focal_loss: bool = False
    identify_focal_loss: bool = False
    match_ce_loss: bool = False
    identify_ce_loss: bool = False
    ce_temperature: float = 0.1
    cls_token: bool = False
    cls_residual: bool = True
    fix_res_scale: bool = False
    init_res_scale: float = 0.1
    other_match_distance: bool = False
    dataset: list[Literal["mvtec", "visa", "visasplit"]] = field(
        default_factory=lambda: ["mvtec", "visa"]
    )
    feature_layers: list[int] | None = field(default_factory=lambda: [5, 11, 17, 23])
    affine: bool = True
    random_scale: tuple[float, float] | None = (0.8, 1.2)
    max_translate: int = 128
    match_align_categories: list[str] = field(default_factory=list)
    match_circle_categories: list[str] = field(default_factory=list)
    match_other_categories: list[str] = field(default_factory=list)
    identify_align_categories: list[str] = field(default_factory=list)
    identify_other_categories: list[str] = field(default_factory=list)
    max_degree_categories: dict[str, float] = field(default_factory=dict)
    data_seeds: list[int] | None = None


flag_mapper: dict[tuple[str, type], tuple[str, Callable[[Any], Any]]] = {
    ("resize", int): ("image_resize", lambda x: x),
    ("dataset", str): ("dataset", lambda x: x.split(",")),
    ("mlp", bool): ("mlp", lambda x: x),
    ("depthwise", bool): ("depthwise", lambda x: x),
    ("bottleneck", bool): ("bottleneck", lambda x: x),
    ("lr", float): ("lr", lambda x: x),
    ("n_ep", int): ("num_epochs", lambda x: x),
    ("m_candidate_r", int): ("match_candidate_size", lambda x: x),
    ("affine", bool): ("affine", lambda x: x),
    ("scale", str): ("random_scale", lambda x: tuple(map(float, x.split(",")))),
    ("m_focal", bool): ("match_focal_loss", lambda x: x),
    ("i_focal", bool): ("identify_focal_loss", lambda x: x),
    ("m_ce", bool): ("match_ce_loss", lambda x: x),
    ("i_ce", bool): ("identify_ce_loss", lambda x: x),
    ("ce_tau", float): ("ce_temperature", lambda x: x),
    ("cls_token", bool): ("cls_token", lambda x: x),
    ("cls_res", bool): ("cls_residual", lambda x: x),
    ("fix_res", bool): ("fix_res_scale", lambda x: x),
    ("res_scale", float): ("init_res_scale", lambda x: x),
    ("othermatchdistance", bool): ("other_match_distance", lambda x: x),
}


def fill_config_from_flags(
    config: TrainConfig, flags: dict[str, Any | NoneType]
) -> TrainConfig:
    for flag, value in flags.items():
        # if isinstance(value, NoneType):
        if value is None:
            continue
        if (flag, type(value)) not in flag_mapper:
            raise ValueError(f"Unsupported flag: {flag} with value type {type(value)}")
        member_name, parser = flag_mapper[(flag, type(value))]
        setattr(config, member_name, parser(value))
    return config


def inject_train_flags(func: Callable[..., Any]) -> Callable[..., Any]:
    return inject_parameters(
        **{flag: type_hint for (flag, type_hint) in flag_mapper.keys()}
    )(func)


def get_task_name(
    *,
    config: TrainConfig,
    all_residual: bool,
    residual_individual: tuple[bool, bool] | None,
    match_scale: int,
    only_identify: bool,
    all_other: bool,
    seed: int,
    suffix: str,
) -> str:
    name = "inception_new"
    if residual_individual is not None:
        name += f"_residualm{int(residual_individual[0])}i{int(residual_individual[1])}"
    elif all_residual:
        name += "_residual"
    if (
        residual_individual is not None or all_residual
    ) and config.init_res_scale != 0.1:
        name += f"_{config.init_res_scale}"
    if config.mlp:
        name += "_mlp"
    if config.depthwise:
        name += "_depthwise"
    if config.bottleneck:
        name += "_bottleneck"
    if only_identify:
        name += "_onlyidentify"
    if not config.affine:
        name += "_noaffine"
    if config.random_scale is not None:
        name += f"_s{config.random_scale[0]}-{config.random_scale[1]}"
    if match_scale != 1:
        name += f"_ms{match_scale}"
    if config.match_candidate_size != 2:
        name += f"_mc{config.match_candidate_size}"
    if all_other:
        name += "_allother"
    if config.match_focal_loss:
        name += "_mfocal"
    if config.identify_focal_loss:
        name += "_ifocal"
    if config.match_ce_loss:
        name += "_mce"
    if config.identify_ce_loss:
        name += "_ice"
    if (
        config.match_ce_loss or config.identify_ce_loss
    ) and config.ce_temperature != 0.1:
        name += f"_tau{config.ce_temperature}"
    if not config.other_match_distance:
        name += "_noothermatchdist"
    if config.cls_token:
        name += "_clstoken"
    if not config.cls_residual:
        name += "_noclsres"
    if config.fix_res_scale:
        name += "_fixres"
    name += f"_{','.join(config.dataset)}"
    if config.lr != 1e-4:
        name += f"_lr{config.lr}"
    if config.data_seeds is not None:
        name += "_dataseed"
    if config.image_resize != 512:
        name += f"_resize{config.image_resize}"
    if seed != 42:
        name += f"_s{seed}"
    if suffix:
        name += f"_{suffix}"
    return name


class DeMuSTrainer(BaseTrainer[TrainConfig, AdaptedModel]):
    base_dir: Path = Path("results/train_visa")
    model_type = AdaptedModel
    config_type = TrainConfig

    @classmethod
    def setup_model(cls, config: TrainConfig) -> AdaptedModel:
        model = AdaptedModel(
            device=device(config.device),
            output_layers=config.feature_layers,
            residual=config.residual,
            mlp=config.mlp,
            depthwise=config.depthwise,
            bottleneck=config.bottleneck,
            match_candidate_size=config.match_candidate_size,
            cls_token=config.cls_token,
            cls_token_residual=config.cls_residual,
            fix_res_scale=config.fix_res_scale,
            init_res_scale=config.init_res_scale,
        )
        for param in model.parameters():
            param.requires_grad = False
        for param in model.vision.get_trainable_parameters():
            param.requires_grad = True
        print("Trainable parameters:")
        print(f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        print([name for name, p in model.named_parameters() if p.requires_grad])
        print(f"No trainable parameters:")
        print(f"{sum(p.numel() for p in model.parameters() if not p.requires_grad):,}")
        return model

    @classmethod
    def setup_optimizer(
        cls, config: TrainConfig, model: AdaptedModel
    ) -> torch.optim.Optimizer:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.lr,
        )
        return optimizer

    def setup_other_components(self):
        if self.config.match_focal_loss and self.config.match_ce_loss:
            raise ValueError(
                "match_focal_loss and match_ce_loss cannot both be enabled."
            )
        if self.config.identify_focal_loss and self.config.identify_ce_loss:
            raise ValueError(
                "identify_focal_loss and identify_ce_loss cannot both be enabled."
            )

        datasets: list[DetectionDataset] = []
        if "mvtec" in self.config.dataset:
            mvtec = AlignedMVTecAD()
            datasets.append(mvtec)
        if "visa" in self.config.dataset:
            visa = AlignedVisA()
            datasets.append(visa)
        if "visasplit" in self.config.dataset:
            visasplit = SplitVisA()
            datasets.append(visasplit)

        if not datasets:
            raise ValueError(f"Unsupported dataset: {self.config.dataset}")

        if len(datasets) == 1:
            base_dataset = datasets[0]
        else:
            base_dataset = CombinedDataset(datasets)

        if self.config.stage == "match":
            categories = (
                self.config.match_align_categories
                + self.config.match_circle_categories
                + self.config.match_other_categories
            )
        else:
            assert self.config.stage == "identify"
            categories = (
                self.config.identify_align_categories
                + self.config.identify_other_categories
            )
        if not categories:
            raise ValueError("No valid categories to train.")
        print(f"Training categories: {categories}")
        # 注意：categories列表的顺序决定MixedBatchSampler中类别的顺序，影响训练效果
        base_dataset.filter_categories(categories)

        self.match_align_category_set = set(self.config.match_align_categories)
        self.match_circle_category_set = set(self.config.match_circle_categories)
        self.match_other_category_set = set(self.config.match_other_categories)
        self.identify_align_category_set = set(self.config.identify_align_categories)
        self.identify_other_category_set = set(self.config.identify_other_categories)
        self.base_dataset = base_dataset

    def get_dataloaders(self, epoch: int) -> tuple[
        TensorSample.Dataloader[TensorSampleBatch],
        TensorSample.Dataloader[TensorSampleBatch],
    ]:
        if self.config.data_seeds is not None:
            epoch_seed = self.config.data_seeds[epoch - 1]
        else:
            epoch_seed = repro.get_global_seed()
        seed_batch = epoch_seed + epoch * 3
        seed_pair_1 = epoch_seed + epoch * 3 + 1
        seed_pair_2 = epoch_seed + epoch * 3 + 2
        tmp_mixed_dataset = MixedDataset(
            self.base_dataset, Transform.create(resize=self.config.image_resize)
        )
        sampler_1_scale = MixedBatchSampler(
            tmp_mixed_dataset,
            seed_batch=seed_batch,
            seed_sample=seed_pair_1,
            batch_size=self.config.batch_size,
            category_random=True,
            normal=False,
        )
        sampler_2_scale = MixedBatchSampler(
            tmp_mixed_dataset,
            seed_batch=seed_batch,
            seed_sample=seed_pair_2,
            batch_size=self.config.batch_size,
            category_random=True,
            normal=False,
        )

        # 构造两个 scale 数组，使得同一对图像的 scale 一致
        category_scales_1: dict[str, list[float]] = {}
        category_scales_2: dict[str, list[float]] = {}
        if self.config.random_scale is not None:
            min_scale, max_scale = self.config.random_scale
            assert min_scale > 0 and max_scale > 0 and max_scale >= min_scale
            for category in self.base_dataset.get_categories():
                base_dataset = self.base_dataset
                if isinstance(base_dataset, CombinedDataset):
                    base_dataset = base_dataset.category_to_dataset[category]
                # todo: AlignedDataset 和 Transform 不兼容， 待重构
                if isinstance(base_dataset, AlignedDataset):
                    mapping = base_dataset._category_mappings[category]
                    base_size = base_dataset._base_dataset.get_data_size(
                        mapping.base_category
                    )
                    base_indices = mapping.indices
                else:
                    base_size = base_dataset.get_data_size(category)
                    base_indices = None
                scales_1 = [1.0] * base_size
                scales_2 = [1.0] * base_size
                generator = torch.Generator().manual_seed(
                    seed_batch + string_to_seed(category)
                )
                for idx_1, idx_2 in zip(
                    sampler_1_scale.get_category_sampler(category),
                    sampler_2_scale.get_category_sampler(category),
                ):
                    scale = (
                        torch.rand((), generator=generator).item()
                        * (max_scale - min_scale)
                        + min_scale
                    )
                    base_idx_1 = (
                        int(base_indices[int(idx_1)])
                        if base_indices is not None
                        else int(idx_1)
                    )
                    base_idx_2 = (
                        int(base_indices[int(idx_2)])
                        if base_indices is not None
                        else int(idx_2)
                    )
                    scales_1[base_idx_1] = scale
                    scales_2[base_idx_2] = scale
                category_scales_1[category] = scales_1
                category_scales_2[category] = scales_2

        sampler_1 = MixedBatchSampler(
            tmp_mixed_dataset,
            seed_batch=seed_batch,
            seed_sample=seed_pair_1,
            batch_size=self.config.batch_size,
            category_random=True,
            normal=False,
        )
        sampler_2 = MixedBatchSampler(
            tmp_mixed_dataset,
            seed_batch=seed_batch,
            seed_sample=seed_pair_2,
            batch_size=self.config.batch_size,
            category_random=True,
            normal=False,
        )

        transforms_1: dict[str, Transform] = {}
        transforms_2: dict[str, Transform] = {}
        for category in self.base_dataset.get_categories():
            max_degree = self.config.max_degree_categories.get(category)
            if max_degree is None:
                min_degree = -180.0
                max_degree = 180.0
            else:
                max_degree = abs(max_degree)
                min_degree = -max_degree
            affine1 = RandomAffineConfig(
                scale=(
                    category_scales_1[category]
                    if self.config.random_scale is not None
                    else None
                ),
                max_translate=self.config.max_translate,
                min_degree=min_degree,
                max_degree=max_degree,
                category=category,
                seed=seed_pair_1,
            )
            affine2 = RandomAffineConfig(
                scale=(
                    category_scales_2[category]
                    if self.config.random_scale is not None
                    else None
                ),
                max_translate=self.config.max_translate,
                min_degree=min_degree,
                max_degree=max_degree,
                category=category,
                seed=seed_pair_2,
            )
            origin_size = self.base_dataset.get_image_size(
                category, Transform.create(resize=self.config.image_resize)
            )
            patch_size = cast(AdaptedModel, self.model).get_vit().get_patch_size()
            center_crop = ImageSize(
                h=(origin_size.h // patch_size) * patch_size,
                w=(origin_size.w // patch_size) * patch_size,
            )
            transforms_1[category] = Transform.create(
                resize=self.config.image_resize,
                center_crop=center_crop,
                image_normalize=DINO_NORMALIZE,
                affine=affine1 if self.config.affine else None,
            )
            transforms_2[category] = Transform.create(
                resize=self.config.image_resize,
                center_crop=center_crop,
                image_normalize=DINO_NORMALIZE,
                affine=affine2 if self.config.affine else None,
            )

        mixed_dataset_1 = MixedDataset(self.base_dataset, transforms_1)
        mixed_dataset_2 = MixedDataset(self.base_dataset, transforms_2)
        dataloader_1 = TensorSample.get_dataloader(
            mixed_dataset_1,
            batch_sampler=sampler_1,
            num_workers=4,
        )
        dataloader_2 = TensorSample.get_dataloader(
            mixed_dataset_2,
            batch_sampler=sampler_2,
            num_workers=4,
        )
        return dataloader_1, dataloader_2

    @staticmethod
    def _to_3x3_batch(mat: Float[Tensor, "N 2 3"]) -> Float[Tensor, "N 3 3"]:
        N = mat.shape[0]
        mat3 = (
            torch.eye(3, device=mat.device, dtype=mat.dtype)
            .unsqueeze(0)
            .repeat(N, 1, 1)
        )
        mat3[:, :2, :] = mat
        return mat3

    def generate_debug_view(
        self,
        batch_1: MixedSampleBatch,
        batch_2: MixedSampleBatch,
        mat_ab: Float[Tensor, "N 2 3"],
        epoch: int,
        batch_i: int,
    ):
        assert (
            isinstance(batch_1, MixedSampleBatch)
            and isinstance(batch_1, BgMaskSampleBatch)
            and isinstance(batch_1, AlignedSampleBatch)
        ), f"Invalid batch type: {type(batch_1)}"
        assert (
            isinstance(batch_2, MixedSampleBatch)
            and isinstance(batch_2, BgMaskSampleBatch)
            and isinstance(batch_2, AlignedSampleBatch)
        ), f"Invalid batch type: {type(batch_2)}"
        image_views = []
        for img1, img2, mat in zip(batch_1.images, batch_2.images, mat_ab):
            img1 = (img1 - img1.min()) / (img1.max() - img1.min() + 1e-6)
            img2 = (img2 - img2.min()) / (img2.max() - img2.min() + 1e-6)
            img1 = Image.create(img1)
            img2 = Image.create(img2)
            img1_warp = cv2.warpAffine(
                img1.cv2(),
                mat.cpu().numpy(),
                img1.wh,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            image_views.extend([img1, img2, Image.create(img1_warp, is_cv2=True)])
        aggregate_images(image_views, cols=6, resize=256).save(
            Path(self.get_result_dir()) / "debug" / f"e{epoch}_b{batch_i:04d}.png"
        )
        bg_mask_views = []
        for bg_mask1, bg_mask2, mat in zip(batch_1.bg_masks, batch_2.bg_masks, mat_ab):
            bg_mask1 = Image.create(bg_mask1)
            bg_mask2 = Image.create(bg_mask2)
            bg_mask1_warp = cv2.warpAffine(
                bg_mask1.cv2(),
                mat.cpu().numpy(),
                bg_mask1.wh,
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0,),
            )
            bg_mask_views.extend(
                [bg_mask1, bg_mask2, Image.create(bg_mask1_warp, is_cv2=True)]
            )
        aggregate_images(bg_mask_views, cols=6, resize=256).save(
            Path(self.get_result_dir())
            / "debug"
            / f"e{epoch}_b{batch_i:04d}_bgmask.png"
        )
        mask_views = []
        for mask1, mask2, mat in zip(batch_1.masks, batch_2.masks, mat_ab):
            mask1 = Image.create(mask1)
            mask2 = Image.create(mask2)
            mask1_warp = cv2.warpAffine(
                mask1.cv2(),
                mat.cpu().numpy(),
                mask1.wh,
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0,),
            )
            mask_views.extend([mask1, mask2, Image.create(mask1_warp, is_cv2=True)])
        aggregate_images(mask_views, cols=6, resize=256).save(
            Path(self.get_result_dir()) / "debug" / f"e{epoch}_b{batch_i:04d}_mask.png"
        )

    @classmethod
    def _compute_ab_mat(
        cls,
        mat_a: Float[Tensor, "N 2 3"],
        mat_b: Float[Tensor, "N 2 3"],
    ) -> Float[Tensor, "N 2 3"]:
        mat_a3 = cls._to_3x3_batch(mat_a)
        mat_b3 = cls._to_3x3_batch(mat_b)
        mat_ab = torch.linalg.inv(mat_b3) @ mat_a3
        return mat_ab[:, :2, :]

    @staticmethod
    def _masked_distance_ce_loss(
        distances: Tensor,
        *,
        target_class: int,
        valid_mask: Tensor,
        temperature: float,
        weights: Tensor | None = None,
    ) -> Tensor:
        """
        将归一化特征之间的 L2 距离转成二分类 CE 监督。

        输入 distances 为 pair distance，target_class=0 表示同类/正常 pair，
        target_class=1 表示异类/异常 pair；输出为按 valid_mask 归一化后的标量 loss。
        """
        if temperature <= 0:
            raise ValueError(f"CE temperature must be positive, got {temperature}")
        logits = torch.stack(
            [-distances / temperature, (distances - 1.0) / temperature],
            dim=-1,
        )
        targets = torch.full(
            distances.shape,
            target_class,
            device=distances.device,
            dtype=torch.long,
        )
        losses = F.cross_entropy(
            logits.reshape(-1, 2),
            targets.reshape(-1),
            reduction="none",
        ).view_as(distances)
        loss_weights = valid_mask.to(dtype=distances.dtype)
        if weights is not None:
            loss_weights = loss_weights * weights.to(
                device=distances.device,
                dtype=distances.dtype,
            )
        return (losses * loss_weights).sum() / (loss_weights.sum() + 1e-6)

    @staticmethod
    def _masked_pair_softmax_ce_loss(
        pos_distances: Tensor,
        neg_distances: Tensor,
        *,
        valid_mask: Tensor,
        temperature: float,
        weights: Tensor | None = None,
    ) -> Tensor:
        """
        Matching adapter 的 softmax CE 对比损失。

        每个 source patch 构造一个二分类候选集合：[注册正匹配, 随机负匹配]。
        CE 直接优化正匹配距离小于负匹配距离，形式上对应 InfoNCE 的单负样本版本。
        """
        if temperature <= 0:
            raise ValueError(f"CE temperature must be positive, got {temperature}")
        logits = torch.stack(
            [-pos_distances / temperature, -neg_distances / temperature],
            dim=-1,
        )
        targets = torch.zeros(
            pos_distances.shape,
            device=pos_distances.device,
            dtype=torch.long,
        )
        losses = F.cross_entropy(
            logits.reshape(-1, 2),
            targets.reshape(-1),
            reduction="none",
        ).view_as(pos_distances)
        loss_weights = valid_mask.to(dtype=pos_distances.dtype)
        if weights is not None:
            loss_weights = loss_weights * weights.to(
                device=pos_distances.device,
                dtype=pos_distances.dtype,
            )
        return (losses * loss_weights).sum() / (loss_weights.sum() + 1e-6)

    def train_one_epoch(self, epoch: int, model: AdaptedModel) -> dict[str, float]:
        dataloader_1, dataloader_2 = self.get_dataloaders(epoch)
        for batch_i, (batch_1, batch_2) in enumerate(
            tqdm(
                zip(dataloader_1, dataloader_2),
                desc=f"Batches",
                position=1,
                leave=False,
                initial=0,
                total=len(dataloader_1),
                mininterval=0.1 if sys.stdout.isatty() else 10,
            )
        ):
            batch_1 = batch_1.mixin()
            batch_2 = batch_2.mixin()
            assert (
                isinstance(batch_1, MixedSampleBatch)
                and isinstance(batch_1, AlignedSampleBatch)
                and isinstance(batch_1, BgMaskSampleBatch)
            ), f"Invalid batch type: {type(batch_1)}"
            assert (
                isinstance(batch_2, MixedSampleBatch)
                and isinstance(batch_2, AlignedSampleBatch)
                and isinstance(batch_2, BgMaskSampleBatch)
            ), f"Invalid batch type: {type(batch_2)}"
            if batch_1.categories != batch_2.categories:
                raise ValueError("Batch categories are not aligned between pairs.")
            batch_1.images = batch_1.images.to(model.device)
            batch_2.images = batch_2.images.to(model.device)
            batch_1.masks = batch_1.masks.to(model.device)
            batch_2.masks = batch_2.masks.to(model.device)
            batch_1.bg_masks = batch_1.bg_masks.to(model.device)
            batch_2.bg_masks = batch_2.bg_masks.to(model.device)
            batch_1.labels = batch_1.labels.to(model.device)
            batch_2.labels = batch_2.labels.to(model.device)
            mat_ab = self._compute_ab_mat(batch_1.align_mats, batch_2.align_mats)
            mat_ab = mat_ab.to(model.device)
            # self.generate_debug_view(batch_1, batch_2, mat_ab, epoch, batch_i)
            category = batch_1.categories[0]
            if self.config.stage == "identify":
                if category in self.identify_align_category_set:
                    match_distances, pos_mask, neg_mask, cls_dist = (
                        model.forward_identify(
                            images_1=batch_1.images,
                            images_2=batch_2.images,
                            mat=mat_ab,
                            masks_1=batch_1.masks,
                            masks_2=batch_2.masks,
                            bg_mask_1=batch_1.bg_masks,
                            bg_mask_2=batch_2.bg_masks,
                        )
                    )
                elif category in self.identify_other_category_set:
                    match_distances, pos_mask, neg_mask, cls_dist = (
                        model.forward_identify_other(
                            images_1=batch_1.images,
                            images_2=batch_2.images,
                            masks_1=batch_1.masks,
                            masks_2=batch_2.masks,
                            bg_mask_1=batch_1.bg_masks,
                            bg_mask_2=batch_2.bg_masks,
                        )
                    )
                else:
                    raise ValueError(f"Unknown category: {category}")
                if self.config.identify_focal_loss:
                    match_distances = match_distances / 2
                    match_distances = match_distances.flatten()
                    pos_mask = pos_mask.flatten()
                    neg_mask = neg_mask.flatten()
                    pos_distances = match_distances[pos_mask]
                    neg_distances = match_distances[neg_mask]
                    pos_loss = focal_loss(
                        logit=torch.stack([1 - pos_distances, pos_distances], dim=1),
                        target=torch.zeros_like(pos_distances, dtype=torch.bool),
                    )
                    neg_loss = focal_loss(
                        logit=torch.stack([1 - neg_distances, neg_distances], dim=1),
                        target=torch.ones_like(neg_distances, dtype=torch.bool),
                    )
                    ce_loss = None
                elif self.config.identify_ce_loss:
                    pos_loss = self._masked_distance_ce_loss(
                        match_distances,
                        target_class=0,
                        valid_mask=pos_mask,
                        temperature=self.config.ce_temperature,
                    )
                    neg_loss = self._masked_distance_ce_loss(
                        match_distances,
                        target_class=1,
                        valid_mask=neg_mask,
                        temperature=self.config.ce_temperature,
                    )
                    ce_loss = pos_loss + neg_loss
                else:
                    pos_mask_f = pos_mask.float()
                    neg_mask_f = neg_mask.float()
                    pos_loss = (match_distances**2 * pos_mask_f).sum() / (
                        pos_mask_f.sum() + 1e-6
                    )
                    neg_loss = ((match_distances - 1.0) ** 2 * neg_mask_f).sum() / (
                        neg_mask_f.sum() + 1e-6
                    )
                    ce_loss = None
                loss = pos_loss + neg_loss
                cls_loss = None
                if self.config.cls_token:
                    assert cls_dist is not None
                    max_rate = 0.2
                    anomaly_rate1 = batch_1.masks.float().mean(dim=(1, 2))
                    anomaly_rate2 = batch_2.masks.float().mean(dim=(1, 2))
                    anomaly_rate = torch.stack([anomaly_rate1, anomaly_rate2], dim=0)
                    anomaly_rate = torch.max(anomaly_rate, dim=0).values
                    anomaly_rate = torch.clamp(anomaly_rate, max=max_rate) / max_rate
                    cls_target = 0.5 + anomaly_rate * 0.5
                    anomaly_label = batch_1.labels | batch_2.labels
                    cls_loss = torch.clamp_min(
                        (cls_target - cls_dist) * anomaly_label.float()
                        + cls_dist * (1 - anomaly_label.float()),
                        0,
                    )
                    cls_loss = (cls_loss**2).mean()
                    loss = loss + cls_loss
                self.optimize_step(loss)
                self.record_loss(
                    loss=loss.item(),
                    pos_loss=pos_loss.item(),
                    neg_loss=neg_loss.item(),
                    **({"ce_loss": ce_loss.item()} if ce_loss is not None else {}),
                    **({"cls_loss": cls_loss.item()} if cls_loss is not None else {}),
                )
            elif self.config.stage == "match":
                if category in self.match_align_category_set:
                    (
                        match_distances,
                        dismatch_distances,
                        complexity,
                        match_valid,
                        dismatch_valid,
                    ) = model.forward_match(
                        images_1=batch_1.images,
                        images_2=batch_2.images,
                        mat=mat_ab,
                        bg_mask_1=batch_1.bg_masks,
                        bg_mask_2=batch_2.bg_masks,
                    )
                elif category in self.match_circle_category_set:
                    (
                        match_distances,
                        dismatch_distances,
                        complexity,
                        match_valid,
                        dismatch_valid,
                    ) = model.forward_match_circle(
                        images_1=batch_1.images,
                        images_2=batch_2.images,
                        bg_mask_1=batch_1.bg_masks,
                        bg_mask_2=batch_2.bg_masks,
                    )
                elif category in self.match_other_category_set:
                    (
                        match_distances,
                        dismatch_distances,
                        complexity,
                        match_valid,
                        dismatch_valid,
                    ) = model.forward_match_other(
                        images_1=batch_1.images,
                        images_2=batch_2.images,
                        bg_mask_1=batch_1.bg_masks,
                        bg_mask_2=batch_2.bg_masks,
                        other_match_distance=self.config.other_match_distance,
                    )
                else:
                    raise ValueError(f"Unknown category: {category}")
                if self.config.match_focal_loss:
                    match_distances = match_distances / 2
                    match_distances = match_distances.flatten()
                    match_valid = match_valid.flatten()
                    match_distances = match_distances[match_valid]
                    pos_loss = focal_loss(
                        logit=torch.stack(
                            [1 - match_distances, match_distances], dim=1
                        ),
                        target=torch.zeros_like(match_distances, dtype=torch.bool),
                    )
                    dismatch_distances = dismatch_distances / 2
                    dismatch_distances = dismatch_distances.flatten()
                    dismatch_valid = dismatch_valid.flatten()
                    dismatch_distances = dismatch_distances[dismatch_valid]
                    neg_loss = focal_loss(
                        logit=torch.stack(
                            [1 - dismatch_distances, dismatch_distances], dim=1
                        ),
                        target=torch.ones_like(dismatch_distances, dtype=torch.bool),
                    )
                    ce_loss = None
                elif self.config.match_ce_loss:
                    ce_loss = self._masked_pair_softmax_ce_loss(
                        match_distances,
                        dismatch_distances,
                        valid_mask=match_valid & dismatch_valid,
                        temperature=self.config.ce_temperature,
                        weights=complexity[:, None],
                    )
                    pos_loss = ce_loss
                    neg_loss = torch.zeros_like(ce_loss)
                else:
                    match_valid = match_valid.float()
                    dismatch_valid = dismatch_valid.float()
                    pos_loss = (match_distances**2 * match_valid).sum() / (
                        match_valid.sum() + 1e-6
                    )
                    complexity = complexity.to(match_distances.device)
                    neg_target = complexity
                    neg_loss = (
                        ((dismatch_distances - neg_target[..., None]) ** 2)
                        * complexity[..., None]
                        * dismatch_valid
                    ).sum() / (dismatch_valid.sum() + 1e-6)
                    ce_loss = None
                loss = pos_loss + neg_loss
                self.optimize_step(loss)
                self.record_loss(
                    loss=loss.item(),
                    pos_loss=pos_loss.item(),
                    neg_loss=neg_loss.item(),
                    **({"ce_loss": ce_loss.item()} if ce_loss is not None else {}),
                    complexity=complexity.mean().item(),
                )
            else:
                raise ValueError(f"Unknown training stage: {self.config.stage}")
        self.print_loss()
        return self.compute_total_avg_loss()


mvtec_match_align_categories = [
    "cable",
    "capsule",
    "pill",
    "screw",
    "toothbrush",
    "transistor",
    "zipper",
]
mvtec_match_circle_categories = [
    "bottle",
    "metal_nut",
]
mvtec_match_other_categories = [
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "tile",
    "wood",
    # "screw",  # todo remove
]
mvtec_max_degree_categories = {
    "cable": 45.0,
    "pill": 45.0,
    "zipper": 45.0,
}
mvtec_identify_align_categories = (
    mvtec_match_align_categories
    + mvtec_match_circle_categories
    + mvtec_match_other_categories
)
mvtec_identify_other_categories = []

visa_match_align_categories = [
    "candle",
    "cashew",
    "chewinggum",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
]
visa_match_circle_categories = [
    "fryum",
]
visa_match_other_categories = [
    # "candle",
    # "cashew",
    # "chewinggum",
    # "pcb1",
    # "pcb2",
    # "pcb3",
    # "pcb4",
    # "pipe_fryum",
    "capsules",
    "macaroni1",
    "macaroni2",
    # "fryum",
]
visa_identify_align_categories = visa_match_align_categories
# (
#     visa_match_align_categories
#     + visa_match_circle_categories
#     + visa_match_other_categories
# )
visa_identify_other_categories = (
    visa_match_circle_categories + visa_match_other_categories
)
visa_max_degree_categories = {
    "candle": 45.0,
    "cashew": 45.0,
    "chewinggum": 45.0,
    "pipe_fryum": 45.0,
}


app = typer.Typer(pretty_exceptions_enable=False)


def get_name_and_config(
    *,
    residual: bool = False,
    m_res: bool | None = None,
    i_res: bool | None = None,
    match_scale: int = 1,
    match: bool = True,
    all_other: bool = False,
    seed: int = 42,
    suffix: str = "",
    **flags,
) -> tuple[str, TrainConfig | None, TrainConfig]:
    config = TrainConfig()
    config = fill_config_from_flags(config, flags)
    config.save_model_only = True
    if "mvtec" in config.dataset:
        config.match_align_categories.extend(mvtec_match_align_categories)
        config.match_circle_categories.extend(mvtec_match_circle_categories)
        config.match_other_categories.extend(mvtec_match_other_categories)
        config.identify_align_categories.extend(mvtec_identify_align_categories)
        config.identify_other_categories.extend(mvtec_identify_other_categories)
        config.max_degree_categories.update(mvtec_max_degree_categories)
    if "visa" in config.dataset or "visasplit" in config.dataset:
        config.match_align_categories.extend(visa_match_align_categories)
        config.match_circle_categories.extend(visa_match_circle_categories)
        config.match_other_categories.extend(visa_match_other_categories)
        config.identify_align_categories.extend(visa_identify_align_categories)
        config.identify_other_categories.extend(visa_identify_other_categories)
        config.max_degree_categories.update(visa_max_degree_categories)
    if all_other:
        config.match_other_categories.extend(config.match_align_categories)
        config.match_other_categories.extend(config.match_circle_categories)
        config.match_align_categories.clear()
        config.match_circle_categories.clear()
        config.identify_other_categories.extend(config.identify_align_categories)
        config.identify_align_categories.clear()
    residual_individual = None
    if m_res is not None or i_res is not None:
        residual_individual = (
            m_res if m_res is not None else residual,
            i_res if i_res is not None else residual,
        )
    name = get_task_name(
        config=config,
        all_residual=residual,
        residual_individual=residual_individual,
        match_scale=match_scale,
        only_identify=not match,
        all_other=all_other,
        seed=seed,
        suffix=suffix,
    )
    if match:
        config_match = dataclasses.replace(
            config,
            stage="match",
            max_translate=config.max_translate // match_scale,
            image_resize=config.image_resize // match_scale,
            residual=m_res if m_res is not None else residual,
        )
        config_identify = dataclasses.replace(
            config,
            stage="identify",
            residual=i_res if i_res is not None else residual,
        )
        return name, config_match, config_identify
    else:
        config_identify = dataclasses.replace(
            config,
            stage="identify",
            residual=i_res if i_res is not None else residual,
        )
        return name, None, config_identify


@app.command()
@inject_func_parameters(get_name_and_config)
@inject_train_flags
def train(
    base_dir: str | None = None,
    only_m: bool = False,
    only_i: bool = False,
    **flags,
):
    repro.init(flags["seed"])
    if base_dir is not None:
        DeMuSTrainer.base_dir = Path("results") / base_dir
    name, config_match, config_identify = get_name_and_config(
        **flags,
    )

    match = cast(bool, flags["match"])
    if match:
        assert config_match is not None
        if only_m or not only_i:
            DeMuSTrainer(name=f"{name}/match", config=config_match).run()
        if only_i or not only_m:
            DeMuSTrainer(name=f"{name}/identify", config=config_identify).run()
    else:
        DeMuSTrainer(name=f"{name}", config=config_identify).run()


def model_mapper(
    state_dict: dict[str, Any],
) -> dict[str, Any]:
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("match_vit."):
            new_key = "vision." + k[len("match_vit.") :]
            new_state_dict[new_key] = v
    return new_state_dict


def get_epochs(epoch: str) -> list[int]:
    epochs = []
    for ep in epoch.split(","):
        ep = ep.split("-")
        assert len(ep) <= 2
        if len(ep) == 2:
            start = int(ep[0])
            end = int(ep[1])
            assert start != end
            if start < end:
                epoch_range = list(range(start, end + 1))
            else:
                epoch_range = list(range(start, end - 1, -1))
            epochs.extend(epoch_range)
        else:
            epochs.append(int(ep[0]))
    return epochs


@app.command()
@inject_func_parameters(get_name_and_config)
@inject_train_flags
def eval(
    # eval configs
    evalset: str = "visa",
    evalaffine: bool = False,
    only_identify: bool = False,
    m_default: bool = False,
    i_default: bool = False,
    m_rs: str = "1",
    i_rs: str = "1",
    agg_min_max: str = "0,1",
    epoch: str = "1,4,7,10",
    m_epoch: str | None = None,
    i_epoch: str | None = None,
    topk: int = 3,
    cw: float = 0.0,
    pca: float | None = None,
    bs: int = 4,
    resolution: int = 512,
    wait_time: float = 3600,
    logfile: bool = True,
    logtime: bool = False,
    sampler: SamplerMode = "random",
    save_pauroc: bool = False,
    save_map: bool = False,
    share_backbone: bool = True,
    base_dir: str | None = None,
    evalseed: int = 42,
    **train_flags,
):
    repro.init(evalseed)
    if base_dir is not None:
        DeMuSTrainer.base_dir = Path("results") / base_dir
    name, _, _ = get_name_and_config(**train_flags)
    match = cast(bool, train_flags["match"])
    match_scale = train_flags["match_scale"]
    cls_token = train_flags["cls_token"] or False
    if m_epoch is not None and i_epoch is not None:
        match_epochs = get_epochs(m_epoch)
        identify_epochs = get_epochs(i_epoch)
        if len(match_epochs) != len(identify_epochs):
            raise ValueError(
                "Match epochs and identify epochs must have the same length."
            )
    else:
        epochs = get_epochs(epoch)
        match_epochs = epochs
        identify_epochs = epochs
    for match_ep, identify_ep in zip(match_epochs, identify_epochs):
        if m_epoch is not None and i_epoch is not None:
            det_name = f"e{match_ep}_{identify_ep}"
        else:
            det_name = f"e{match_ep}"
        if only_identify:
            det_name += "_onlyi"
        if m_default:
            det_name += f"_md"
        if i_default:
            det_name += f"_id"
        if match and not only_identify:
            match_name = f"{name}/match"
            identify_name = f"{name}/identify"
        elif only_identify:
            match_name = f"{name}/identify"
            identify_name = f"{name}/identify"
            match_ep = identify_ep
        else:
            match_name = f"{name}"
            identify_name = f"{name}"
        eval_(
            match_name=match_name,
            identify_name=identify_name,
            match_epoch=match_ep,
            identify_epoch=identify_ep,
            evalset=evalset,
            evalaffine=evalaffine,
            match_scale=match_scale,
            coord_weight=cw,
            topk=topk,
            match_default=m_default,
            identify_default=i_default,
            match_r=m_rs,
            identify_r=i_rs,
            agg_min_max=agg_min_max,
            cls_token=cls_token,
            batch_size=bs,
            wait_time=wait_time,
            logfile=logfile,
            out_name=name,
            det_name=det_name,
            resolution=resolution,
            pca=pca,
            measure_time_cost=logtime,
            sampler=sampler,
            save_pauroc=save_pauroc,
            save_map=save_map,
            share_backbone=share_backbone,
        )


@app.command()
def eval_any(
    n1: str = "",
    n2: str = "",
    e1: str = "1",
    e2: str = "1",
    name: str = "",
    epoch: str = "",
    evalset: str = "visa",
    evalaffine: bool = False,
    m_default: bool = False,
    i_default: bool = False,
    only_identify: bool = False,
    m_rs: str = "1",
    i_rs: str = "1",
    agg_min_max: str = "0,1",
    match_scale: int = 1,
    topk: int = 3,
    cw: float = 0.0,
    pca: float | None = None,
    cls_token: bool = False,
    bs: int = 4,
    resolution: int = 512,
    wait_time: float = 3600,
    logfile: bool = True,
    logtime: bool = False,
    sampler: SamplerMode = "random",
    save_pauroc: bool = False,
    save_map: bool = False,
    share_backbone: bool = True,
    out: str | None = None,
    base_dir: str | None = None,
    evalseed: int = 42,
):
    repro.init(evalseed)
    if base_dir is not None:
        DeMuSTrainer.base_dir = Path("results") / base_dir
    if name and epoch:
        out_name = name
        match_name = f"{name}/match" if not only_identify else f"{name}/identify"
        identify_name = f"{name}/identify"
        epochs = [(e, e) for e in get_epochs(epoch)]
    else:
        out_name = out if out is not None else f"{n1.split('/')[0]}_{n2.split('/')[0]}"
        match_name, identify_name = n1, n2
        match_epochs = get_epochs(e1)
        identify_epochs = get_epochs(e2)
        if len(match_epochs) != len(identify_epochs):
            raise ValueError(
                "Match epochs and identify epochs must have the same length."
            )
        epochs = list(zip(match_epochs, identify_epochs))
    for m_ep, i_ep in epochs:
        if epoch:
            assert m_ep == i_ep
            det_name = f"e{m_ep}"
        else:
            det_name = f"e{m_ep}_e{i_ep}"
        if m_default:
            det_name += f"_md"
        if i_default:
            det_name += f"_id"
        if only_identify:
            det_name += "_onlyi"
        eval_(
            match_name=match_name,
            identify_name=identify_name,
            match_epoch=m_ep,
            identify_epoch=i_ep,
            evalset=evalset,
            evalaffine=evalaffine,
            match_scale=match_scale,
            topk=topk,
            agg_min_max=agg_min_max,
            coord_weight=cw,
            match_default=m_default,
            identify_default=i_default,
            match_r=m_rs,
            identify_r=i_rs,
            batch_size=bs,
            wait_time=wait_time,
            logfile=logfile,
            out_name=out_name,
            det_name=det_name,
            resolution=resolution,
            pca=pca,
            cls_token=cls_token,
            measure_time_cost=logtime,
            save_pauroc=save_pauroc,
            save_map=save_map,
            sampler=sampler,
            share_backbone=share_backbone,
        )


def eval_(
    match_name: str,
    identify_name: str,
    match_epoch: int,
    identify_epoch: int,
    evalset: str,
    evalaffine: bool,
    match_scale: int,
    topk: int,
    coord_weight: float,
    batch_size: int,
    wait_time: float,
    logfile: bool,
    det_name: str,
    out_name: str,
    match_default: bool,
    identify_default: bool,
    match_r: str,
    identify_r: str,
    agg_min_max: str,
    cls_token: bool,
    pca: float | None,
    resolution: int,
    measure_time_cost: bool,
    save_pauroc: bool,
    save_map: bool,
    share_backbone: bool,
    sampler: SamplerMode,
):
    aggregate_min_max = tuple(map(int, agg_min_max.split(",")))
    assert len(aggregate_min_max) == 2
    config = DeMuSConfig(
        image_resize=resolution,
        input_image_size=ImageSize(h=resolution, w=resolution),
        feature_layers=[5, 11, 17, 23],
        name=det_name,
        topk=topk,
        aggregate_top_min_max=aggregate_min_max,
        match_avg_pool_rs=list(map(int, match_r.split(","))),
        recog_avg_pool_rs=list(map(int, identify_r.split(","))),
        random_affine=(
            RandomAffineConfig(
                scale=None,
                max_translate=128,
                seed=repro.get_global_seed(),
            )
            if evalaffine
            else None
        ),
        match_scale=match_scale,
        match_coord_weight=coord_weight,
        pca_threshold=pca,
        cls_token=cls_token,
    )
    if share_backbone and not match_default and not identify_default:
        assert not match_default and not identify_default
        match_model = DeMuSTrainer.get_trained_model(
            match_name, epoch=match_epoch, wait_time=wait_time
        )
        identify_model = DeMuSTrainer.get_trained_model(
            identify_name, epoch=identify_epoch, wait_time=wait_time
        )
        backbone, match_adapter, identify_adapter = (
            AdaptedModel.get_shared_backbone_and_adapters(match_model, identify_model)
        )
        config.share_backbone = backbone
        config.match_adapter = match_adapter
        config.recog_adapter = identify_adapter
    else:
        if share_backbone:
            print(
                "Warning: share_backbone is True but match_default or identify_default is True, which is not compatible. Ignoring share_backbone."
            )
        if match_default:
            match_model = DINOv3VisionTransformer()
        else:
            match_model = DeMuSTrainer.get_trained_model(
                match_name, epoch=match_epoch, wait_time=wait_time
            ).get_vit()
            # print([ x.res_scale for x in match_model.output_adapters ])
        if identify_default:
            identify_model = DINOv3VisionTransformer()
        else:
            identify_model = DeMuSTrainer.get_trained_model(
                identify_name, epoch=identify_epoch, wait_time=wait_time
            ).get_vit()
            # print([ x.res_scale for x in identify_model.output_adapters ])
        config.match_vit = match_model
        config.recog_vit = identify_model
    detector = MuScDetector4(config)
    datasets: list[DetectionDataset] = []
    for dataset in evalset.split(","):
        if dataset == "mvtec":
            datasets.append(MVTecAD())
            # datasets.append(MVTecADWithBgMask())
        elif dataset == "visa":
            datasets.append(VisA())
        elif dataset == "realiad":
            datasets.append(RealIADDevidedByAngle())
        elif dataset == "realiad2":
            datasets.append(RealIAD())
        elif dataset == "btad":
            datasets.append(BTech())
        elif dataset == "mpdd":
            datasets.append(MPDD())
        else:
            raise ValueError(f"Unknown eval dataset: {dataset}")
    for dset in datasets:
        sampler_getter, batch_sampler_getter = get_sampler_getter_by_name(sampler)
        path = DeMuSTrainer.gen_result_dir(out_name) / "evaluation"
        with may_redirect_stdout_stderr(path / "evaluation.log" if logfile else None):
            evaluation_detection(
                DeMuSTrainer.gen_result_dir(out_name) / "evaluation",
                detector,
                dset,
                batch_size=batch_size,
                sampler_getter=sampler_getter,
                batch_sampler_getter=batch_sampler_getter,
                save_anomaly_score=True,
                save_anomaly_map=save_map,
                save_pixel_auroc_score=save_pauroc,
                pixel_metric_bins=1024 if "realiad2" in evalset else None,
                measure_time_cost=measure_time_cost,
            )
            torch.cuda.empty_cache()


if __name__ == "__main__":
    app()
