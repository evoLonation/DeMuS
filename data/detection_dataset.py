from abc import abstractmethod
from dataclasses import dataclass, field, make_dataclass
from pathlib import Path
from typing import (
    Any,
    Iterable,
    Protocol,
    Sequence,
    Sized,
    final,
    overload,
    runtime_checkable,
)
from tqdm import tqdm
import torch
from torch.utils.data import Dataset as TorchDataset
import pandas as pd
from itertools import dropwhile
from jaxtyping import Float, Bool, jaxtyped

from common import repro
from common.image_tool import aggregate_images
from common.utils import Mixinable
from data.base import Dataset, ListDataset
from common.image import Image, generate_empty_mask, generate_image, generate_mask

from .utils import ImageResize, ImageSize, Transform, normalize_image


@dataclass
class MetaSample:
    image_path: str
    mask_path: str | None
    label: bool
    anomaly_type: str | None = None


@jaxtyped(typechecker=None)
@dataclass(kw_only=True)
class TensorSample:
    image: Float[torch.Tensor, "C=3 H W"]
    mask: Bool[torch.Tensor, "H W"]
    label: bool

    _mixin_objects: list["MixinSampleHelper"] = field(default_factory=list)

    def __getattr__(self, name: str):
        for mixin in self._mixin_objects:
            if hasattr(mixin, name):
                return getattr(mixin, name)
        raise AttributeError(
            f"'{self.__class__.__name__}' object has no attribute '{name}'"
        )

    def mixin(self, mixin_obj: "MixinSampleHelper") -> "TensorSample":
        self._mixin_objects.append(mixin_obj)
        return self

    def is_mixin(self, mixin_cls: type["MixinSampleHelper"]) -> bool:
        for mixin in self._mixin_objects:
            if isinstance(mixin, mixin_cls):
                return True
        return False

    def to[T](self, mixin_cls: type[T]) -> T:
        for mixin in self._mixin_objects:
            if isinstance(mixin, mixin_cls):
                return mixin
        raise ValueError(
            f"Mixin object of class '{mixin_cls.__name__}' not found in TensorSample."
        )

    @jaxtyped(typechecker=None)
    @staticmethod
    def collate_fn(batch: list["TensorSample"]) -> "TensorSampleBatch":
        ret = TensorSample._collate_fn(batch)
        for i in range(len(batch[0]._mixin_objects)):
            mixin_batch = [sample._mixin_objects[i] for sample in batch]
            mixin = mixin_batch[0].mixin_collate_fn(mixin_batch, origin_batch=batch)
            ret._mixin_objects.append(mixin)
        return ret

    @jaxtyped(typechecker=None)
    @classmethod
    def _collate_fn(cls, batch: Sequence["TensorSample"]) -> "TensorSampleBatch":
        images = torch.stack([b.image for b in batch])
        masks = torch.stack([b.mask for b in batch])
        labels = torch.tensor([b.label for b in batch])
        return TensorSampleBatch(
            images=images,
            masks=masks,
            labels=labels,
        )

    @runtime_checkable
    class Dataloader[T](Iterable[T], Sized, Protocol): ...

    @staticmethod
    def get_dataloader(
        dataset: Dataset["TensorSample"],
        batch_size: int = 1,
        shuffle: bool = False,
        num_workers: int = 0,
        sampler: torch.utils.data.Sampler | None = None,
        batch_sampler: torch.utils.data.Sampler | None = None,
    ) -> Dataloader["TensorSampleBatch"]:
        dataloader = repro.get_reproducible_dataloader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            sampler=sampler,
            batch_sampler=batch_sampler,
            collate_fn=TensorSample.collate_fn,
        )
        return dataloader


class MixinSampleHelper[Derived]:
    @classmethod
    @abstractmethod
    def mixin_collate_fn(
        cls, mixin_batch: Sequence[Derived], origin_batch: Sequence["TensorSample"]
    ) -> Any: ...


@jaxtyped(typechecker=None)
@dataclass(kw_only=True)
class TensorSampleBatch(Mixinable["TensorSampleBatch"]):
    images: Float[torch.Tensor, "N C=3 H W"]
    masks: Bool[torch.Tensor, "N H W"]
    labels: Bool[torch.Tensor, "N"]

    _mixin_objects: list[Any] = field(default_factory=list)

    def get_mixin_batch[T](self, mixin_cls: type[T]) -> T:
        for mixin in self._mixin_objects:
            if isinstance(mixin, mixin_cls):
                return mixin
        raise ValueError(
            f"Mixin object of class '{mixin_cls.__name__}' not found in TensorSampleBatch."
        )

    def mixin(self) -> "TensorSampleBatch":
        ret = self
        for mixin in self._mixin_objects:
            ret = ret._extend_instance(mixin)
        return ret


class LazyMetaDataset(Dataset[MetaSample]):
    def __init__(self, data_dir: Path, csv_path: Path):
        self.data_dir = data_dir
        self.csv_path = csv_path
        self.base_dataset = None

    def _load(self):
        if self.base_dataset is not None:
            return self.base_dataset
        meta_info = MetaInfo.from_csv(self.data_dir, self.csv_path)
        self.base_dataset = list(meta_info.category_datas.items())[0][1]
        return self.base_dataset

    def __getitem__(self, index: int) -> MetaSample:
        return self._load()[index]

    def __len__(self) -> int:
        return len(self._load())


@dataclass
class MetaInfo:
    data_dir: Path
    category_datas: dict[str, Dataset[MetaSample]]

    def to_csv(self, save_path: Path, split_category: bool = False):
        print(f"Saving meta data for dataset to {save_path}...")
        if split_category:
            save_path.mkdir(parents=True, exist_ok=True)
            for category, dataset in self.category_datas.items():
                csv_path = save_path / f"{category}.csv"
                MetaInfo(
                    data_dir=self.data_dir, category_datas={category: dataset}
                ).to_csv(csv_path, False)
            return
        categories = list(self.category_datas.keys())
        data = {
            "image_path": ([""] * len(categories))
            + [
                Path(sample.image_path).relative_to(self.data_dir).as_posix()
                for c in categories
                for sample in self.category_datas[c]
            ],
            "mask_path": ([""] * len(categories))
            + [
                (
                    Path(sample.mask_path).relative_to(self.data_dir).as_posix()
                    if sample.mask_path is not None
                    else None
                )
                for c in categories
                for sample in self.category_datas[c]
            ],
            "category": categories
            + [c for c in categories for _ in self.category_datas[c]],
            "label": ([""] * len(categories))
            + [sample.label for c in categories for sample in self.category_datas[c]],
            "anomaly_type": ([""] * len(categories))
            + [
                sample.anomaly_type
                for c in categories
                for sample in self.category_datas[c]
            ],
        }
        df = pd.DataFrame(data)
        df.to_csv(save_path, index=False)

    @classmethod
    def from_csv(
        cls, data_dir: Path, csv_path: Path, split_category: bool = False
    ) -> "MetaInfo":
        print(f"Loading meta data for dataset from {csv_path}...")
        if split_category:
            category_datas: dict[str, Dataset[MetaSample]] = {}
            for category_csv in sorted(csv_path.iterdir()):
                category = category_csv.stem
                category_datas[category] = LazyMetaDataset(data_dir, category_csv)
            return MetaInfo(data_dir=data_dir, category_datas=category_datas)

        df = pd.read_csv(csv_path)
        category_datas_list: dict[str, list[MetaSample]] = {}
        it = dropwhile(lambda x: pd.isna(x[1]["image_path"]), df.iterrows())
        for _, row in it:
            anomaly_type: str | None = None
            if "anomaly_type" in df.columns:
                anomaly_type_raw = row["anomaly_type"]
                if not pd.isna(anomaly_type_raw) and anomaly_type_raw != "":
                    anomaly_type = str(anomaly_type_raw)
            sample = MetaSample(
                image_path=str(data_dir / row["image_path"]),
                mask_path=(
                    str(data_dir / row["mask_path"])
                    if not pd.isna(row["mask_path"])
                    else None
                ),
                label=bool(row["label"]),
                anomaly_type=anomaly_type,
            )
            category = str(row["category"])
            category_datas_list.setdefault(category, []).append(sample)
        category_datas: dict[str, Dataset[MetaSample]] = {
            k: ListDataset(v) for k, v in category_datas_list.items()
        }
        meta_info = MetaInfo(data_dir=data_dir, category_datas=category_datas)
        return meta_info


class DetectionDataset:
    """
    get_tensor 必须基于传入的category和transform返回对应的Dataset[TensorSample], 不能调用self.get_transform()
    get_transform 和 set_transform 用于辅助 __getitem__ 来方便使用
    """

    @abstractmethod
    def get_tensor(
        self, category: str, transform: Transform
    ) -> Dataset[TensorSample]: ...

    @overload
    def __init__(
        self,
        name: str,
        categories: list[str],
    ): ...
    @overload
    def __init__(
        self,
        name: str,
        meta_info: MetaInfo,
    ): ...

    def __init__(self, name: str, *args: Any, **kwargs: Any):
        self._name = name
        if "categories" in kwargs:
            meta_or_categories = kwargs["categories"]
        elif "meta_info" in kwargs:
            meta_or_categories = kwargs["meta_info"]
        else:
            meta_or_categories = args[0]
        meta_or_categories: MetaInfo | list[str]
        if isinstance(meta_or_categories, MetaInfo):
            self._categories = list(meta_or_categories.category_datas.keys())
            self._meta_info = meta_or_categories
        else:
            self._categories = meta_or_categories
            self._meta_info = None
        self._transform = Transform()

    @final
    def __getitem__(self, category: str) -> Dataset[TensorSample]:
        return self.get_tensor(category, self.get_transform())

    @final
    def get_name(self) -> str:
        return self._name

    @final
    def get_categories(self) -> list[str]:
        return self._categories

    @final
    def has_meta(self) -> bool:
        return self._meta_info is not None

    @final
    def get_meta_info(self) -> MetaInfo:
        assert self._meta_info is not None
        return self._meta_info

    @final
    def get_data_dir(self) -> Path:
        assert self._meta_info is not None
        return self._meta_info.data_dir

    @final
    def get_meta(self, category: str) -> Dataset[MetaSample]:
        assert self._meta_info is not None
        return self._meta_info.category_datas[category]

    def get_data_size(self, category: str) -> int:
        assert self._meta_info is not None
        return len(self._meta_info.category_datas[category])

    def get_labels(self, category: str) -> Dataset[bool]:
        assert self._meta_info is not None
        return ListDataset(
            [sample.label for sample in self._meta_info.category_datas[category]]
        )

    def get_anomaly_types(self, category: str) -> Dataset[str | None]:
        assert self._meta_info is not None
        return ListDataset(
            [sample.anomaly_type for sample in self._meta_info.category_datas[category]]
        )

    def get_image_size(self, category: str, transform: Transform) -> ImageSize:
        tensor_data = self.get_tensor(category, transform)
        sample = tensor_data[0]
        return ImageSize.fromtensor(sample.image)

    @final
    def set_transform(self, transform: Transform):
        self._transform = transform

    @final
    def set_resize(self, resize: ImageResize | None):
        self._transform.resize = resize

    @final
    def get_transform(self) -> Transform:
        return self._transform

    @final
    def filter_categories(self, categories: list[str] | None) -> "DetectionDataset":
        if categories is None:
            return self
        if self.has_meta():
            meta_info = self.get_meta_info()
            filtered_category_datas = {
                c: meta_info.category_datas[c] for c in categories
            }
            filtered_meta_info = MetaInfo(
                data_dir=meta_info.data_dir,
                category_datas=filtered_category_datas,
            )
            self._meta_info = filtered_meta_info
        self._categories = categories
        return self

    def get_train_meta(self, category: str) -> Dataset[str]:
        raise NotImplementedError("get_train_meta 方法未实现")

    def get_train_tensor(
        self, category: str, transform: Transform
    ) -> Dataset[Float[torch.Tensor, "C=3 H W"]]:
        raise NotImplementedError("get_train_tensor 方法未实现")

    sample_view_dir = Path("results_analysis/sample_view")
    sample_mask_view_dir = Path("results_analysis/sample_mask_view")

    def generate_samples_view(
        self,
        category: str,
        resize: ImageResize | None = 256,
        center_crop: ImageSize | None = None,
        batch_size: int = 16,
    ):
        tensor_data = self.get_tensor(
            category,
            Transform.create(resize=resize, center_crop=center_crop),
        )
        dataloader = TensorSample.get_dataloader(
            tensor_data,
            batch_size=batch_size,
            num_workers=4,
            shuffle=False,
        )
        start = 0
        for i, batch in enumerate(tqdm(dataloader)):
            images = [Image.from_tensor(x) for x in batch.images]
            view = aggregate_images(images, cols=4)
            view.save(
                self.sample_view_dir
                / self.get_name()
                / category
                / f"{i}_{start:03}_{start + len(batch.images):03}.png"
            )
            start += len(batch.images)

    def generate_masks_view(
        self,
        category: str,
        resize: ImageResize | None = 256,
        center_crop: ImageSize | None = None,
        batch_size: int = 16,
    ):
        tensor_data = self.get_tensor(
            category,
            Transform.create(resize=resize, center_crop=center_crop),
        )
        dataloader = TensorSample.get_dataloader(
            tensor_data,
            batch_size=batch_size,
            num_workers=4,
            shuffle=False,
        )
        start = 0
        for i, batch in enumerate(tqdm(dataloader)):
            masks = [Image(x).colorize() for x in batch.masks]
            masks = [Image.blend([x, Image(y)]) for x, y in zip(masks, batch.images)]
            view = aggregate_images(masks, cols=4)
            view.save(
                self.sample_mask_view_dir
                / self.get_name()
                / category
                / f"mask_{i}_{start:03}_{start + len(batch.images):03}.png"
            )
            start += len(batch.images)


class DatasetByMeta(Dataset[TensorSample]):
    def __init__(
        self,
        meta_dataset: Dataset[MetaSample],
        transform: Transform,
    ):
        self._meta_dataset = meta_dataset
        self._transform = transform

    def __len__(self) -> int:
        return len(self._meta_dataset)

    def __getitem__(self, idx: int) -> TensorSample:
        meta_sample = self._meta_dataset[idx]
        image = generate_image(Path(meta_sample.image_path), self._transform.resize)
        if meta_sample.mask_path is not None:
            mask = generate_mask(Path(meta_sample.mask_path), self._transform.resize)
        else:
            mask_size = ImageSize.fromtensor(image)
            mask = generate_empty_mask(mask_size)
        image = normalize_image(image)
        image = self._transform.apply_image_after_resize(image, idx)
        mask = self._transform.apply_mask_after_resize(mask, idx)
        return TensorSample(
            image=image,
            mask=mask,
            label=meta_sample.label,
        )


class MetaDataset(DetectionDataset):
    def __init__(
        self,
        name: str,
        meta_info: MetaInfo,
    ):
        super().__init__(name, meta_info)

    def get_tensor(self, category: str, transform: Transform) -> Dataset[TensorSample]:
        return DatasetByMeta(self.get_meta(category), transform)
