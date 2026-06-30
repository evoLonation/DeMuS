"""
Evaluation sampler definitions.

本文件只负责 evaluation 阶段的数据采样顺序构造。普通 sampler 返回单个样本
索引；batch sampler 直接返回一个 batch 的样本索引列表，用于严格控制 batch
内部的 label / anomaly_type 组成。
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Sequence, Sized
from typing import Literal, TypeAlias

import torch
from torch.utils.data import RandomSampler, Sampler

from common import repro
from data.detection_dataset import DetectionDataset

SamplerGetter: TypeAlias = Callable[[str, Sized], Sampler[int]]
BatchSamplerGetter: TypeAlias = Callable[
    [str, Sized, DetectionDataset, int], Sampler[list[int]]
]


def random_sampler_getter(category: str, dataset: Sized) -> Sampler[int]:
    return RandomSampler(
        dataset,
        replacement=False,
        generator=torch.Generator().manual_seed(repro.get_global_seed()),
    )


class BucketedBatchSampler(Sampler[list[int]]):
    """
    按给定 bucket key 构造尽量同质的 batch。

    输入：
    - bucket_keys: 每个样本对应的分桶 key，长度必须等于被采样数据集长度。
    - batch_size: 每个 batch 期望样本数。
    - seed: 控制桶内顺序、桶顺序、batch 顺序的随机种子。

    输出：
    - 迭代时返回 list[int]，每个列表就是 DataLoader 的一个 batch。

    完整 batch 会优先随机输出；每个桶剩余不足 batch_size 的尾部样本保留为
    小 batch 输出，不跨桶补齐。这样不会丢样本，也不会为了补齐而破坏 batch
    内部同质性。
    """

    def __init__(
        self,
        bucket_keys: Sequence[Hashable],
        batch_size: int,
        seed: int,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self._bucket_keys = list(bucket_keys)
        self._batch_size = batch_size
        self._seed = seed

        self._batch_count = 0
        bucket_sizes: dict[Hashable, int] = {}
        for key in self._bucket_keys:
            bucket_sizes[key] = bucket_sizes.get(key, 0) + 1
        for bucket_size in bucket_sizes.values():
            self._batch_count += (bucket_size + batch_size - 1) // batch_size

    def __len__(self) -> int:
        return self._batch_count

    @staticmethod
    def _shuffle[T](items: list[T], generator: torch.Generator) -> list[T]:
        if len(items) <= 1:
            return items
        perm = torch.randperm(len(items), generator=generator).tolist()
        return [items[i] for i in perm]

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator().manual_seed(self._seed)

        buckets: dict[Hashable, list[int]] = {}
        for index, key in enumerate(self._bucket_keys):
            buckets.setdefault(key, []).append(index)

        full_batches: list[list[int]] = []
        tail_batches: list[list[int]] = []
        shuffled_keys = self._shuffle(list(buckets.keys()), generator)
        for key in shuffled_keys:
            indices = self._shuffle(buckets[key], generator)
            full_end = (len(indices) // self._batch_size) * self._batch_size
            for start in range(0, full_end, self._batch_size):
                full_batches.append(indices[start : start + self._batch_size])
            if full_end < len(indices):
                tail_batches.append(indices[full_end:])

        for batch in self._shuffle(full_batches, generator) + self._shuffle(
            tail_batches, generator
        ):
            yield batch


class HomogeneousLabelBatchSampler(BucketedBatchSampler):
    """
    尽量让 batch 内部全异常或全正常。

    输入 labels 中 True 表示异常，False 表示正常。每个 label 会成为一个分桶
    key，因此同一 batch 内不会主动混合异常样本和正常样本。
    """

    def __init__(
        self,
        labels: Sequence[bool],
        batch_size: int,
        seed: int,
    ) -> None:
        super().__init__(
            bucket_keys=[bool(label) for label in labels],
            batch_size=batch_size,
            seed=seed,
        )


class HomogeneousAnomalyTypeBatchSampler(BucketedBatchSampler):
    """
    在 label 同质的基础上，尽量让异常 batch 内部属于同一 anomaly_type。

    正常样本统一进入 normal 桶；异常样本按 anomaly_type 分桶。即使异常样本的
    anomaly_type 为 None，也会和正常样本区分开，避免两者被混入同一个 batch。
    """

    def __init__(
        self,
        labels: Sequence[bool],
        anomaly_types: Sequence[str | None],
        batch_size: int,
        seed: int,
    ) -> None:
        if len(labels) != len(anomaly_types):
            raise ValueError(
                f"Label count and anomaly type count mismatch: "
                f"{len(labels)} vs {len(anomaly_types)}"
            )
        bucket_keys = [
            ("anomaly", anomaly_type) if bool(label) else ("normal", None)
            for label, anomaly_type in zip(labels, anomaly_types)
        ]
        super().__init__(
            bucket_keys=bucket_keys,
            batch_size=batch_size,
            seed=seed,
        )


def _read_labels(dataset: DetectionDataset, category: str) -> list[bool]:
    labels_dataset = dataset.get_labels(category)
    return [bool(labels_dataset[i]) for i in range(len(labels_dataset))]


def _read_anomaly_types(dataset: DetectionDataset, category: str) -> list[str | None]:
    anomaly_types_dataset = dataset.get_anomaly_types(category)
    return [anomaly_types_dataset[i] for i in range(len(anomaly_types_dataset))]


def label_batch_sampler_getter(
    category: str,
    data: Sized,
    dataset: DetectionDataset,
    batch_size: int,
) -> Sampler[list[int]]:
    labels = _read_labels(dataset, category)
    if len(labels) != len(data):
        raise ValueError(
            f"Label count mismatch for category '{category}': "
            f"{len(labels)} vs {len(data)}"
        )
    return HomogeneousLabelBatchSampler(
        labels=labels,
        batch_size=batch_size,
        seed=repro.get_global_seed(),
    )


def anomaly_type_batch_sampler_getter(
    category: str,
    data: Sized,
    dataset: DetectionDataset,
    batch_size: int,
) -> Sampler[list[int]]:
    labels = _read_labels(dataset, category)
    anomaly_types = _read_anomaly_types(dataset, category)
    if len(labels) != len(data):
        raise ValueError(
            f"Label count mismatch for category '{category}': "
            f"{len(labels)} vs {len(data)}"
        )
    return HomogeneousAnomalyTypeBatchSampler(
        labels=labels,
        anomaly_types=anomaly_types,
        batch_size=batch_size,
        seed=repro.get_global_seed(),
    )


SamplerMode = Literal["random", "labelbatch", "typebatch"]


def get_sampler_getter_by_name(
    name: SamplerMode,
) -> tuple[SamplerGetter | None, BatchSamplerGetter | None]:
    if name == "random":
        return random_sampler_getter, None
    if name == "labelbatch":
        return None, label_batch_sampler_getter
    if name == "typebatch":
        return None, anomaly_type_batch_sampler_getter
    raise ValueError(f"Unknown sampler getter name: {name}")


def get_sampler_getter_name(sampler_getter: SamplerGetter | BatchSamplerGetter) -> str:
    if sampler_getter is random_sampler_getter:
        return ""
    if sampler_getter is label_batch_sampler_getter:
        return "labelbatch"
    if sampler_getter is anomaly_type_batch_sampler_getter:
        return "typebatch"
    raise ValueError(f"Unknown sampler getter: {sampler_getter}")
