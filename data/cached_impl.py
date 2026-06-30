import os
from pathlib import Path
import csv
import json

from common import repro
from data.base import Dataset, DatasetOverrideGetItem
from data.utils import Transform

from .cached_dataset import CachedDataset
from .detection_dataset import MetaSample


class MVTecLike(CachedDataset):
    def __init__(
        self,
        name: str,
        path: Path,
    ):
        super().__init__(name, path)

    good_category = "good"
    image_suffixes = [".png", ".jpg", ".jpeg", ".JPG", ".JPEG", ".bmp"]

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        categories = sorted(data_dir.iterdir())
        categories = [d.name for d in categories if d.is_dir()]

        category_datas: dict[str, list[MetaSample]] = {}
        for category in categories:
            category_dir = data_dir / category / "test"
            if not category_dir.exists():
                raise ValueError(f"Category path {category_dir} does not exist.")

            samples: list[MetaSample] = []

            # 加载正常样本 (good文件夹)
            good_dir = category_dir / cls.good_category
            for img_file in sorted(good_dir.iterdir()):
                assert (
                    img_file.suffix in cls.image_suffixes
                ), f"Unsupported image format: {img_file}"
                samples.append(
                    MetaSample(
                        image_path=str(img_file),
                        mask_path=None,
                        label=False,
                        anomaly_type=None,
                    )
                )

            # 加载异常样本 (除good外的所有文件夹)
            for anomaly_dir in sorted(category_dir.iterdir()):
                if not anomaly_dir.is_dir() or anomaly_dir.name == cls.good_category:
                    continue
                anomaly_mask_dir = (
                    data_dir / category / "ground_truth" / anomaly_dir.name
                )
                for img_file, mask_file in zip(
                    sorted(anomaly_dir.iterdir()), sorted(anomaly_mask_dir.iterdir())
                ):
                    assert mask_file.stem.startswith(
                        img_file.stem
                    ), f"Image and mask file names do not match: {img_file} vs {mask_file}"
                    samples.append(
                        MetaSample(
                            image_path=str(img_file),
                            mask_path=str(mask_file),
                            label=True,
                            anomaly_type=anomaly_dir.name,
                        )
                    )

            category_datas[category] = samples

        return category_datas

# Dataset roots are user-provided. Set ANOMALY_DATA_ROOT to the directory that
# holds the benchmark datasets (e.g. mvtec_anomaly_detection, VisA_pytorch,
# Real-IAD), or pass an explicit `path=` to each dataset constructor.
def _data_root() -> Path:
    root = os.environ.get("ANOMALY_DATA_ROOT")
    if root is None:
        raise RuntimeError(
            "ANOMALY_DATA_ROOT is not set. Point it at the directory that "
            "contains the benchmark datasets, or pass an explicit `path=` to "
            "the dataset constructor."
        )
    return Path(root).expanduser()


def _dataset_path(path: Path | None, *subdirs: str) -> Path:
    """Resolve a dataset path: use `path` if given, else ANOMALY_DATA_ROOT/subdirs."""
    if path is not None:
        return path
    return _data_root().joinpath(*subdirs)


class MVTecLikeTrain(CachedDataset):
    """
    MVTec-like 数据集的训练集视图，只包含 train/good 正常样本。
    """

    good_category = "good"
    image_suffixes = MVTecLike.image_suffixes

    def __init__(
        self,
        name: str,
        path: Path,
    ):
        super().__init__(name, path)

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        categories = sorted(data_dir.iterdir())
        categories = [d.name for d in categories if d.is_dir()]

        category_datas: dict[str, list[MetaSample]] = {}
        for category in categories:
            train_good_dir = data_dir / category / "train" / cls.good_category
            if not train_good_dir.exists():
                raise ValueError(f"Train good path {train_good_dir} does not exist.")
            samples = []
            for img_file in sorted(train_good_dir.iterdir()):
                assert (
                    img_file.suffix in cls.image_suffixes
                ), f"Unsupported image format: {img_file}"
                samples.append(
                    MetaSample(
                        image_path=str(img_file),
                        mask_path=None,
                        label=False,
                        anomaly_type=None,
                    )
                )
            category_datas[category] = samples
        return category_datas


class MVTecADTrain(MVTecLikeTrain):
    def __init__(
        self,
        path: Path | None = None,
    ):
        super().__init__("MVTecAD(train)", _dataset_path(path, "mvtec_anomaly_detection"))


class MVTecAD(MVTecLike):
    def __init__(
        self,
        path: Path | None = None,
    ):
        path = _dataset_path(path, "mvtec_anomaly_detection")
        super().__init__("MVTecAD", path)
        self.train_dataset = MVTecADTrain(path)


class VisATrain(MVTecLikeTrain):
    def __init__(
        self,
        path: Path | None = None,
    ):
        super().__init__("VisA(train)", _dataset_path(path, "VisA_pytorch", "1cls"))


class VisA(MVTecLike):
    def __init__(
        self,
        path: Path | None = None,
    ):
        super().__init__("VisA", _dataset_path(path, "VisA_pytorch", "1cls"))

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        category_datas = super().load_from_data_dir(data_dir)
        cls._apply_fine_grained_anomaly_types_to_data(data_dir, category_datas)
        return category_datas

    @classmethod
    def _load_fine_grained_anomaly_types(cls, data_dir: Path) -> dict[str, str]:
        """
        读取 VisA 额外标注文件中的细粒度异常类型。

        输入是 VisA_pytorch/1cls 数据目录。CSV 中的 pytorch_image 相对路径以
        1cls 为前缀，因此这里统一转换为相对 data_dir 的路径作为 key。一个样本
        可能包含多个异常类型，CSV 已按面积从大到小排列，因此取第一项作为该样本
        的异常类型。
        """
        type_csv_path = data_dir.parent / "1cls_with_types.csv"
        if not type_csv_path.exists():
            return {}

        anomaly_types: dict[str, str] = {}
        with type_csv_path.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] != "test" or row["label"] != "anomaly":
                    continue

                pytorch_image = Path(row["pytorch_image"])
                if pytorch_image.parts[0] == data_dir.name:
                    image_key = Path(*pytorch_image.parts[1:]).as_posix()
                else:
                    image_key = pytorch_image.as_posix()

                anomaly_types[image_key] = row["type_names"].split("|", maxsplit=1)[0]
        return anomaly_types

    @classmethod
    def _apply_fine_grained_anomaly_types_to_data(
        cls,
        data_dir: Path,
        category_datas: dict[str, list[MetaSample]],
    ) -> None:
        anomaly_types = cls._load_fine_grained_anomaly_types(data_dir)
        if not anomaly_types:
            return

        for samples in category_datas.values():
            for sample in samples:
                if not sample.label:
                    continue
                image_key = Path(sample.image_path).relative_to(data_dir).as_posix()
                sample.anomaly_type = anomaly_types[image_key]

class RealIADTrain(CachedDataset):
    def __init__(self, path: Path | None = None):
        super().__init__("RealIAD(train)", _dataset_path(path, "Real-IAD"), meta_split_category=True)

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        json_dir = data_dir / "realiad_jsons"
        image_dir = data_dir / "realiad_1024"
        assert json_dir.exists() and image_dir.exists()

        category_datas: dict[str, list[MetaSample]] = {}
        for json_file in json_dir.glob("*.json"):
            print(f"Loading dataset from {json_file}...")
            with open(json_file, "r") as f:
                data = json.load(f)
            normal_class = data["meta"]["normal_class"]
            prefix: str = data["meta"]["prefix"]
            category: str = json_file.stem
            samples: list[MetaSample] = []
            for item in data["train"]:
                anomaly_class = item.get("anomaly_class", normal_class)
                correct_label = anomaly_class != normal_class
                assert not correct_label, "Training set should not contain anomalies"
                image_path = image_dir / prefix / item["image_path"]
                image_path = str(image_path)
                # 训练集通常没有异常样本
                samples.append(
                    MetaSample(
                        image_path=image_path,
                        mask_path=None,
                        label=correct_label,
                        anomaly_type=anomaly_class if correct_label else None,
                    )
                )
            category_datas[category] = samples
        return category_datas


class RealIAD(CachedDataset):
    def __init__(self, path: Path | None = None):
        path = _dataset_path(path, "Real-IAD")
        super().__init__("RealIAD", path, meta_split_category=True)
        self.train_dataset = RealIADTrain(path)

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        json_dir = data_dir / "realiad_jsons"
        image_dir = data_dir / "realiad_1024"
        assert json_dir.exists() and image_dir.exists()

        category_datas: dict[str, list[MetaSample]] = {}
        for json_file in json_dir.glob("*.json"):
            print(f"Loading dataset from {json_file}...")
            with open(json_file, "r") as f:
                data = json.load(f)
            normal_class = data["meta"]["normal_class"]
            prefix: str = data["meta"]["prefix"]
            category: str = json_file.stem

            samples: list[MetaSample] = []

            for item in data["test"]:
                anomaly_class = item["anomaly_class"]
                correct_label = anomaly_class != normal_class
                image_path = image_dir / prefix / item["image_path"]
                image_path = str(image_path)
                mask_path = (
                    image_dir / prefix / item["mask_path"] if correct_label else None
                )
                mask_path = str(mask_path) if mask_path is not None else None
                samples.append(
                    MetaSample(
                        image_path=image_path,
                        mask_path=mask_path,
                        label=correct_label,
                        anomaly_type=anomaly_class if correct_label else None,
                    )
                )

            category_datas[category] = samples

        return category_datas

    def get_train_meta(self, category: str) -> Dataset[str]:
        dataset = self.train_dataset.get_meta(category)
        return DatasetOverrideGetItem(
            dataset,
            lambda idx: dataset[idx].image_path,
        )


class RealIADDevidedByAngleTrain(CachedDataset):
    def __init__(self, path: Path | None = None):
        super().__init__("RealIAD(angle)_train", _dataset_path(path, "Real-IAD"), meta_split_category=True)

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        category_datas = RealIADTrain.load_from_data_dir(data_dir)
        divided_category_datas: dict[str, list[MetaSample]] = {}
        for category, samples in category_datas.items():
            angle_category_datas: dict[str, list[MetaSample]] = {}
            for angle_i in range(1, 6):
                angle_substr = f"C{angle_i}"
                angle_indices = [
                    i
                    for i, sample in enumerate(samples)
                    if angle_substr in sample.image_path
                ]
                angle_category_datas[f"{category}_{angle_substr}"] = [
                    samples[i] for i in angle_indices
                ]
            assert len(samples) == sum(
                len(datas) for datas in angle_category_datas.values()
            ), (
                f"Data size mismatch when dividing by angle for category {category}:"
                f" {len(samples)} vs {sum(len(datas) for datas in angle_category_datas.values())}"
            )
            divided_category_datas.update(angle_category_datas)

        return divided_category_datas


class RealIADDevidedByAngle(CachedDataset):
    def __init__(self, path: Path | None = None):
        path = _dataset_path(path, "Real-IAD")
        super().__init__("RealIAD(angle)", path, meta_split_category=True)
        self.train_dataset = RealIADDevidedByAngleTrain(path)

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        category_datas = RealIAD.load_from_data_dir(data_dir)
        divided_category_datas: dict[str, list[MetaSample]] = {}
        for category, samples in category_datas.items():
            angle_category_datas: dict[str, list[MetaSample]] = {}
            for angle_i in range(1, 6):
                angle_substr = f"C{angle_i}"
                angle_indices = [
                    i
                    for i, sample in enumerate(samples)
                    if angle_substr in sample.image_path
                ]
                angle_category_datas[f"{category}_{angle_substr}"] = [
                    samples[i] for i in angle_indices
                ]
            assert len(samples) == sum(
                len(datas) for datas in angle_category_datas.values()
            ), (
                f"Data size mismatch when dividing by angle for category {category}:"
                f" {len(samples)} vs {sum(len(datas) for datas in angle_category_datas.values())}"
            )
            divided_category_datas.update(angle_category_datas)

        return divided_category_datas

    def get_train_meta(self, category: str) -> Dataset[str]:
        dataset = self.train_dataset.get_meta(category)
        return DatasetOverrideGetItem(
            dataset,
            lambda idx: dataset[idx].image_path,
        )

    def get_train_tensor(self, category: str, transform: Transform):
        dataset = self.train_dataset.get_tensor(category, transform)
        return DatasetOverrideGetItem(
            dataset,
            lambda idx: dataset[idx].image,
        )


class MVTecLOCO(CachedDataset):
    def __init__(
        self,
        path: Path | None = None,
    ):
        super().__init__("mvtec_loco", _dataset_path(path, "mvtec_loco_anomaly_detection"))

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        meta_file = data_dir / "meta.json"
        with open(meta_file, "r") as f:
            data = json.load(f)

        category_datas: dict[str, list[MetaSample]] = {}
        # 只使用 test 数据进行评估
        for category, samples_data in data["test"].items():
            samples: list[MetaSample] = []

            for sample in samples_data:
                img_path = data_dir / sample["img_path"]
                is_anomaly = sample["anomaly"] == 1

                if is_anomaly and sample["mask_path"]:
                    mask_path = data_dir / sample["mask_path"]
                    mask_path_str = str(mask_path)
                else:
                    mask_path_str = None

                samples.append(
                    MetaSample(
                        image_path=str(img_path),
                        mask_path=mask_path_str,
                        label=is_anomaly,
                    )
                )

            category_datas[category] = samples

        return category_datas


class MPDD(MVTecLike):
    def __init__(
        self,
        path: Path | None = None,
    ):
        super().__init__("MPDD", _dataset_path(path, "MPDD"))


class BTech(MVTecLike):
    good_category = "ok"

    def __init__(
        self,
        path: Path | None = None,
    ):
        super().__init__("BTAD", _dataset_path(path, "BTech_Dataset_transformed"))


class _3CAD(MVTecLike):
    def __init__(
        self,
        path: Path | None = None,
    ):
        super().__init__("3CAD", _dataset_path(path, "3CAD"))

if __name__ == "__main__":
    repro.init(42)
    mvtec = MVTecAD()
    for category in mvtec.get_categories():
        mvtec.generate_samples_view(category)
    visa = VisA()
    for category in visa.get_categories():
        visa.generate_samples_view(category)