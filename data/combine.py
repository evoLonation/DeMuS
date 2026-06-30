from data.base import Dataset
from data.detection_dataset import DetectionDataset
from data.utils import Transform


class CombinedDataset(DetectionDataset):
    def __init__(self, datasets: list[DetectionDataset]):
        self.datasets = datasets
        self.category_to_dataset: dict[str, DetectionDataset] = {}
        categories: list[str] = []
        for dataset in datasets:
            for category in dataset.get_categories():
                category = dataset.get_name() + "/" + category
                if category in self.category_to_dataset:
                    raise ValueError(f"Duplicate category: {category}")
                self.category_to_dataset[category] = dataset
                categories.append(category)
        name = "+".join([dataset.get_name() for dataset in datasets])
        super().__init__(name, categories=categories)

    def get_tensor(self, category: str, transform: Transform):
        sub_category = category.split("/", 1)[1]
        return self.category_to_dataset[category].get_tensor(sub_category, transform)

    def get_data_size(self, category: str) -> int:
        sub_category = category.split("/", 1)[1]
        return self.category_to_dataset[category].get_data_size(sub_category)

    def get_labels(self, category: str) -> Dataset[bool]:
        sub_category = category.split("/", 1)[1]
        return self.category_to_dataset[category].get_labels(sub_category)

    def get_anomaly_types(self, category: str) -> Dataset[str | None]:
        sub_category = category.split("/", 1)[1]
        return self.category_to_dataset[category].get_anomaly_types(sub_category)
