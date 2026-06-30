from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd


@dataclass
class ScoresResult:
    indices: list[int] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)

    def write_csv(
        self,
        path: Path,
    ):
        """将评分写入CSV文件"""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for idx, img_path, score in zip(
                self.indices, self.image_paths, self.scores
            ):
                f.write(f"{idx},{img_path},{score:.4f}\n")

    @staticmethod
    def from_csv(
        scores_csv: Path,
        order_by_index: bool = False,
        order_by_score: bool = False,
    ) -> "ScoresResult":
        """读取评分CSV文件"""
        df = pd.read_csv(scores_csv, header=None)
        csv_indices = df.iloc[:, 0].tolist()
        csv_image_paths = df.iloc[:, 1].tolist()
        csv_scores = df.iloc[:, 2].tolist()
        if order_by_index or order_by_score:
            if order_by_index:
                sorted_data = sorted(
                    zip(csv_indices, csv_image_paths, csv_scores), key=lambda x: x[0]
                )
            else:
                sorted_data = sorted(
                    zip(csv_indices, csv_image_paths, csv_scores), key=lambda x: x[2]
                )
            csv_indices, csv_image_paths, csv_scores = zip(*sorted_data)
            csv_indices = list(csv_indices)
            csv_image_paths = list(csv_image_paths)
            csv_scores = list(csv_scores)
        return ScoresResult(
            indices=csv_indices,
            image_paths=csv_image_paths,
            scores=csv_scores,
        )
