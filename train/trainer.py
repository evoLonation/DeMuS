from abc import abstractmethod
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
import torch
import torch.nn as nn
from dataclasses import asdict, dataclass, field
from contextlib import redirect_stdout, redirect_stderr
from torch.utils.data import RandomSampler
from pathlib import Path
import datetime
import pytz
from tqdm import tqdm
from typing import Callable, Dict, Any, Tuple, overload, TypeVar, Generic, override
from common.image_size import ImageSize
from data.detection_dataset import DetectionDataset
from evaluator.detector import TensorDetector
from evaluator.evaluation import evaluation_detection
from evaluator.sampler import random_sampler_getter
from common import repro
from .checkpoint import StateMapper, TrainCheckpointState
import dacite


@dataclass
class BaseTrainConfig:
    lr: float = 1e-4
    batch_size: int = 8
    num_epochs: int = 10
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_model_only: bool = False
    log_every_step: int | None = None
    save_every_step: int | None = None


ConfigT = TypeVar("ConfigT", bound=BaseTrainConfig)
ModelT = TypeVar("ModelT", bound=nn.Module)


# --- 全局状态类 (通用) ---
@dataclass
class GlobalTrainState(Generic[ConfigT]):
    config: ConfigT
    done: bool = False
    trained_epoch: int = 0
    start_time: str | None = None
    end_time: str | None = None
    # 使用字典存储各种 loss 历史，扩展性更强
    history: Dict[str, list] = field(default_factory=dict)

    @staticmethod
    def get_save_path(result_dir: Path) -> Path:
        return result_dir / "total_state.json"

    def save(self, result_dir: Path):
        # 重命名、修改、重命名
        tmp_path = self.get_save_path(result_dir).with_suffix(".tmp")
        tmp_path.write_text(json.dumps(asdict(self), indent=4))
        tmp_path.rename(self.get_save_path(result_dir))

    @staticmethod
    def load(result_dir: Path, real_config_type: type) -> "GlobalTrainState[ConfigT]":
        return dacite.from_dict(
            data_class=GlobalTrainState[real_config_type],
            data=json.loads(GlobalTrainState.get_save_path(result_dir).read_text()),
            config=dacite.Config(cast=[tuple]),  # 支持 tuple 类型
        )


# --- 抽象训练器基类 ---
class BaseTrainer(Generic[ConfigT, ModelT]):
    base_dir: Path
    model_type: type[nn.Module]
    config_type: type[BaseTrainConfig]

    @overload
    def __init__(
        self,
        config: ConfigT,
        name: str | None = None,
    ): ...
    @overload
    def __init__(
        self,
        resume_name: str,
    ): ...

    def __init__(
        self,
        *args: Any,
        **kwargs: Any,
    ):
        if "config" in kwargs or (
            len(args) > 0 and isinstance(args[0], BaseTrainConfig)
        ):
            config = kwargs.get("config", args[0] if len(args) > 0 else None)
            name = kwargs.get("name", args[1] if len(args) > 1 else None)
            self._new(config=config, name=name)
        else:
            resume_name = kwargs.get("resume_name", args[0] if len(args) > 0 else None)
            self._new(resume_name=resume_name)

    def _check_static_members(self):
        assert hasattr(self, "base_dir")
        assert hasattr(self, "config_type")
        assert hasattr(self, "model_type")

    @staticmethod
    def _now_str() -> str:
        return datetime.datetime.now(pytz.timezone("Asia/Shanghai")).isoformat()

    def _new(
        self,
        config: ConfigT | None = None,
        name: str | None = None,
        resume_name: str | None = None,
    ):
        self._check_static_members()
        if config is not None:
            self.state: GlobalTrainState[ConfigT] = GlobalTrainState(config)
            self.state.start_time = self._now_str()
            self.result_dir = self.gen_result_dir(name)
            # 检查是否已经存在，如果存在且已经训练了至少一个回合则报错
            if self.state.get_save_path(self.result_dir).exists():
                loaded_state = GlobalTrainState.load(self.result_dir, self.config_type)
                if loaded_state.trained_epoch > 0:
                    raise ValueError(
                        f"Result directory {self.result_dir} already exists and has trained epochs."
                    )
                else:
                    print(
                        f"Warning: Result directory {self.result_dir} already exists but has no trained epochs. Overwriting."
                    )
            self.result_dir.mkdir(parents=True, exist_ok=True)
            self.state.save(self.result_dir)
            self.resume_dir = None
        else:
            assert resume_name is not None
            self.resume_dir = self.gen_result_dir(resume_name)
            self.state: GlobalTrainState[ConfigT] = GlobalTrainState.load(
                self.resume_dir, self.config_type
            )
            self.result_dir = self.resume_dir
            self.result_dir.mkdir(parents=True, exist_ok=True)

        self.config = self.state.config
        if self.resume_dir is not None and self.config.save_model_only:
            raise ValueError(
                "Cannot resume training when save_model_only=True; only model checkpoints were saved."
            )

        # 将由子类初始化
        self.model: ModelT | None = None
        self.optimizer: torch.optim.Optimizer | None = None

        # step 级状态（仅用于可选日志/ckpt，不影响原 epoch 逻辑）
        self.global_step = 0
        self._current_epoch = 0
        self._step_in_epoch = 0
        self.step_loss_path = self.result_dir / "step_loss.json"
        if self.resume_dir is not None and self.step_loss_path.exists():
            last_line = ""
            with self.step_loss_path.open("r") as f:
                for line in f:
                    if line.strip():
                        last_line = line
            if last_line:
                try:
                    payload = json.loads(last_line)
                    self.global_step = int(payload.get("global_step", 0))
                except Exception:
                    self.global_step = 0

    def get_name(self) -> str:
        return self.result_dir.name

    def get_result_dir(self) -> Path:
        return self.result_dir

    @classmethod
    def gen_result_dir(cls, name: str | None) -> Path:
        if name is None:
            now = datetime.datetime.now(pytz.timezone("Asia/Shanghai"))
            name = now.strftime("%m.%d_%H:%M:%S")
        return cls.base_dir / name

    @classmethod
    @abstractmethod
    def setup_model(cls, config: ConfigT) -> ModelT:
        """子类必须实现：返回模型实例"""
        ...

    @classmethod
    @abstractmethod
    def setup_optimizer(cls, config: ConfigT, model: ModelT) -> torch.optim.Optimizer:
        """子类必须实现：返回优化器"""
        ...

    @abstractmethod
    def setup_other_components(self):
        """子类可选实现：设置其他组件，如数据集、数据加载器等"""
        ...

    @abstractmethod
    def train_one_epoch(self, epoch: int, model: ModelT) -> Dict[str, float]:
        """子类必须实现：执行一个Epoch的训练，返回 log metrics 字典"""
        ...

    def after_epoch_saved(self, epoch: int):
        """子类可选实现：在每个 epoch 保存后执行的操作"""
        ...

    @classmethod
    def get_trained_model(
        cls,
        name: str,
        epoch: int,
        step: int | None = None,
        mapper: StateMapper | None = None,
        wait_time: float | None = None,
    ) -> ModelT:
        """工具方法：加载指定训练结果的模型"""
        result_dir = cls.gen_result_dir(name)
        if wait_time is not None:
            total_time = 0
            wait_interval = 10
            while not TrainCheckpointState.get_ckpt_file_name(
                cls.gen_result_dir(name), epoch, step
            ).exists():
                if total_time % 60 == 0:
                    print(
                        f"Waiting for model {name} epoch {epoch} step {step} to be available... waited {total_time} seconds."
                    )
                total_time += wait_interval
                time.sleep(wait_interval)
                if total_time > wait_time:
                    raise TimeoutError(
                        f"Timeout waiting for model {name} epoch {epoch} step {step} after {total_time} seconds."
                    )
        config: ConfigT = GlobalTrainState.load(result_dir, cls.config_type).config
        model = cls.setup_model(config)
        TrainCheckpointState.load_ckpt(
            result_dir,
            epoch,
            step,
            model=model,
            strict=False,
            apply_rng_state=False,
            model_mapper=mapper if mapper is not None else lambda x: x,
        )
        return model

    @classmethod
    def compact_only_model(cls, name: str):
        result_dir = cls.gen_result_dir(name)
        state = GlobalTrainState.load(result_dir, cls.config_type)
        config: ConfigT = state.config
        if not config.save_model_only:
            for epoch_num in tqdm(range(0, state.trained_epoch + 1)):
                ckpt_file = TrainCheckpointState.get_ckpt_file_name(
                    result_dir, epoch_num
                )
                if not ckpt_file.exists():
                    raise RuntimeWarning(
                        f"Checkpoint file {ckpt_file} does not exist; cannot compact."
                    )
                    continue
                checkpoint_state = TrainCheckpointState.from_ckpt(result_dir, epoch_num)
                slim_state = TrainCheckpointState(
                    rng_global_state=checkpoint_state.rng_global_state,
                    model=checkpoint_state.model,
                    optimizer={},
                    dataloaders={},
                )
                slim_state.to_ckpt(result_dir, epoch_num)
            config.save_model_only = True
            state.save(result_dir)

    def optimize_step(self, loss: torch.Tensor):
        """工具方法：执行标准优化步骤"""
        assert self.optimizer is not None
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def _append_step_loss(self, payload: dict[str, Any]):
        with self.step_loss_path.open("a") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _save_step_ckpt(self, epoch: int, step_in_epoch: int):
        assert self.model is not None
        with repro.RNGStateChecker():
            TrainCheckpointState.save_ckpt(
                self.result_dir,
                epoch,
                step_num=step_in_epoch,
                model=self.model,
                optimizer=(None if self.config.save_model_only else self.optimizer),
            )

    def _record_step_event(self, loss_dict: dict[str, float]):
        step_in_epoch = self._step_in_epoch + 1
        epoch = self._current_epoch
        global_step = self.global_step + 1

        if (
            self.config.log_every_step is not None
            and self.config.log_every_step > 0
            and global_step % self.config.log_every_step == 0
        ):
            payload = {
                "time": self._now_str(),
                "epoch": epoch,
                "step": step_in_epoch,
                "global_step": global_step,
                "loss": loss_dict,
            }
            self._append_step_loss(payload)
            msg = [
                f"[train-step] epoch={epoch}",
                f"step={step_in_epoch}",
                f"global_step={global_step}",
            ]
            for k, v in loss_dict.items():
                msg.append(f"{k}={v:.6f}")
            tqdm.write(" ".join(msg))

        if (
            self.config.save_every_step is not None
            and self.config.save_every_step > 0
            and global_step % self.config.save_every_step == 0
        ):
            self._save_step_ckpt(epoch=epoch, step_in_epoch=step_in_epoch)

        self._step_in_epoch += 1
        self.global_step += 1

    def _clear_epoch_loss_history(self):
        if hasattr(self, "epoch_loss_history"):
            del self.epoch_loss_history
            del self.last_loss_idx

    def record_loss(self, **loss_dict: float):
        if not hasattr(self, "epoch_loss_history"):
            self.epoch_loss_history = {}
            self.last_loss_idx = 0
            for key in loss_dict:
                self.epoch_loss_history[key] = []
        for key in loss_dict:
            self.epoch_loss_history[key].append(loss_dict[key])
        self._record_step_event(loss_dict)

    def print_loss(self):
        for key, values in self.epoch_loss_history.items():
            avg_value = sum(values[self.last_loss_idx :]) / len(
                values[self.last_loss_idx :]
            )
            print(f"{key:15}: {avg_value:.4f}")
        self.last_loss_idx = len(next(iter(self.epoch_loss_history.values())))

    def compute_total_avg_loss(self) -> dict[str, float]:
        avg_losses = {}
        for key, values in self.epoch_loss_history.items():
            avg_value = sum(values) / len(values)
            avg_losses[key] = avg_value
        return avg_losses

    def run(self):
        """通用的训练主循环"""
        self.model = self.setup_model(self.config)
        self.optimizer = self.setup_optimizer(self.config, self.model)
        self.setup_other_components()

        # 断点加载逻辑
        if self.resume_dir is not None:
            if self.config.save_model_only:
                raise ValueError(
                    "Cannot resume training when save_model_only=True; only model"
                    " checkpoints were saved."
                )
            start_epoch = self.state.trained_epoch
            TrainCheckpointState.load_ckpt(
                self.resume_dir,
                start_epoch,
                strict=False,
                model=self.model,
                optimizer=self.optimizer,
            )
        else:
            start_epoch = 0
            TrainCheckpointState.save_ckpt(
                self.result_dir,
                0,
                model=self.model,
                optimizer=(None if self.config.save_model_only else self.optimizer),
            )
            if (
                self.config.save_every_step is not None
                and self.config.save_every_step > 0
            ):
                self._save_step_ckpt(epoch=0, step_in_epoch=0)

        # Epoch 循环
        for epoch in tqdm(
            range(start_epoch + 1, self.config.num_epochs + 1),
            initial=start_epoch,
            total=self.config.num_epochs,
            desc="Epoch",
            mininterval=0.1 if sys.stdout.isatty() else 10,
        ):
            self._current_epoch = epoch
            self._step_in_epoch = 0

            # 执行用户定义的具体训练逻辑
            self._clear_epoch_loss_history()
            metrics = self.train_one_epoch(epoch, self.model)

            # 打印日志
            log_str = f"Epoch {epoch}"
            for k, v in metrics.items():
                log_str += f", {k}: {v:.4f}"
            tqdm.write(log_str)

            # 更新状态和保存
            with repro.RNGStateChecker():
                TrainCheckpointState.save_ckpt(
                    self.result_dir,
                    epoch,
                    model=self.model,
                    optimizer=(None if self.config.save_model_only else self.optimizer),
                )
                self.state.trained_epoch = epoch
                for k, v in metrics.items():
                    if k not in self.state.history:
                        self.state.history[k] = []
                    self.state.history[k].append(v)

                if epoch == self.config.num_epochs:
                    self.state.done = True
                    if self.state.end_time is None:
                        self.state.end_time = self._now_str()
                self.state.save(self.result_dir)

            self.after_epoch_saved(epoch)


@dataclass
class EvalDatasetInfo:
    dataset: DetectionDataset
    epochs: list[int]
    sub_dir: str | None = None


# --- MuSc 特定训练器 ---
@dataclass
class BaseEvalConfig:
    batch_size: int = 4
    dataset_infos: list[EvalDatasetInfo] = field(default_factory=list)
    metrics_device: str = "cuda" if torch.cuda.is_available() else "cpu"
    wait_time: float = 3600.0  # seconds


# MuScModelT = TypeVar("MuScModelT", bound=BaseModel)

EvalConfigT = TypeVar("EvalConfigT", bound=BaseEvalConfig)


class EvaluateTrainer(
    BaseTrainer[ConfigT, ModelT], Generic[ConfigT, ModelT, EvalConfigT]
):
    eval_config_type: type[BaseEvalConfig]

    @override
    def _check_static_members(self):
        super()._check_static_members()
        assert hasattr(self, "eval_config_type")

    @classmethod
    @abstractmethod
    def get_detector(
        cls, model: ModelT, config_eval: EvalConfigT, epoch: int
    ) -> TensorDetector:
        """子类必须实现：根据模型返回对应的检测器实例"""
        ...

    @classmethod
    def evaluate(cls, name: str, config_eval: EvalConfigT, log_file: bool = False):
        base_path = cls.gen_result_dir(name) / "evaluation"
        for epoch in sorted(
            set([ep for unit in config_eval.dataset_infos for ep in unit.epochs])
        ):
            for unit in config_eval.dataset_infos:
                if epoch not in unit.epochs:
                    continue
                dataset = unit.dataset
                if unit.sub_dir is not None:
                    path = base_path / unit.sub_dir
                else:
                    path = base_path
                if log_file:
                    log_path = path / "evaluation.log"
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    print(f"Logging evaluation to {log_path}")
                    with log_path.open("a", buffering=1) as f:
                        with redirect_stdout(f), redirect_stderr(f):
                            print("Evaluate Start Time:", datetime.datetime.now())
                            try:
                                cls._evaluate(path, name, dataset, epoch, config_eval)
                            except Exception as e:
                                traceback.print_exc()
                                print(f"Evaluation failed: {e}")
                                raise
                            finally:
                                print("Evaluate End Time:", datetime.datetime.now())
                else:
                    cls._evaluate(path, name, dataset, epoch, config_eval)
                    torch.cuda.empty_cache()

    @classmethod
    def _evaluate(
        cls,
        path: Path,
        name: str,
        dataset: DetectionDataset,
        epoch: int,
        config_eval: EvalConfigT,
    ):
        model = cls.get_trained_model(name, epoch, wait_time=config_eval.wait_time)
        detector = cls.get_detector(model, config_eval, epoch)
        print(f"Evaluating {dataset.get_name()} for epoch {epoch}...")
        evaluation_detection(
            path=path,
            detector=detector,
            dataset=dataset,
            batch_size=config_eval.batch_size,
            sampler_getter=random_sampler_getter,
            save_anomaly_score=True,
            metrics_device=torch.device(config_eval.metrics_device),
        )
