from typing import Any, Callable
import importlib
import sys
import types
import torch
from torch import nn
from torch.utils.data import DataLoader
from pathlib import Path
from dataclasses import dataclass

from common import repro


def get_model_dynamic_state_keys(model: nn.Module) -> set:
    """
    获取模型中动态状态（可训练参数和缓冲区）的键集合。
    1. 所有的缓冲区 (Buffers)
    2. 仅可训练的 (requires_grad=True) 参数 (Parameters)
    """
    # 不一定在 state_dict 中
    buffer_ids = {buf.data_ptr() for buf in model.buffers()}
    trainable_ids = {
        param.data_ptr() for param in model.parameters() if param.requires_grad
    }
    parameter_ids = {param.data_ptr() for param in model.parameters()}
    all_data_ids = set.union(parameter_ids, buffer_ids)

    dynamic_keys = set()
    for name, value in model.state_dict().items():
        data_ptr = value.data_ptr()
        assert data_ptr in all_data_ids, f"{name} (type {type(value)})"
        if data_ptr in buffer_ids:
            # 缓冲区
            dynamic_keys.add(name)
        elif data_ptr in trainable_ids:
            # 可训练参数
            dynamic_keys.add(name)
        else:
            # 冻结参数，跳过
            pass
    return dynamic_keys


def get_model_dynamic_state_dict(model: nn.Module) -> dict:
    dynamic_state_dict = {}
    dynamic_keys = get_model_dynamic_state_keys(model)
    state_dict = model.state_dict()
    for key in dynamic_keys:
        dynamic_state_dict[key] = state_dict[key]
    print(f"Dynamic state: {dynamic_state_dict.keys()}")
    return dynamic_state_dict


def load_model_dynamic_state_dict(model: nn.Module, dynamic_state_dict: dict):
    full_state_dict = model.state_dict()
    dynamic_keys = get_model_dynamic_state_keys(model)
    assert set(dynamic_state_dict.keys()) == dynamic_keys, (
        set(dynamic_state_dict.keys()),
        dynamic_keys,
    )
    for key, value in dynamic_state_dict.items():
        full_state_dict[key] = value
    model.load_state_dict(full_state_dict)


type StateMapper = Callable[[dict[str, Any]], dict[str, Any]]


def _register_legacy_checkpoint_module_aliases() -> None:
    """
    注册旧 checkpoint pickle 路径到当前模块的兼容映射。

    早期实验保存的 checkpoint 中，TrainCheckpointState 的 pickle 模块路径为
    evaluator.checkpoint；当前仓库中该类已经迁移到 train.checkpoint。pickle 反序列化
    依赖原始模块路径，因此这里在检测到旧路径缺失时，将旧模块名映射到当前模块。
    """
    current_module = sys.modules[__name__]
    legacy_module_name = "evaluator.checkpoint"
    legacy_package_name, legacy_attr_name = legacy_module_name.rsplit(".", maxsplit=1)

    try:
        legacy_package = importlib.import_module(legacy_package_name)
    except ModuleNotFoundError:
        legacy_package = types.ModuleType(legacy_package_name)
        legacy_package.__path__ = []
        sys.modules[legacy_package_name] = legacy_package

    sys.modules.setdefault(legacy_module_name, current_module)
    setattr(legacy_package, legacy_attr_name, sys.modules[legacy_module_name])


@dataclass
class TrainCheckpointState:
    rng_global_state: repro.GlobalRNGStates
    model: dict
    optimizer: dict
    dataloaders: dict[str, dict]

    @staticmethod
    def get_ckpt_file_name(
        result_dir: Path, epoch_num: int, step_num: int | None = None
    ) -> Path:
        if step_num is None:
            return result_dir / "ckpt" / f"ckpt_epoch_{epoch_num}.pt"
        return result_dir / "ckpt" / f"ckpt_epoch_{epoch_num}_step_{step_num}.pt"

    @staticmethod
    def from_ckpt(
        result_dir: Path, epoch_num: int, step_num: int | None = None
    ) -> "TrainCheckpointState":
        ckpt_file = TrainCheckpointState.get_ckpt_file_name(
            result_dir, epoch_num, step_num
        )
        try:
            return torch.load(ckpt_file.as_posix(), weights_only=False)
        except ModuleNotFoundError as error:
            if error.name != "evaluator.checkpoint":
                raise
            _register_legacy_checkpoint_module_aliases()
            return torch.load(ckpt_file.as_posix(), weights_only=False)

    def to_ckpt(self, result_dir: Path, epoch_num: int, step_num: int | None = None):
        ckpt_file = TrainCheckpointState.get_ckpt_file_name(
            result_dir, epoch_num, step_num
        )
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_ckpt_file = ckpt_file.with_suffix(".pt.tmp")
        torch.save(self, tmp_ckpt_file.as_posix())
        tmp_ckpt_file.rename(ckpt_file)

    @staticmethod
    def save_ckpt(
        result_dir: Path,
        epoch_num: int,
        step_num: int | None = None,
        *,
        model: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        dataloaders: dict[str, DataLoader] | None = None,
    ):
        checkpoint_state = TrainCheckpointState(
            rng_global_state=repro.GlobalRNGStates.from_current(),
            model=get_model_dynamic_state_dict(model) if model is not None else {},
            optimizer=optimizer.state_dict() if optimizer is not None else {},
            dataloaders=(
                {
                    name: repro.get_dataloader_state(dataloader)
                    for name, dataloader in dataloaders.items()
                }
                if dataloaders is not None
                else {}
            ),
        )
        checkpoint_state.to_ckpt(result_dir, epoch_num, step_num)

    @staticmethod
    def load_ckpt(
        result_dir: Path,
        epoch_num: int,
        step_num: int | None = None,
        *,
        model: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        dataloaders: dict[str, DataLoader] | None = None,
        strict: bool = True,
        apply_rng_state: bool = True,
        model_mapper: StateMapper = lambda x: x,
    ):
        if strict:
            assert model is not None
            assert optimizer is not None
            assert dataloaders is not None
        checkpoint_state = TrainCheckpointState.from_ckpt(result_dir, epoch_num, step_num)
        if apply_rng_state:
            repro.GlobalRNGStates.apply(checkpoint_state.rng_global_state)
        if model is not None:
            state_dict = model_mapper(checkpoint_state.model)
            load_model_dynamic_state_dict(model, state_dict)
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint_state.optimizer)
        if dataloaders is not None:
            for name, dataloader in dataloaders.items():
                repro.set_dataloader_state(
                    dataloader, checkpoint_state.dataloaders[name]
                )
