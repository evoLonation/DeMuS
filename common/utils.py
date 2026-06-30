from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, make_dataclass
import datetime
import hashlib
import inspect
from pathlib import Path
import traceback
from typing import Any, Callable, Generic, SupportsIndex, TypeVar, ParamSpec
import sys
import h5py
import torch.nn as nn


def _returns_nn_module_call(*args):
    return nn.Module.__call__


_P = ParamSpec("_P")
_R = TypeVar("_R")


def generate_call_signature(
    forward_func: Callable[_P, _R],
) -> Callable[..., Callable[_P, _R]]:
    return _returns_nn_module_call


@contextmanager
def redirect_stdout_stderr(path: Path, final: Callable | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Logging to {path}")
    with path.open("a", buffering=1) as f:
        with redirect_stdout(f), redirect_stderr(f):
            try:
                yield
            except Exception as e:
                traceback.print_exc()
                print(f"Error occurs: {e}")
                raise
            finally:
                if final is not None:
                    final()


@contextmanager
def may_redirect_stdout_stderr(path: Path | None):
    if path is not None:
        with redirect_stdout_stderr(
            path, final=lambda: print("End Time:", datetime.datetime.now())
        ):
            print("Start Time:", datetime.datetime.now())
            yield
    else:
        try:
            print("Start Time:", datetime.datetime.now())
            yield
        finally:
            print("End Time:", datetime.datetime.now())


@contextmanager
def h5writer(save_path: Path):
    tmp_save_path = save_path.with_suffix(".tmp")
    try:
        with h5py.File(tmp_save_path, "w") as h5f:
            yield h5f
    except BaseException:
        if tmp_save_path.exists():
            tmp_save_path.unlink()
        raise
    tmp_save_path.rename(save_path)


@contextmanager
def h5reader(load_path: Path):
    with h5py.File(load_path, "r") as h5f:
        yield h5f


def string_to_seed(text: str):
    # 1. 使用 MD5 或 SHA256 (MD5 更快，且足够用于生成种子)
    hash_object = hashlib.md5(text.encode("utf-8"))
    # 2. 将 16 进制字符串转换为整数
    seed = int(hash_object.hexdigest(), 16)
    # 3. 注意：有些库（如 numpy）要求种子在 0 到 2**32 - 1 之间
    return seed % 10000


class NoneType:
    pass


def inject_parameters(**expected_params: Any | tuple[type, Any]):
    """
    装饰器：将指定的关键字参数注入到函数的签名中
    注意：并不会影响函数调用的实际行为，只会让某些库如 Typer 认为这些参数是函数定义的一部分，从而支持命令行自动生成等功能。
    expected_params:
      - name=str               -> 默认值为 None
      - age=(int, 18)          -> 默认值为 18
    """

    def decorator(func):
        # 1. 获取原有的参数签名
        sig = inspect.signature(func)
        parameters = list(sig.parameters.values())

        # 2. 移除原有的 **kwargs 参数（如果有的话）
        parameters = [p for p in parameters if p.kind != inspect.Parameter.VAR_KEYWORD]

        # 3. 添加我们想要的伪造参数
        for name, value in expected_params.items():
            if isinstance(value, tuple):
                if len(value) != 2:
                    raise ValueError(
                        f"Parameter '{name}' expects (type_hint, default), got {value!r}"
                    )
                type_hint, default = value
            else:
                type_hint = value
                default = None

            index = next((i for i, x in enumerate(parameters) if x.name == name), None)
            assert (
                index is None
            ), f"Parameter '{name}' already exists in the function signature."
            if index is not None:
                origin_hint = parameters[index].annotation
                assert (
                    type_hint == origin_hint
                ), f"Parameter '{name}' already exists with a different type hint: {origin_hint} vs {type_hint}"
                # raise RuntimeWarning(f"Parameter '{name}' already exists in the function signature. Skipping addition.")
                continue
            new_param = inspect.Parameter(
                name,
                inspect.Parameter.KEYWORD_ONLY,  # 强制作为选项 (Option)
                default=default,
                annotation=type_hint,  # 设置类型标注
            )
            parameters.append(new_param)

        # 4. 重新构建签名并覆盖原函数
        func.__signature__ = sig.replace(parameters=parameters)
        return func

    return decorator


def inject_func_parameters(source: Callable[..., Any]):
    """
    将 source 的显式参数注入到 func 的签名中。
    """

    def decorator(func):
        source_sig = inspect.signature(source)
        kwargs = {}
        for source_param in source_sig.parameters.values():
            if source_param.kind == inspect.Parameter.VAR_KEYWORD:
                continue
            if source_param.default is inspect.Parameter.empty:
                kwargs[source_param.name] = source_param.annotation
            else:
                kwargs[source_param.name] = (
                    source_param.annotation,
                    source_param.default,
                )
        return inject_parameters(**kwargs)(func)

    return decorator


class Mixinable[Derived]:
    _class_cache: dict[tuple[type, type], type] = {}

    @staticmethod
    def _get_or_create_mixin_class(mixin_cls: type, prev_cls: type) -> type:
        # 生成缓存 key，避免重复创建类
        cache_key = (mixin_cls, prev_cls)
        if cache_key not in Mixinable._class_cache:
            # 动态创建一个新类
            # 这个新类同时继承自：上一层的类 + 当前的 Mixin 类
            new_cls_name = f"{mixin_cls.__name__}_{prev_cls.__name__}"
            print(f"Creating new class: {new_cls_name}")

            new_cls = make_dataclass(
                cls_name=new_cls_name,
                fields=[],  # 字段定义通过继承自动获取，这里留空
                bases=(mixin_cls, prev_cls),
            )
            new_cls.__module__ = __name__
            globals()[new_cls_name] = new_cls
            Mixinable._class_cache[cache_key] = new_cls
        return Mixinable._class_cache[cache_key]

    def _extend_instance(self, mixin_obj: Any) -> Derived:
        """
        prev_obj: 上一层返回的数据对象 (例如 Data 实例)
        mixin_cls: 当前层想要附加的数据定义 (例如 DataB 类)
        new_fields: 当前层新增字段的具体值 (b=100)
        当前实现将 mixin_cls 排在前面, 保证先调用 mixin_cls 的同名方法
        """
        prev_cls = self.__class__
        mixin_cls = mixin_obj.__class__

        new_cls = self._get_or_create_mixin_class(mixin_cls, prev_cls)

        # 将旧对象的属性解包，加上新属性，实例化新类
        # 使用 vars() 获取属性字典，比 asdict() 更轻量（浅拷贝）
        combined_kwargs = {**vars(self), **vars(mixin_obj)}
        return new_cls(**combined_kwargs)

    # 支持 pickle 序列化
    def __reduce_ex__(self, protocol: SupportsIndex):
        cls = self.__class__
        bases = cls.__bases__
        if len(bases) >= 2 and "_" in cls.__name__:
            mixin_cls, prev_cls = bases[0], bases[1]
            state = vars(self)
            return (_rebuild_mixinable_instance, (mixin_cls, prev_cls, state))
        return object.__reduce_ex__(self, protocol)


def _rebuild_mixinable_instance(mixin_cls: type, prev_cls: type, state: dict[str, Any]):
    new_cls = Mixinable._get_or_create_mixin_class(mixin_cls, prev_cls)
    return new_cls(**state)


if __name__ == "__main__":

    @dataclass
    class TestMixin(Mixinable["TestMixin"]):
        foo: int

    @dataclass
    class DataA:
        a: str

    test = TestMixin(1)
    data_a = DataA("hello")
    extended = test._extend_instance(data_a)
    assert isinstance(extended, TestMixin) and isinstance(extended, DataA)
    print(extended)
