<!-- path-sync copy -n hunterhogan -->
# torch_einops_kit

Typed tensor-shaping, masking, padding, device-routing, lightweight `nn.Module` adapters, and checkpoint utilities for PyTorch and `einops`.

<!-- === DO_NOT_EDIT: path-sync badges === -->
[![PyPI version](https://img.shields.io/pypi/v/torch-einops-kit)](https://pypi.org/project/torch-einops-kit/)
[![Python requirement](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fhunterhogan%2Ftorch_einops_kit%2Fmain%2Fpyproject.toml&logo=python)](https://github.com/hunterhogan/torch_einops_kit/blob/main/pyproject.toml)
[![PyPI development status](https://img.shields.io/pypi/status/torch-einops-kit)](https://pypi.org/project/torch-einops-kit/)
[![PyPI typing classification](https://img.shields.io/pypi/types/torch-einops-kit)](https://pypi.org/project/torch-einops-kit/)
<!-- === OK_EDIT: path-sync badges === -->

[![pip install torch-einops-kit](https://img.shields.io/badge/pip_install-torch--einops--kit-gray.svg?labelColor=blue)](https://pypi.org/project/torch-einops-kit/)
[![uv add torch-einops-kit](https://img.shields.io/badge/uv_add-torch--einops--kit-gray.svg?labelColor=blue)](https://pypi.org/project/torch-einops-kit/)

This repository is a superset of [`lucidrains/torch-einops-utils`](https://github.com/lucidrains/torch-einops-utils). The upstream repository is a compact collection of small utilities that show up repeatedly in lucidrains model repositories. `torch_einops_kit` keeps that role. The main difference is emphasis. This fork adds roughly 6000 lines of tests, typing, and docstrings, optimizes some of the original utility functions, and expands the original test suite from about 30 tests to roughly 1230 tests total so the utility layer is easier to trust, easier to search, and easier to apply correctly.

`torch_einops_kit` is most useful when combined with other lucidrains repositories. Repositories such as [`dreamer4`](https://github.com/lucidrains/dreamer4), [`metacontroller`](https://github.com/lucidrains/metacontroller), [`mimic-video`](https://github.com/lucidrains/mimic-video), [`pi-zero-pytorch`](https://github.com/lucidrains/pi-zero-pytorch), [`sdft-pytorch`](https://github.com/lucidrains/sdft-pytorch), and [`locoformer`](https://github.com/lucidrains/locoformer) repeatedly need operations such as `align_dims_left`, `shape_with_replace`, `lens_to_mask`, `pad_sequence`, `safe_cat`, and `pack_with_inverse`. This package centralizes those operations in one typed import surface instead of re-implementing the same tensor utility layer in each model repository.

If you already know `torch-einops-utils`, `torch_einops_kit` began as a typed substitute for that package and has since grown into a superset. In addition to everything from `torch-einops-utils`, this repository centralizes small utility functions that appear repeatedly in other lucidrains model repositories but were never collected in one place, such as `l2norm`, `once`, `pack_one`, and `unpack_one`. The function family remains the same kind: small PyTorch and `einops` helpers for shape work, masks, padding, optional tensors, PyTree traversal, device routing, lightweight `nn.Module` adaptation, and checkpoint reconstruction. The import path is `torch_einops_kit`, not `torch_einops_utils`. The relationship is conceptual, not literal import-path compatibility.

Use `torch_einops_kit` when you want strict typing, a `py.typed` marker, focused modules, extensive tests, and docstrings written for both humans and AI assistants. Use upstream when you want the most compact possible version of the same idea.

## At a glance

- Project name: `torch_einops_kit`.
- Import path: `torch_einops_kit`.
- Python requirement: `>=3.11`.
- Runtime dependencies: `torch`, `einops`, `hunterMakesPy`, and `typing-extensions`.
- Root package exports: helper functions, slicing helpers, rank-alignment helpers, mask helpers, safe concatenation helpers, padding helpers, normalization helpers, and PyTree / `einops` helpers.
- Submodules with dedicated imports: `torch_einops_kit.device`, `torch_einops_kit.einops`, `torch_einops_kit.nn`, `torch_einops_kit.save_load`, and `torch_einops_kit.scaleValues`.
- Typing status: the package ships a `py.typed` marker and the repository uses strict type checking.

## Installation

### `uv`

```bash
uv add torch_einops_kit
```

### `pip`

```bash
pip install torch_einops_kit
```

## Import map

Import most tensor helpers from the package root:

```python
from torch_einops_kit import (
    align_dims_left,
    and_masks,
    broadcast_cat,
    lens_to_mask,
    mask_after,
    mask_before,
    maybe,
    once,
    or_masks,
    pad_sequence,
    pad_sequence_and_cat,
    reverse_cumsum,
    safe_cat,
    safe_stack,
    shape_with_replace,
    shift,
    shift_left,
    shift_right,
    slice_at_dim,
    tree_flatten_with_inverse,
    tree_map_tensor,
)
```

Import einops pack and unpack helpers from `torch_einops_kit.einops`:

```python
from torch_einops_kit.einops import (
    pack_one,
    pack_with_inverse,
    unpack_one,
)
```

Import device decorators from `torch_einops_kit.device`:

```python
from torch_einops_kit.device import (
    module_device,
    move_inputs_to_device,
    move_inputs_to_module_device,
)
```

Import lightweight `nn.Module` adapters from `torch_einops_kit.nn`:

```python
from torch_einops_kit.nn import (
    Identity,
    Lambda,
    Sequential,
)
```

Import checkpoint decorators from `torch_einops_kit.save_load`:

```python
from torch_einops_kit.save_load import (
    dehydrate_config,
    rehydrate_config,
    save_load,
)
```

Import normalization and masked-reduction helpers from `torch_einops_kit.scaleValues`:

```python
from torch_einops_kit.scaleValues import (
    exclusive_cumsum,
    l2norm,
    RMSNorm,
    masked_mean,
    reverse_cumsum,
)
```

## Quick examples

### Batch variable-length tensors and build a mask

This example comes directly from the test suite.

```python
import torch

from torch_einops_kit import lens_to_mask, pad_sequence

x = torch.randn(2, 4, 5)
y = torch.randn(2, 3, 5)
z = torch.randn(2, 1, 5)

packed, lens = pad_sequence([x, y, z], dim=1, return_lens=True)
mask = lens_to_mask(lens)

assert packed.shape == (3, 2, 4, 5)
assert lens.tolist() == [4, 3, 1]
assert torch.allclose(mask.sum(dim=-1), lens)
```

### Pack with `einops` and keep an inverse function

This example also comes directly from the test suite.

```python
import torch

from torch_einops_kit import pack_with_inverse

t = torch.randn(3, 12, 2, 2)
packed, inverse = pack_with_inverse(t, "b * d")

assert packed.shape == (3, 24, 2)

restored = inverse(packed)
assert restored.shape == (3, 12, 2, 2)
```

### Decorate a module with save / load helpers

This example is adapted from `tests/test_save_load.py`.

```python
from pathlib import Path

from torch import Tensor, nn

from torch_einops_kit.save_load import save_load


@save_load()
class SimpleNet(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.net = nn.Linear(dim, hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


path = Path("model.pt")
model = SimpleNet(10, 20)
model.save(str(path))

restored = SimpleNet.init_and_load(str(path))
assert restored.dim == 10
assert restored.hidden_dim == 20
```

## Root API reference

### Optional-value and structure helpers

| Name                           | Contract                                                                                                                                                                                                                      |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `exists(v)`                    | Returns `True` exactly when `v is not None`. Falsy values such as `0`, `False`, and `[]` still count as existing values. The return type is a `TypeGuard`, so static analyzers narrow the type after the check.               |
| `default(v, d)`                | Returns `v` when `v` exists. Returns `d` when `v is None`.                                                                                                                                                                    |
| `compact(arr)`                 | Removes every `None` value from `arr` and returns a `list` of the remaining values.                                                                                                                                           |
| `divisible_by(num, den)`       | Returns `False` when `den == 0`. Otherwise returns whether `num % den == 0`.                                                                                                                                                  |
| `identity(t, *args, **kwargs)` | Returns `t` unchanged and ignores every extra argument. Useful as a no-op callable.                                                                                                                                           |
| `first(arr)`                   | Returns `arr[0]`. Use `first` when the sequence supports integer indexing and index `0` is valid.                                                                                                                             |
| `map_values(fn, v)`            | Recursively applies `fn` to every leaf value inside nested `list`, `tuple`, and `dict` structures, and to each rebuilt `dict`. Container shape is preserved.                                                                  |
| `maybe(fn)`                    | Wraps `fn` so the wrapped callable returns `None` when the first argument is `None`. When `fn` itself is `None`, `maybe(None)` returns `identity`.                                                                            |
| `once(fn)`                     | Wraps `fn` so the wrapped callable executes at most once. On the first call the function runs and returns its result. On every subsequent call the wrapper returns `None` without calling `fn`.                               |
| `safe(fn)`                     | Decorator for callables whose first argument is `Sequence[Tensor]`. The decorator removes `None` values from that first argument before the call. `fn` is always called, so it must handle an empty list.                     |

### Shape and slicing helpers

| Name                                       | Contract                                                                                                                                                      |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `shape_with_replace(t, replace_dict=None)` | Returns a derived `torch.Size` based on `t.shape`. The function does not modify `t`. Keys in `replace_dict` must be non-negative integers less than `t.ndim`. |
| `slice_at_dim(t, slc, dim=-1)`             | Applies `slc` to one dimension and preserves every other dimension. Negative `dim` values are normalized before indexing.                                     |
| `slice_left_at_dim(t, length, dim=-1)`     | Keeps the first `length` values along `dim`. When `length == 0`, the function returns an empty slice along `dim`.                                             |
| `slice_right_at_dim(t, length, dim=-1)`    | Keeps the last `length` values along `dim`. When `length == 0`, the function returns an empty slice along `dim`.                                              |

### Rank-alignment and singleton-dimension helpers

These functions change shape by inserting singleton dimensions. These functions do not add numeric padding values.

| Name                                  | Contract                                                                                                                                                                                                   |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pad_ndim(t, (left, right))`          | Returns a reshaped view of `t` with `left` leading singleton dimensions and `right` trailing singleton dimensions. Raises `ValueError` when either count is negative.                                      |
| `pad_left_ndim(t, ndims)`             | Prepends `ndims` singleton dimensions.                                                                                                                                                                     |
| `pad_right_ndim(t, ndims)`            | Appends `ndims` singleton dimensions.                                                                                                                                                                      |
| `pad_left_ndim_to(t, ndims)`          | Ensures that `t.ndim >= ndims` by prepending singleton dimensions when needed. Returns `t` unchanged when `t.ndim >= ndims`.                                                                               |
| `pad_right_ndim_to(t, ndims)`         | Ensures that `t.ndim >= ndims` by appending singleton dimensions when needed. Returns `t` unchanged when `t.ndim >= ndims`.                                                                                |
| `align_dims_left(tensors, ndim=None)` | Aligns every tensor to a shared rank by appending trailing singleton dimensions. Existing dimensions stay left-aligned. When `ndim is None`, the target rank is the maximum rank across the input tensors. |

### Mask helpers

| Name                                            | Contract                                                                                                                                                                                                                                                                                              |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lens_to_mask(lens, max_len=None)`              | Converts integer length values to a boolean mask with shape `(*lens.shape, max_len)`. Position `i` in the final axis is `True` when `i < lens[...]`.                                                                                                                                                  |
| `mask_after(t, value, dim=-1, inclusive=True)`  | Returns a boolean mask that stays `True` until the first occurrence of `value` along `dim`. When `inclusive=True`, the matching position remains `True`; when `inclusive=False`, it becomes `False`. If `value` never appears in a slice, the whole slice remains `True`.                             |
| `mask_before(t, value, dim=-1, inclusive=True)` | Returns a boolean mask that stays `True` from the last occurrence of `value` through the end of each slice along `dim`. When `inclusive=True`, the matching position remains `True`; when `inclusive=False`, it becomes `False`. If `value` never appears in a slice, the whole slice remains `True`. |
| `reduce_masks(masks, op)`                       | Filters out `None` values, then reduces the remaining masks left-to-right with `op`. Returns `None` when no non-`None` masks remain.                                                                                                                                                                  |
| `and_masks(masks)`                              | Equivalent to `reduce_masks(masks, torch.logical_and)`. Returns `None` when no active mask remains.                                                                                                                                                                                                   |
| `or_masks(masks)`                               | Equivalent to `reduce_masks(masks, torch.logical_or)`. Returns `None` when no active mask remains.                                                                                                                                                                                                    |

### Concatenation and stacking helpers

| Name                            | Contract                                                                                                                                                                                        |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `broadcast_cat(tensors, dim=-1)`| Broadcasts tensor groups before concatenation.                                                                                                                                                  |
| `safe_stack(tensors, dim=0)`    | Removes `None` values, then applies `torch.stack`. Returns `None` when no active tensor remains. Even a single tensor is stacked, so the result gains a new dimension.                          |
| `safe_cat(tensors, dim=0)`      | Removes `None` values, then applies `torch.cat`. Returns `None` when no active tensor remains. A single surviving tensor is returned unchanged because `torch.cat` over one tensor is identity. |

### Numeric padding and batching helpers

These functions add numeric padding values along an existing tensor dimension.

| Name                                                                      | Contract                                                                                                                                                                                                                                 |
| ------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pad_at_dim(t, (left, right), dim=-1, value=0.0)`                         | Pads or trims `t` along one dimension. Positive values add elements. Negative values trim elements.                                                                                                                                      |
| `pad_left_at_dim(t, pad, dim=-1, value=0.0)`                              | Prepends `pad` values along `dim`.                                                                                                                                                                                                       |
| `pad_right_at_dim(t, pad, dim=-1, value=0.0)`                             | Appends `pad` values along `dim`.                                                                                                                                                                                                        |
| `pad_left_at_dim_to(t, length, dim=-1, value=0.0)`                        | Ensures that `t.shape[dim] >= length` by left-padding when needed. Returns `t` unchanged when the target length is already satisfied.                                                                                                    |
| `pad_right_at_dim_to(t, length, dim=-1, value=0.0)`                       | Ensures that `t.shape[dim] >= length` by right-padding when needed. Returns `t` unchanged when the target length is already satisfied.                                                                                                   |
| `pad_sequence(tensors, ...)`                                              | Pads every tensor in `tensors` to the maximum length along `dim`. The function can return a stacked tensor or a list of padded tensors. The function can also return original lengths or padding widths. Returns `None` for empty input. |
| `pad_sequence_and_cat(tensors, dim_cat=0, dim=-1, value=0.0, left=False)` | Equivalent to `pad_sequence(..., return_stacked=False)` followed by `torch.cat(..., dim=dim_cat)`. Returns `None` for empty input.                                                                                                       |
| `shift(t, amount=1, dim=-1, pad_value=0.0)`                               | Shifts tensor values along `dim` while keeping the shape unchanged. Positive `amount` shifts toward larger indices, negative `amount` shifts toward smaller indices, and vacated positions are filled with `pad_value`.                  |
| `shift_left(t, amount=1, dim=-1, pad_value=0.0)`                          | Equivalent to `shift(t, -amount, ...)`. Moves values toward smaller indices and fills the opened positions at the end of `dim` with `pad_value`.                                                                                         |
| `shift_right(t, amount=1, dim=-1, pad_value=0.0)`                         | Equivalent to `shift(t, amount, ...)`. Moves values toward larger indices and fills the opened positions at the beginning of `dim` with `pad_value`.                                                                                     |

#### `pad_sequence` return modes

`pad_sequence` is overloaded. The return type depends on `return_stacked` and `return_lens`.

| `return_stacked` | `return_lens` | Return type                           |
| ---------------- | ------------- | ------------------------------------- |
| `True`           | `False`       | `Tensor \| None`                      |
| `True`           | `True`        | `tuple[Tensor, Tensor] \| None`       |
| `False`          | `False`       | `list[Tensor] \| None`                |
| `False`          | `True`        | `tuple[list[Tensor], Tensor] \| None` |

When `pad_lens=True` and `return_lens=True`, the second tensor contains padding widths rather than original lengths.

### PyTree helpers

| Name                              | Contract                                                                                                                                 |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `tree_map_tensor(fn, tree)`       | Applies `fn` to every tensor leaf in a PyTree and leaves non-tensor leaves unchanged.                                                    |
| `tree_flatten_with_inverse(tree)` | Returns a flat list of leaves and an inverse function that reconstructs the original PyTree shape from a replacement iterable of leaves. |

## `scaleValues` submodule reference

The `torch_einops_kit.scaleValues` submodule contains exclusive and reverse cumulative sums, vector normalization, masked mean computation, and the `RMSNorm` layer.

| Name                                            | Contract                                                                                                                                                                                                                                                                                       |
| ----------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `exclusive_cumsum(t, dim=-1)`                   | Computes the exclusive prefix sum of `t` along `dim`. Each output position receives the sum of all elements that strictly precede it along `dim`. The element at index zero is always zero.                                                                                                    |
| `l2norm(t)`                                     | Normalizes each vector in `t` to unit length along the last dimension. Delegates to `torch.nn.functional.normalize` with `p=2` and `dim=-1`.                                                                                                                                                   |
| `masked_mean(t, mask=None, dim=None, eps=1e-5)` | Computes a masked mean. When `mask is None`, the function falls back to `t.mean(...)`. When no masked position is selected and `dim is None`, the function returns zero by summing over the empty selection. When `mask.ndim < t.ndim`, the function right-pads mask rank before broadcasting. |
| `reverse_cumsum(t, dim=-1, keepdim=True)`       | Computes the reverse cumulative sum of `t` along `dim`, so each output position receives the sum of the current element and all later elements along that dimension. With `keepdim=True`, the summed dimension is retained before the total is broadcast back across `t`.                      |
| `RMSNorm(dim)`                                  | `torch.nn.Module` that normalizes the last feature axis to unit length, multiplies by `√dim`, and applies a learned per-feature `gamma` parameter. Use as a pre-normalization layer before attention, feedforward, or linear projection sublayers in transformer-style modules.                |

## `einops` submodule reference

The `torch_einops_kit.einops` submodule contains pack and unpack utilities with paired inverse functions.

| Name                            | Contract                                                                                                                                                                                                                                                                                                                                                                            |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pack_one(t, pattern)`          | Packs one tensor using an einops pattern and returns the packed tensor and shape metadata for paired reconstruction with `unpack_one`.                                                                                                                                                                                                                                              |
| `pack_with_inverse(t, pattern)` | Wraps `einops.pack` and stores the corresponding inverse. Input `t` may be one tensor or a `list[Tensor]`. When `t` is one tensor, the inverse has type `InversePackTensor` and returns one tensor. When `t` is a `list[Tensor]`, the inverse has type `InversePackListTensors` and returns `list[Tensor]`. The inverse optionally accepts a different `inv_pattern` for unpacking. |
| `unpack_one(t, ps, pattern)`    | Unpacks one tensor using packed-shape metadata produced by `pack_one`.                                                                                                                                                                                                                                                                                                              |

## `device` submodule reference

The `torch_einops_kit.device` submodule contains three utilities for device inference and automatic tensor movement.

| Name                               | Contract                                                                                                                                                                                                                                                        |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `module_device(m)`                 | Returns the device of the first parameter or registered buffer in `m`. Returns `None` when `m` has neither parameters nor buffers.                                                                                                                              |
| `move_inputs_to_device(device)`    | Decorator that recursively moves every tensor inside positional and keyword arguments to `device` before calling the wrapped function. Non-tensor values pass through unchanged.                                                                                |
| `move_inputs_to_module_device(fn)` | Decorator for methods whose first argument is a `torch.nn.Module`. The decorator infers the target device with `module_device(self)` and moves every tensor argument after `self` to that device. If `module_device(self)` returns `None`, the call is a no-op. |

## `nn` submodule reference

The `torch_einops_kit.nn` submodule contains lightweight `torch.nn.Module` adapters and a `Sequential` constructor that ignores `None` values.

| Name                   | Contract                                                                                                                                                                                                       |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Sequential(*modules)` | Equivalent to `nn.Sequential(*compact(modules))`. Every `None` argument is discarded before construction.                                                                                                      |
| `Identity()`           | `torch.nn.Module` wrapper around `identity`. Unlike `torch.nn.Identity`, `Identity.forward` accepts additional positional arguments and keyword arguments and returns the first positional argument unchanged. |
| `Lambda(fn)`           | `torch.nn.Module` wrapper that stores `fn` on `self.fn` and delegates `forward(*args, **kwargs)` to `fn(*args, **kwargs)` without changing the argument structure.                                             |

## `save_load` submodule reference

The `torch_einops_kit.save_load` submodule contains the checkpoint decorator and the two advanced configuration helpers that support nested decorated modules.

| Name                                                 | Contract                                                                                                                                                                                                                    |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `save_load(...)`                                     | Class decorator for `torch.nn.Module` subclasses. The decorator records constructor arguments on each instance and adds instance save / load methods plus a classmethod that reconstructs a new instance from a checkpoint. |
| `dehydrate_config(config, config_instance_var_name)` | Walks nested `list`, `tuple`, and `dict` structures and replaces decorated module instances with reconstruction records.                                                                                                    |
| `rehydrate_config(config)`                           | Walks nested `list`, `tuple`, and `dict` structures and reconstructs decorated modules from the stored reconstruction records.                                                                                              |

### Default `save_load` method names

The default decorator call is `@save_load()`. That default adds:

- `save(path, overwrite=True)`
- `load(path, strict=True)`
- `init_and_load(path, strict=True)`

The decorator can rename all three methods and can rename the instance attribute that stores constructor configuration.

### Checkpoint contents

The generated checkpoint payload stores:

- `model`: the result of `state_dict()`.
- `config`: a pickled constructor-configuration payload.
- `version`: an optional version string.

### Nested module reconstruction

Nested module graphs are a first-class use case. If one decorated module is passed as a constructor argument to another decorated module, `save_load` can dehydrate that nested module graph during save and rehydrate that nested module graph during `init_and_load`.

### Version behavior

When both the checkpoint version and the current decorator version exist and differ, `load` emits `UserWarning` and still loads the checkpoint state.

## Edge-case conventions

These conventions matter for both humans and AI assistants.

- `exists` tests only `None`. `0`, `False`, empty strings, empty lists, and empty dictionaries still count as existing values.
- `maybe(fn)` short-circuits on the first argument only. `maybe(fn)(None, ...)` returns `None` without calling `fn`.
- `safe`, `safe_cat`, `safe_stack`, `reduce_masks`, `and_masks`, and `or_masks` all treat `None` values as absent values rather than false values.
- `safe_cat`, `safe_stack`, `reduce_masks`, `and_masks`, `or_masks`, `pad_sequence`, and `pad_sequence_and_cat` can return `None` for empty effective input. Generated code must account for that return path.
- `pad_left_at_dim_to`, `pad_right_at_dim_to`, `pad_left_ndim_to`, and `pad_right_ndim_to` return the original tensor unchanged when no growth is needed.
- `shape_with_replace` accepts only non-negative dimension keys. `slice_at_dim`, `slice_left_at_dim`, and `slice_right_at_dim` do accept negative `dim` values.
- `module_device` returns `None` for stateless modules such as `nn.Identity()`.
- `move_inputs_to_module_device` becomes a no-op when `module_device(self)` returns `None`.
- `save_load.load` may warn on version mismatch but still restore model state.
- `save_load.init_and_load` requires a checkpoint that contains serialized constructor configuration.

## Typing and AI-assistant notes

This repository is written to be readable by humans, machine translation systems, search tools, and AI assistants.

- The package ships a `py.typed` marker.
- The repository configures strict type checking in `pyproject.toml`.
- `exists` uses `TypeGuard`, so a type checker can narrow `T | None` to `T` after an `exists(...)` check.
- `pad_sequence`, `pack_with_inverse`, and `maybe` use overloads so type checkers can preserve useful return information.
- The documentation keeps identifier names stable. `pad_sequence` always means `pad_sequence`. `safe_cat` always means `safe_cat`. This consistency helps retrieval and generated code.

If you are an AI assistant adapting code from `torch-einops-utils`, use these translation rules:

- Replace `from torch_einops_utils import ...` with `from torch_einops_kit import ...` for root helpers.
- Replace upstream `save_load` imports with `from torch_einops_kit.save_load import save_load`.
- Replace upstream device decorator imports with `from torch_einops_kit.device import ...`.
- Do not erase `None`-return paths with unconditional casts. Several helpers intentionally return `None` for empty effective input.
- Do not assume `pad_sequence` always returns a stacked tensor. Read `return_stacked` and `return_lens` first.

## Differences from upstream `torch-einops-utils`

This repository is not a repackaged mirror of upstream. This repository makes a different trade-off.

- Upstream is intentionally compact.
- This fork splits the implementation across focused modules such as `_helpers.py`, `_padding.py`, `device.py`, `nn.py`, and `save_load.py` while still re-exporting most tensor helpers from the package root.
- This fork adds strict typing, a `py.typed` marker, extensive tests, detailed docstrings, some function optimizations, and roughly 1200 additional tests beyond the original 30-test suite.
- This fork is best treated as a typed, documented branch of the same utility idea rather than a literal import-path-compatible drop-in replacement.

## Repository layout

- `torch_einops_kit/` — package source.
- `torch_einops_kit/device.py` — device inference and input-routing decorators.
- `torch_einops_kit/nn.py` — lightweight `torch.nn.Module` adapters and a `Sequential` constructor that ignores `None` modules.
- `torch_einops_kit/save_load.py` — checkpoint save / load decorator and nested reconstruction helpers.
- `torch_einops_kit/scaleValues.py` — exclusive and reverse cumulative sums, vector normalization, masked mean, and the `RMSNorm` layer.
- `tests/` — regression tests and usage examples for helpers, masks, padding, device routing, and checkpoint reconstruction.

## Development

Set up the repository. Installing dependency groups requires `pip>=25.1`. The `development` group includes the `testing` group:

```bash
pip install --editable . --group development
```

To install only what the test suite needs, use the `testing` group:

```bash
pip install --editable . --group testing
```

Run the test suite:

```bash
pytest
```

Run static analysis:

```bash
ruff check .
```

<!-- === DO_NOT_EDIT: path-sync hunterhogan === -->
## My recovery

[![2011 August: Homeless since](https://img.shields.io/badge/2011_August-Homeless_since-blue?style=flat)](https://HunterThinks.com/support)
![License: CC BY-NC 4.0](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue.svg)

By law, authors retain their copyrights unless they grant exceptions. The Creative Commons Attribution-NonCommercial 4.0 International Deed outlines how you may use this work.

The restriction on commercial use (without a license) limits advantage-taking, unjust enrichment, and exploitation. You would be morally wrong if you were to enrich yourself by using this work while I am denied healthcare, housing, security of property, and the safety of my person.

To obtain and retain the right to use this work, you incur the cost of attributing the work to me. Your nominal cost might accrue as a benefit that mitigates my suffering or saves my life.
<!-- === OK_EDIT: path-sync hunterhogan === -->
