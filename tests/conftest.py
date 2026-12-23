from __future__ import annotations

from itertools import chain, islice
from more_itertools import circular_shifts
from operator import itemgetter
from torch import Tensor
from typing import TYPE_CHECKING
import pytest
import torch

if TYPE_CHECKING:
	from collections.abc import Callable, Iterator, Sequence
	from pathlib import Path

TENSOR_SPECS: list[tuple[str, Tensor]] = [
	('rank-2-2x5-a', torch.tensor([[2.0, 3.0, 5.0, 73.0, 73.0], [7.0, 11.0, 13.0, 73.0, 73.0]])),
	('rank-2-2x3', torch.tensor([[2.0, 3.0, 5.0], [7.0, 11.0, 13.0]])),
	('rank-2-2x5-b', torch.tensor([[17.0, 19.0, 23.0, 29.0, 31.0], [37.0, 41.0, 43.0, 47.0, 53.0]])),
	('rank-2-2x5-c', torch.tensor([[59.0, 61.0, 83.0, 83.0, 83.0], [67.0, 71.0, 83.0, 83.0, 83.0]])),
	('rank-2-2x5-d', torch.tensor([[59.0, 61.0, 97.0, 97.0, 97.0], [67.0, 71.0, 97.0, 97.0, 97.0]])),
	('rank-2-2x2', torch.tensor([[59.0, 61.0], [67.0, 71.0]])),
	('rank-2-2x5-e', torch.tensor([[73.0, 73.0, 2.0, 3.0, 5.0], [73.0, 73.0, 7.0, 11.0, 13.0]])),
	('rank-2-5x3', torch.tensor([[79.0, 79.0, 79.0], [2.0, 3.0, 5.0], [7.0, 11.0, 13.0], [79.0, 79.0, 79.0], [79.0, 79.0, 79.0]])),
	('rank-2-2x8', torch.tensor([[89.0, 89.0, 2.0, 3.0, 5.0, 89.0, 89.0, 89.0], [89.0, 89.0, 7.0, 11.0, 13.0, 89.0, 89.0, 89.0]])),
	('rank-2-2x5-f', torch.tensor([[89.0, 89.0, 89.0, 59.0, 61.0], [89.0, 89.0, 89.0, 67.0, 71.0]])),
	('rank-2-2x5-g', torch.tensor([[101.0, 101.0, 101.0, 59.0, 61.0], [101.0, 101.0, 101.0, 67.0, 71.0]])),
	('rank-1-len-3-a', torch.tensor([2, 0, 3])),
	('rank-1-len-2-a', torch.tensor([2.0, 3.0])),
	('rank-1-len-3-b', torch.tensor([3, 5, 2])),
	('rank-1-len-2-b', torch.tensor([5.0, 7.0])),
	('rank-1-len-2-c', torch.tensor([11.0, 13.0])),
]

LIST_T: list[Tensor] = [tensor_value for _tensor_id, tensor_value in TENSOR_SPECS]

T_PARAMS: list[object] = [pytest.param(tensor_value, id=tensor_id) for tensor_id, tensor_value in TENSOR_SPECS]

tensorsRank1: tuple[Tensor, ...] = itemgetter('rank-1-len-3-a', 'rank-1-len-2-a', 'rank-1-len-3-b', 'rank-1-len-2-b', 'rank-1-len-2-c')(
	dict(TENSOR_SPECS)
)
tensorsShape2x5: tuple[Tensor, ...] = itemgetter(
	'rank-2-2x5-a', 'rank-2-2x5-b', 'rank-2-2x5-c', 'rank-2-2x5-d', 'rank-2-2x5-e', 'rank-2-2x5-f', 'rank-2-2x5-g'
)(dict(TENSOR_SPECS))

def _makeSequences(sequence_length: int) -> Iterator[tuple[Tensor, ...]]:
	"""Pair the first `sequence_length` rotations of each inventory, so that each position holds every member once per inventory.

	`safe_cat` accepts every sequence from `tensorsRank1`, which mixes lengths and dtypes, and `safe_stack` accepts every
	sequence from `tensorsShape2x5`. The sequences from `LIST_T` mix ranks. `sequence_length` is at most 5, the number of
	members in `tensorsRank1`.

	(AI generated docstring)
	"""
	return chain(
		zip(*islice(circular_shifts(tensorsRank1), sequence_length), strict=True),
		zip(*islice(circular_shifts(tensorsShape2x5), sequence_length), strict=True),
		zip(*islice(circular_shifts(LIST_T), sequence_length), strict=True),
	)

@pytest.fixture
def list_t_len_1() -> list[list[Tensor]]:
	return [*map(list, _makeSequences(1))]

@pytest.fixture
def list_t_len_2() -> list[list[Tensor]]:
	return [*map(list, _makeSequences(2))]

@pytest.fixture
def list_t_len_3() -> list[list[Tensor]]:
	return [*map(list, _makeSequences(3))]

@pytest.fixture
def list_t_len_4() -> list[list[Tensor]]:
	return [*map(list, _makeSequences(4))]

@pytest.fixture
def list_t_len_5() -> list[list[Tensor]]:
	return [*map(list, _makeSequences(5))]

@pytest.fixture
def tuple_t_len_1() -> list[tuple[Tensor, ...]]:
	return list(_makeSequences(1))

@pytest.fixture
def tuple_t_len_2() -> list[tuple[Tensor, ...]]:
	return list(_makeSequences(2))

@pytest.fixture
def tuple_t_len_3() -> list[tuple[Tensor, ...]]:
	return list(_makeSequences(3))

@pytest.fixture
def tuple_t_len_4() -> list[tuple[Tensor, ...]]:
	return list(_makeSequences(4))

@pytest.fixture
def tuple_t_len_5() -> list[tuple[Tensor, ...]]:
	return list(_makeSequences(5))

SEQUENCE_FIXTURE_NAMES: tuple[str, ...] = (
	'list_t_len_1',
	'list_t_len_2',
	'list_t_len_3',
	'list_t_len_4',
	'list_t_len_5',
	'tuple_t_len_1',
	'tuple_t_len_2',
	'tuple_t_len_3',
	'tuple_t_len_4',
	'tuple_t_len_5',
)

@pytest.fixture(params=[pytest.param(fixture_name, id=fixture_name) for fixture_name in SEQUENCE_FIXTURE_NAMES])
def sequence_collection(request: pytest.FixtureRequest) -> list[Sequence[Tensor]]:
	return request.getfixturevalue(request.param)

@pytest.fixture
def sequence_tensors(sequence_collection: list[Sequence[Tensor]]) -> list[Tensor]:
	return [tensor_value for tensor_sequence in sequence_collection for tensor_value in tensor_sequence]

@pytest.fixture
def empty_tensor_sequence() -> list[Tensor]:
	return []

@pytest.fixture
def empty_optional_tensor_sequence() -> list[Tensor | None]:
	return []

@pytest.fixture(params=T_PARAMS)
def t(request: pytest.FixtureRequest) -> Tensor:
	return request.param

@pytest.fixture(
	params=[
		pytest.param((torch.tensor([2.0, 3.0, 5.0]), -2, 0), id='negative-left-only'),
		pytest.param((torch.tensor([7.0, 11.0, 13.0]), 0, -3), id='negative-right-only'),
		pytest.param((torch.tensor([[17.0, 19.0], [23.0, 29.0]]), -5, -7), id='both-negative'),
		pytest.param((torch.tensor([31.0, 37.0]), -1, 4), id='negative-left-positive-right'),
	]
)
def tensor_malformed_padding(request: pytest.FixtureRequest) -> tuple[Tensor, int, int]:
	return request.param

MASK_BOUNDARY_CASES: list[object] = [
	pytest.param(
		(
			torch.tensor([[2, 3, 5, 7, 11], [13, 5, 17, 5, 19]]),
			5,
			torch.tensor([[True, True, True, False, False], [True, True, False, False, False]], dtype=torch.bool),
			torch.tensor([[True, True, False, False, False], [True, False, False, False, False]], dtype=torch.bool),
			torch.tensor([[False, False, True, True, True], [False, False, False, True, True]], dtype=torch.bool),
			torch.tensor([[False, False, False, True, True], [False, False, False, False, True]], dtype=torch.bool),
		),
		id='delimiter-repeated',
	),
	pytest.param(
		(
			torch.tensor([[23, 29, 31, 37], [41, 43, 47, 53]]),
			59,
			torch.tensor([[True, True, True, True], [True, True, True, True]], dtype=torch.bool),
			torch.tensor([[True, True, True, True], [True, True, True, True]], dtype=torch.bool),
			torch.tensor([[True, True, True, True], [True, True, True, True]], dtype=torch.bool),
			torch.tensor([[True, True, True, True], [True, True, True, True]], dtype=torch.bool),
		),
		id='delimiter-absent',
	),
	pytest.param(
		(
			torch.tensor([[5, 7, 11, 13], [17, 19, 23, 5]]),
			5,
			torch.tensor([[True, False, False, False], [True, True, True, True]], dtype=torch.bool),
			torch.tensor([[False, False, False, False], [True, True, True, False]], dtype=torch.bool),
			torch.tensor([[True, True, True, True], [False, False, False, True]], dtype=torch.bool),
			torch.tensor([[False, True, True, True], [False, False, False, False]], dtype=torch.bool),
		),
		id='delimiter-edge-positions',
	),
]

@pytest.fixture(params=MASK_BOUNDARY_CASES)
def mask_boundary_case(request: pytest.FixtureRequest) -> tuple[Tensor, int, Tensor, Tensor, Tensor, Tensor]:
	return request.param

@pytest.fixture
def mask_after_case(mask_boundary_case: tuple[Tensor, int, Tensor, Tensor, Tensor, Tensor]) -> tuple[Tensor, int, Tensor, Tensor]:
	return mask_boundary_case[0], mask_boundary_case[1], mask_boundary_case[2], mask_boundary_case[3]

@pytest.fixture
def mask_before_case(mask_boundary_case: tuple[Tensor, int, Tensor, Tensor, Tensor, Tensor]) -> tuple[Tensor, int, Tensor, Tensor]:
	return mask_boundary_case[0], mask_boundary_case[1], mask_boundary_case[4], mask_boundary_case[5]

def _mask_all_true(tensor_value: Tensor) -> Tensor:
	return torch.ones_like(tensor_value, dtype=torch.bool)

def _mask_flat_even_indices(tensor_value: Tensor) -> Tensor:
	flat_indices = torch.arange(tensor_value.numel(), device=tensor_value.device)
	return (flat_indices % 2 == 0).reshape(tensor_value.shape)

def _mask_first_axis_even_indices(tensor_value: Tensor) -> Tensor:
	first_axis_mask = torch.arange(tensor_value.shape[0], device=tensor_value.device) % 2 == 0
	if tensor_value.ndim == 1:
		return first_axis_mask

	return first_axis_mask.reshape((tensor_value.shape[0], *(1 for _ in range(tensor_value.ndim - 1))))

BOOLEAN_MASK_BUILDERS: list[tuple[str, Callable[[Tensor], Tensor]]] = [
	('all-true', _mask_all_true),
	('flat-even-indices', _mask_flat_even_indices),
	('first-axis-even', _mask_first_axis_even_indices),
]

@pytest.fixture(params=[pytest.param(mask_builder, id=mask_id) for mask_id, mask_builder in BOOLEAN_MASK_BUILDERS])
def boolean_mask_like_t(request: pytest.FixtureRequest, t: Tensor) -> Tensor:
	mask_builder: Callable[[Tensor], Tensor] = request.param
	return mask_builder(t)

@pytest.fixture(params=[pytest.param('none', id='reduction-none'), pytest.param('leading', id='reduction-leading'), pytest.param('trailing', id='reduction-trailing')])
def reduction_dim(request: pytest.FixtureRequest, t: Tensor) -> int | None:
	reduction_key: str = request.param

	if reduction_key == 'none':
		return None

	if reduction_key == 'leading':
		return 0

	if reduction_key == 'trailing':
		return -1

	return 0 if t.ndim > 0 else None

@pytest.fixture(params=[pytest.param(0, id='sequence-index-first'), pytest.param(-1, id='sequence-index-last')])
def sequence_index(request: pytest.FixtureRequest) -> int:
	return request.param

PYTREE_SOURCE_FIXTURE_NAMES: tuple[str, ...] = ('list_t_len_2', 'tuple_t_len_3', 'list_t_len_4')

@pytest.fixture(params=[pytest.param(fixture_name, id=fixture_name) for fixture_name in PYTREE_SOURCE_FIXTURE_NAMES])
def tensor_sequence_for_pytree(request: pytest.FixtureRequest, sequence_index: int) -> Sequence[Tensor]:
	sequence_collection: list[Sequence[Tensor]] = request.getfixturevalue(request.param)
	return sequence_collection[sequence_index]

def _pytree_tuple_dictionary_mix(tensor_sequence: Sequence[Tensor]) -> object:
	sequence_values = list(tensor_sequence)
	dictionary_value: dict[str, object] = {'pair': (sequence_values[-1], sequence_values[0]), 'size': len(sequence_values)}
	list_value: list[object] = [sequence_values[-1], 'tensor-leaf-marker']
	pytree_value: tuple[Tensor, dict[str, object], list[object]] = (sequence_values[0], dictionary_value, list_value)
	return pytree_value

def _pytree_dictionary_list_mix(tensor_sequence: Sequence[Tensor]) -> object:
	sequence_values = list(tensor_sequence)
	pytree_value: object = {'left': sequence_values[0], 'right': [sequence_values[-1], {'repeat': sequence_values[0]}], 'metadata': ('count', len(sequence_values))}
	return pytree_value

def _pytree_nested_sequences(tensor_sequence: Sequence[Tensor]) -> object:
	sequence_values = list(tensor_sequence)
	tuple_value: tuple[Tensor, Tensor, str] = (sequence_values[0], sequence_values[-1], 'edge-tensors')
	dictionary_value: dict[str, object] = {'echo': [sequence_values[-1]], 'count': len(sequence_values)}
	pytree_value: list[object] = [sequence_values, tuple_value, dictionary_value]
	return pytree_value

PYTREE_BUILDERS: list[tuple[str, Callable[[Sequence[Tensor]], object]]] = [
	('tuple-dictionary-mix', _pytree_tuple_dictionary_mix),
	('dictionary-list-mix', _pytree_dictionary_list_mix),
	('nested-sequences', _pytree_nested_sequences),
]

@pytest.fixture(params=[pytest.param(pytree_builder, id=pytree_id) for pytree_id, pytree_builder in PYTREE_BUILDERS])
def tensor_pytree(request: pytest.FixtureRequest, tensor_sequence_for_pytree: Sequence[Tensor]) -> object:
	pytree_builder: Callable[[Sequence[Tensor]], object] = request.param
	return pytree_builder(tensor_sequence_for_pytree)

LIST_T_BATCH_ALIGNED: list[Tensor] = [tensor_value for tensor_value in LIST_T if tensor_value.shape[0] == 2]

@pytest.fixture(params=[pytest.param(3, id='batch-aligned-length-3'), pytest.param(6, id='batch-aligned-length-6')])
def batch_aligned_tensor_sequence(request: pytest.FixtureRequest) -> list[Tensor]:
	sequence_length: int = request.param
	return LIST_T_BATCH_ALIGNED[:sequence_length]

PACK_INPUT_PARAMS: list[object] = [*T_PARAMS, pytest.param(LIST_T_BATCH_ALIGNED[:3], id='batch-aligned-length-3'), pytest.param(LIST_T_BATCH_ALIGNED[:6], id='batch-aligned-length-6')]

@pytest.fixture(params=PACK_INPUT_PARAMS)
def pack_input(request: pytest.FixtureRequest) -> Tensor | list[Tensor]:
	pack_input_value: Tensor | list[Tensor] = request.param
	return pack_input_value

@pytest.fixture
def temporary_artifact_path_builder(tmp_path: Path) -> Callable[[str], Path]:
	def build_path(file_name: str) -> Path:
		return tmp_path / file_name

	return build_path

@pytest.fixture
def torch_artifact_writer(temporary_artifact_path_builder: Callable[[str], Path]) -> Callable[[str, object], Path]:
	def write_artifact(file_name: str, artifact_payload: object) -> Path:
		path_artifact = temporary_artifact_path_builder(file_name)
		torch.save(artifact_payload, str(path_artifact))
		return path_artifact

	return write_artifact
