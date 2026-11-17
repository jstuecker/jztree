"""Unchanged scientific assertions with the fatal-failure plugin enabled."""
from pathlib import Path
import importlib.util
import pytest
from jztree.distributed import fatal_distributed_errors


def load(name):
    path = Path(__file__).resolve().parents[1] / 'tests' / (name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('module,name', [
    ('test_distr_tree', 'test_tree_properties'),
    ('test_distr_knn', 'test_distr_knn'),
])
def test_scientific_success(module, name):
    with fatal_distributed_errors():
        getattr(load(module), name)()

@pytest.mark.parametrize("name", ["test_labels_vs_single", "test_catalogue_vs_single"])
def test_fof_success(name):
    with fatal_distributed_errors():
        getattr(load("test_distr_fof"), name)(17)
