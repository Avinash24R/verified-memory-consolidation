from vmem.conditions import CONDITIONS
from vmem.config import Config
from vmem.llm import make_llm
from vmem.runner import run_grid
from vmem.tasks.facts import POOLS


def test_pools_disjoint():
    vals = [v.lower() for vs in POOLS.values() for v in vs]
    assert len(vals) == len(set(vals))


def test_pipeline_mock(tmp_path):
    cfg = Config(backend="mock", n_final=10)
    llm = make_llm(cfg, str(tmp_path))
    run_grid(cfg, llm, str(tmp_path), ["facts", "rules"], [40], [0], [0], list(CONDITIONS), log=lambda s: None)
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2 * len(CONDITIONS)
