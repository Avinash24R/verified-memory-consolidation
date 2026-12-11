from .facts import FactsTask
from .rules import RulesTask


def make_task(name, length, seed=0, order_seed=0, query_every=5):
    cls = {"facts": FactsTask, "rules": RulesTask}[name]
    return cls(length=length, seed=seed, order_seed=order_seed, query_every=query_every)
