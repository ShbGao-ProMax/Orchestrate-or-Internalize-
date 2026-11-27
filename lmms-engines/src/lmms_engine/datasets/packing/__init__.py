
from .base import OnlinePackingStrategy
from .online import BalancedPacking, BestFitPacking, FirstFitPacking

_ONLINE_REGISTRY = {
    "first_fit": FirstFitPacking,
    "best_fit": BestFitPacking,
    "balanced": BalancedPacking,
}


def build_online_packer(strategy: str, packing_length: int, **kwargs) -> OnlinePackingStrategy:
    if strategy not in _ONLINE_REGISTRY:
        raise ValueError(f"Unknown online packing strategy: {strategy!r}. " f"Available: {sorted(_ONLINE_REGISTRY)}")
    return _ONLINE_REGISTRY[strategy](packing_length, **kwargs)


__all__ = [
    "OnlinePackingStrategy",
    "FirstFitPacking",
    "BestFitPacking",
    "BalancedPacking",
    "build_online_packer",
]
