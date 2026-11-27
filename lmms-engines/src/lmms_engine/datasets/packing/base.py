
from abc import ABC, abstractmethod
from typing import Any, Iterator, List


class OnlinePackingStrategy(ABC):

    def __init__(self, packing_length: int) -> None:
        self.packing_length = packing_length

    @abstractmethod
    def add(self, item: Any, length: int) -> Iterator[List[Any]]:
        pass

    @abstractmethod
    def flush(self) -> Iterator[List[Any]]:
        pass
