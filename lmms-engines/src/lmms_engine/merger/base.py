
from abc import ABC, abstractmethod
from pathlib import Path


class CheckpointMerger(ABC):

    @abstractmethod
    def merge(self, checkpoint_path: Path, output_path: Path | None = None, **kwargs) -> Path:
        pass
