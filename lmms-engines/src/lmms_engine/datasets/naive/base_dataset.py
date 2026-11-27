from abc import abstractmethod
from typing import Dict

from torch.utils.data import Dataset

from lmms_engine.datasets.config import DatasetConfig
from lmms_engine.datasets.processor import ProcessorConfig
from lmms_engine.mapping_func import DATAPROCESSOR_MAPPING


class BaseDataset(Dataset):

    def __init__(self, config: DatasetConfig) -> None:
        super().__init__()
        self.config = config
        self.processor_config = config.processor_config
        if isinstance(self.processor_config, dict):
            self.processor_config = ProcessorConfig(**self.processor_config)

    def _build_processor(self):
        processor_cls = DATAPROCESSOR_MAPPING[self.processor_config.processor_type]
        processor = processor_cls(self.processor_config)
        return processor

    def build(self):
        self._build_from_config()
        self.processor = self._build_processor()
        self.processor.build()

    @abstractmethod
    def _build_from_config(self):
        pass

    @abstractmethod
    def load_from_json(self, data, data_folder=None):
        pass

    @abstractmethod
    def load_from_hf(self, data):
        pass

    @abstractmethod
    def get_collator(self):
        pass

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def __getitem__(self, index):
        pass
