from typing import Tuple
import numpy as np
import h5py

from .base import BasePreprocessor


class ClnPreprocessor(BasePreprocessor):
    def __init__(self):
        super().__init__()

    def data_loader(self, config) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:

        return 0