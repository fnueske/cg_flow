from abc import ABC, abstractmethod
from typing import Tuple

class BasePreprocessor(ABC):
    """Abstract base class for all system preprocessors."""
    
    @abstractmethod
    def data_loader(self, config) -> Tuple:
        """
        Must return:
            - data: array of shape (cg_dim, n_frames)
            - diff_matrix: array of shape (cg_dim, cg_dim, n_frames)
        """
        pass