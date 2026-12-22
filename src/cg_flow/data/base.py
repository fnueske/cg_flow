from abc import ABC, abstractmethod


class BasePreprocessor(ABC):
    """Abstract base class for all system preprocessors."""
    
    @abstractmethod
    def data_loader(self, config) -> tuple:
        """
        Must return:
            - data: array of shape (cg_dim, n_frames)
            - diff_matrix: array of shape (cg_dim, cg_dim, n_frames)
        """
        pass

    @abstractmethod
    def contact_map(self, config):
        """
        Must return:
            - contact_maps: array of shape (n_models, n_states, n_contacts)
            - CMS: dictionary containing mean and std of RMSD for each model and state
        """
        pass