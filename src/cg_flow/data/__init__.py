from .aib import AibPreprocessor
from .cln import ClnPreprocessor
from .deca import DecaPreprocessor
from .lemon import LemonPreprocessor
from .ntl9 import Ntl9Preprocessor

PREPROCESSOR_REGISTRY = {
    "lemon": LemonPreprocessor,
    "cln": ClnPreprocessor,
    "ntl9": Ntl9Preprocessor,
    "aib": AibPreprocessor,
    "deca": DecaPreprocessor,
}

def get_preprocessor(example_name: str):
    """Factory function to fetch the correct preprocessor class."""
    # Convert example_name to lowercase or handle partial matches if needed
    for key, preprocessor_cls in PREPROCESSOR_REGISTRY.items():
        if key in example_name.lower():
            return preprocessor_cls()
            
    raise ValueError(f"No preprocessor registered for example: '{example_name}'. "
                     f"Available: {list(PREPROCESSOR_REGISTRY.keys())}")
