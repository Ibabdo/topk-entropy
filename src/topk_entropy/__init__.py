"""Full-vocabulary entropy and perplexity from top-K token log-probabilities."""
from .core import TopKEntropy, estimate, from_logprobs, h_gauss, schur_bounds

__version__ = "0.1.0"
__all__ = ["schur_bounds", "h_gauss", "estimate", "from_logprobs", "TopKEntropy", "__version__"]
