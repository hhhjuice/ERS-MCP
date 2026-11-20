"""P2Net v3 public API. Model internals are not a compatibility interface."""
__version__ = "3.0.0"


def classify_ships(**arguments):
    from .api import classify_ships as implementation
    return implementation(**arguments)


def list_models(**arguments):
    from .api import list_models as implementation
    return implementation(**arguments)
