"""DRNet public interface preserving the local method's native behavior."""
__version__ = "4.0.0"


def detect_oriented_objects(**arguments):
    from .api import detect_oriented_objects as implementation
    return implementation(**arguments)
