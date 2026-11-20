import torch
from drnet_tool.taxonomy import FINE_TO_COARSE, PARENTS


def convert_label(labels):
    """Map labels to parents without moving them off their input device."""
    mapping = labels.new_tensor((*FINE_TO_COARSE, 5))
    indices = labels.long()
    valid = (indices >= 0) & (indices < len(FINE_TO_COARSE))
    return torch.where(valid, mapping[indices.clamp(0, 37)], labels.new_full(labels.shape, 5))


def convert_label_inverse(cls):
    # Preserve methods/DRNet's original overlapping inverse groups, including
    # Tennis_Court (33) in group 4. Presentation parents must not alter inference.
    if cls == 0:
        return range(0, 11)
    elif cls == 1:
        return range(11, 20)
    elif cls == 2:
        return range(20, 30)
    elif cls == 3:
        return range(30, 34)
    elif cls == 4:
        return range(33, 37)
    return 37
