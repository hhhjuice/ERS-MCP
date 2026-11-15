"""Official P²Net inference resize (MIT, WindVChen 2022)."""

import cv2
import numpy as np
from PIL import Image

def customResize(img, new_shape=(224, 224), color=(0, 0, 0), scaleup=True):
    if(len(np.asarray(img).shape) == 2):
        img = cv2.cvtColor(np.asarray(img), cv2.COLOR_GRAY2BGR)
    else:
        img = cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR)
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better test mAP)
        r = min(r, 1.0)

    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    img = Image.fromarray(cv2.cvtColor(np.asarray(img),cv2.COLOR_BGR2RGB))
    return img
