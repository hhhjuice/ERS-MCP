"""Native fMoW baseline CNN inference, parameterized for device and checkpoint.

Replicates the upstream test path of methods/fMoW-baseline code/ for one image
at a time: the AOI crop is resized to 224x224 (native cv2.resize on the bbox
crop), converted channel-first, passed through
keras.applications.imagenet_utils.preprocess_input and divided by 255 exactly
like load_cnn_batch, then forwarded through the DenseNet-161 head-fusion
network and softmaxed over the 62 functional classes. The upstream
weight-loading line is commented out in its test_models(); this wrapper loads
the released .model checkpoint explicitly. See NOTICE and SOURCE.md.
"""
import numpy as np

TARGET_SIZE = (224, 224)


class FmowClassifier:
    def __init__(self, checkpoint_path, device):
        import tensorflow as tf

        self.device_spec = _select_device(device)
        with tf.device(self.device_spec):
            from .densenet import DenseNetImageNet161

            base = DenseNetImageNet161(input_shape=(TARGET_SIZE[0], TARGET_SIZE[1], 3), include_top=False)
            structure = base.layers[-1].output
            width = 4096  # upstream params.cnn_image_layer_length (fc1/fc2 hidden width)
            structure = tf.keras.layers.Dense(width, activation="relu", name="fc1")(structure)
            structure = tf.keras.layers.Dropout(0.5)(structure)
            structure = tf.keras.layers.Dense(width, activation="relu", name="fc2")(structure)
            structure = tf.keras.layers.Dropout(0.5)(structure)
            predictions = tf.keras.layers.Dense(63, activation="softmax")(structure)
            model = tf.keras.models.Model(base.input, predictions)
            model.load_weights(str(checkpoint_path))
        self.model = model

    def predict(self, image):
        """One HxWx3 uint8 RGB array -> 63 softmax scores."""
        import cv2
        import tensorflow as tf
        from keras.applications import imagenet_utils

        resized = cv2.resize(image, TARGET_SIZE).astype(np.uint8)
        array = resized.astype("float32")
        array = imagenet_utils.preprocess_input(np.expand_dims(array, 0))
        array = array / 255.0
        with tf.device(self.device_spec):
            scores = self.model.predict(array, verbose=0)
        return scores[0]


def _select_device(requested):
    """TensorFlow counterpart of the shared torch device contract."""
    import re

    import tensorflow as tf
    from rs_tool_contracts.execution import ToolFailure

    if not isinstance(requested, str) or re.fullmatch(r"auto|cpu|cuda:\d+", requested) is None:
        raise ToolFailure("INVALID_INPUT", "Device must be auto, cpu or cuda:N")
    gpus = tf.config.list_physical_devices("GPU")
    selected = "cuda:0" if requested == "auto" and gpus else requested
    if selected == "auto":
        selected = "cpu"
    if selected.startswith("cuda:"):
        index = int(selected.split(":")[1])
        if index >= len(gpus):
            raise ToolFailure("DEVICE_UNAVAILABLE", "The requested CUDA device is unavailable",
                              "Choose an available device explicitly.")
        selected = f"/GPU:{index}"
    else:
        selected = "/CPU:0"
    return selected
