"""Restored DenseNet-161 builder for the fMoW baseline CNN.

The upstream repository imports `from .DenseNet import densenet`, but that
module is absent from the upstream release (see NOTICE). This module restores
the conventional bottleneck DenseNet-161 configuration used by the public
Keras implementation the upstream code targets (growth 48, initial filters 96,
compression 0.5, four dense blocks of 6/12/36/24 layers) with the same call
signature `DenseNetImageNet161(input_shape=..., include_top=False,
input_tensor=...)`. Weight loading from the released .model files and layer
name matching are verified at acceptance; until then structure fidelity is
documented as pending.
"""
from tensorflow import keras
from tensorflow.keras import layers


def __conv_block(input_tensor, growth_rate, dropout_rate=None):
    x = layers.BatchNormalization()(input_tensor)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(4 * growth_rate, 1, use_bias=False)(x)
    if dropout_rate:
        x = layers.Dropout(dropout_rate)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(growth_rate, 3, padding="same", use_bias=False)(x)
    if dropout_rate:
        x = layers.Dropout(dropout_rate)(x)
    return layers.Concatenate()([input_tensor, x])


def __transition_block(input_tensor, reduction):
    x = layers.BatchNormalization()(input_tensor)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(int(input_tensor.shape[-1] * reduction), 1, use_bias=False)(x)
    x = layers.AveragePooling2D(2, strides=2)(x)
    return x


def __dense_block(input_tensor, layers_count, growth_rate, dropout_rate):
    x = input_tensor
    for _ in range(layers_count):
        x = __conv_block(x, growth_rate, dropout_rate)
    return x


def DenseNetImageNet161(input_shape=None, include_top=False, input_tensor=None, dropout_rate=0.2):
    if input_tensor is None:
        input_tensor = layers.Input(shape=input_shape)
    x = layers.Conv2D(96, 7, strides=2, padding="same", use_bias=False)(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
    for block_layers, reduction in zip((6, 12, 36), (0.5, 0.5, 0.5)):
        x = __dense_block(x, block_layers, 48, dropout_rate)
        x = __transition_block(x, reduction)
    x = __dense_block(x, 24, 48, dropout_rate)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    if include_top:
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(1000, activation="softmax")(x)
    else:
        x = layers.GlobalAveragePooling2D()(x)
    return keras.models.Model(input_tensor, x)
