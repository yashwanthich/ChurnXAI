import tensorflow as tf
from tensorflow.keras import layers, Model

INPUT_FEATURES = 19
FILTERS = 128
KERNEL_SIZE = 5
REDUCTION_RATIO = 8


class ChannelAttention(layers.Layer):
    def __init__(self, channels=FILTERS, reduction_ratio=REDUCTION_RATIO):
        super().__init__()
        self.fc1 = layers.Dense(
            max(1, channels // reduction_ratio),
            activation="relu"
        )
        self.fc2 = layers.Dense(channels, activation="sigmoid")

    def call(self, inputs):
        pooled = tf.reduce_mean(inputs, axis=1)
        weights = self.fc2(self.fc1(pooled))
        weights = tf.expand_dims(weights, axis=1)
        return inputs * weights


class SpatialAttention(layers.Layer):
    def __init__(self):
        super().__init__()
        self.max_pool = layers.MaxPooling1D(
            pool_size=3, strides=1, padding="same"
        )
        self.avg_pool = layers.AveragePooling1D(
            pool_size=3, strides=1, padding="same"
        )
        self.conv = layers.Conv1D(
            filters=1, kernel_size=3,
            padding="same", activation="sigmoid"
        )

    def call(self, inputs):
        max_features = self.max_pool(inputs)
        avg_features = self.avg_pool(inputs)
        combined = tf.concat([max_features, avg_features], axis=-1)
        attention = self.conv(combined)
        return inputs * attention


def residual_block(inputs):
    x = layers.Conv1D(
        FILTERS, KERNEL_SIZE, activation="relu", padding="same"
    )(inputs)
    x = layers.Conv1D(
        FILTERS, KERNEL_SIZE, activation="relu", padding="same"
    )(x)
    x = layers.Add()([inputs, x])
    return layers.Activation("relu")(x)


def build_model():
    inputs = layers.Input(shape=(INPUT_FEATURES, 1))

    x = layers.Conv1D(
        FILTERS, KERNEL_SIZE, activation="relu"
    )(inputs)
    x = residual_block(x)
    x = ChannelAttention()(x)
    x = SpatialAttention()(x)

    x = layers.Conv1D(
        FILTERS, KERNEL_SIZE,
        activation="relu", padding="same"
    )(x)
    x = residual_block(x)
    x = ChannelAttention()(x)
    x = SpatialAttention()(x)

    x = layers.Flatten()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(FILTERS, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return Model(inputs, outputs, name="ChurnNet_reproduction_check")


if __name__ == "__main__":
    model = build_model()
    print("\nChurnNet architecture parameter check")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Total parameters:", f"{model.count_params():,}")
    print("Parameters in millions:", f"{model.count_params()/1_000_000:.3f}M")
    model.summary()
