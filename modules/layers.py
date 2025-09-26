from typing import Optional, Tuple
import tensorflow as tf
from tensorflow.keras import activations
from tensorflow.keras.layers import Layer, InputSpec
try:
    from keras.utils import conv_utils
except Exception:  # older TF fallback
    from tensorflow.keras.utils import conv_utils

# Re-export common pooling layers (some code may import these from here)
from tensorflow.keras.layers import (
    AveragePooling1D, AveragePooling2D, AveragePooling3D,
    MaxPooling1D, MaxPooling2D, MaxPooling3D
)
def _l1_pruning(weights, hyp):
    if hyp is None:
        return weights
    hard = tf.cast(tf.greater(tf.abs(weights), hyp), tf.float32)
    return weights * hard
class DecomposedDense(Layer):
    """
    Dense-like layer whose effective kernel is composed as:
      theta = sw * mask + aw + sum_k( aw_kb[..., k] * atten[..., k] )
    The tensors sw/aw/aw_kb/atten/mask/bias are provided by the model code.
    """
    def __init__(
        self,
        units: int,
        activation=None,
        use_bias: bool = False,
        lambda_l1: Optional[float] = None,
        lambda_mask: Optional[float] = None,
        shared=None,
        adaptive=None,
        from_kb=None,
        atten=None,
        mask=None,
        bias=None,
        name: Optional[str] = None,
        trainable: bool = True,
        dtype=None,
        **kwargs
    ):
        # Swallow Dense-specific kwargs so Layer doesn't complain
        self.kernel_initializer   = kwargs.pop('kernel_initializer', None)
        self.bias_initializer     = kwargs.pop('bias_initializer', None)
        self.kernel_regularizer   = kwargs.pop('kernel_regularizer', None)
        self.bias_regularizer     = kwargs.pop('bias_regularizer', None)
        self.kernel_constraint    = kwargs.pop('kernel_constraint', None)
        self.bias_constraint      = kwargs.pop('bias_constraint', None)
        activity_regularizer      = kwargs.pop('activity_regularizer', None)
        # (input_shape/input_dim may be passed; ignore here)
        kwargs.pop('input_shape', None)
        kwargs.pop('input_dim', None)

        super().__init__(
            name=name, trainable=trainable, dtype=dtype,
            activity_regularizer=activity_regularizer, **kwargs
        )
        self.units = int(units)
        self.activation = activations.get(activation)
        self.use_bias = use_bias

        # decomposition parts
        self.sw = shared
        self.aw = adaptive
        self.aw_kb = from_kb
        self.atten = atten
        self.mask = mask
        self.bias_tensor = bias

        # pruning hparams
        self.lambda_l1 = lambda_l1
        self.lambda_mask = lambda_mask

        self.input_spec = InputSpec(min_ndim=2)

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        self.input_spec = InputSpec(min_ndim=2, axes={-1: input_dim})
        super().build(input_shape)

    def call(self, inputs, training=None):
        # Compose effective kernel
        aw   = self.aw   if training else _l1_pruning(self.aw,   self.lambda_l1)
        mask = self.mask if training else _l1_pruning(self.mask, self.lambda_mask)

        sw = self.sw
        aw_kb = self.aw_kb
        atten = self.atten

        kb_term = 0.0
        if aw_kb is not None and atten is not None:
            kb_term = tf.reduce_sum(aw_kb * atten, axis=-1)

        theta = sw * mask + aw + kb_term  # [in_dim, units]

        x = tf.convert_to_tensor(inputs)
        outputs = tf.linalg.matmul(x, theta)

        if self.use_bias and self.bias_tensor is not None:
            outputs = tf.nn.bias_add(outputs, self.bias_tensor)

        if self.activation is not None:
            outputs = self.activation(outputs)
        return outputs

    def compute_output_shape(self, input_shape):
        return tuple(input_shape[:-1]) + (self.units,)


# --------------------------
# DecomposedConv (2D)
# --------------------------
class DecomposedConv(Layer):
    """
    Conv2D-like layer with decomposed kernel:
      theta = sw * mask + aw + sum_k( aw_kb[..., k] * atten[..., k] )
    Uses tf.nn.conv2d in NHWC by default.
    """
    def __init__(
        self,
        filters: int,
        kernel_size: Tuple[int, int],
        strides: Tuple[int, int] = (1, 1),
        padding: str = "valid",
        data_format: Optional[str] = None,
        dilation_rate: Tuple[int, int] = (1, 1),
        activation=None,
        use_bias: bool = False,
        lambda_l1: Optional[float] = None,
        lambda_mask: Optional[float] = None,
        shared=None,
        adaptive=None,
        from_kb=None,
        atten=None,
        mask=None,
        bias=None,
        name: Optional[str] = None,
        trainable: bool = True,
        dtype=None,
        **kwargs
    ):
        # Swallow Conv2D-specific kwargs so Layer doesn't complain
        self.kernel_initializer   = kwargs.pop('kernel_initializer', None)
        self.bias_initializer     = kwargs.pop('bias_initializer', None)
        self.kernel_regularizer   = kwargs.pop('kernel_regularizer', None)
        self.bias_regularizer     = kwargs.pop('bias_regularizer', None)
        self.kernel_constraint    = kwargs.pop('kernel_constraint', None)
        self.bias_constraint      = kwargs.pop('bias_constraint', None)
        activity_regularizer      = kwargs.pop('activity_regularizer', None)

        super().__init__(
            name=name, trainable=trainable, dtype=dtype,
            activity_regularizer=activity_regularizer, **kwargs
        )

        self.filters = int(filters)
        self.kernel_size = conv_utils.normalize_tuple(kernel_size, 2, "kernel_size")
        self.strides = conv_utils.normalize_tuple(strides, 2, "strides")
        self.padding = padding.lower()
        self.data_format = (data_format or "channels_last").lower()
        self.dilation_rate = conv_utils.normalize_tuple(dilation_rate, 2, "dilation_rate")
        self.activation = activations.get(activation)
        self.use_bias = use_bias

        # decomposition parts
        self.sw = shared
        self.aw = adaptive
        self.aw_kb = from_kb
        self.atten = atten
        self.mask = mask
        self.bias_tensor = bias

        # pruning hparams
        self.lambda_l1 = lambda_l1
        self.lambda_mask = lambda_mask

        if self.data_format != "channels_last":
            raise NotImplementedError("DecomposedConv currently supports channels_last (NHWC) only.")

        self.input_spec = InputSpec(ndim=4)

    def build(self, input_shape):
        if self.data_format == "channels_last":
            in_channels = int(input_shape[-1])
        else:
            in_channels = int(input_shape[1])

        # Precompute padding/data_format tokens for tf.nn.conv2d
        self._padding_op = conv_utils.convert_padding(self.padding)  # 'same'/'valid' -> 'SAME'/'VALID'
        self._strides   = [1, self.strides[0], self.strides[1], 1]
        self._dilations = [1, self.dilation_rate[0], self.dilation_rate[1], 1]

        # (No trainable kernel: it's composed from provided tensors.)
        self.input_spec = InputSpec(ndim=4, axes={-1: in_channels})
        super().build(input_shape)

    def call(self, inputs, training=None):
        # Compose effective kernel
        aw   = self.aw   if training else _l1_pruning(self.aw,   self.lambda_l1)
        mask = self.mask if training else _l1_pruning(self.mask, self.lambda_mask)

        sw = self.sw
        aw_kb = self.aw_kb
        atten = self.atten

        kb_term = 0.0
        if aw_kb is not None and atten is not None:
            kb_term = tf.reduce_sum(aw_kb * atten, axis=-1)

        theta = sw * mask + aw + kb_term  # [kh, kw, in_ch, out_ch]

        x = tf.convert_to_tensor(inputs)
        y = tf.nn.conv2d(
            x, theta,
            strides=self._strides,
            padding=self._padding_op,
            data_format="NHWC",
            dilations=self._dilations
        )

        if self.use_bias and self.bias_tensor is not None:
            y = tf.nn.bias_add(y, self.bias_tensor, data_format="NHWC")

        if self.activation is not None:
            y = self.activation(y)
        return y

    def compute_output_shape(self, input_shape):
        if self.data_format == "channels_last":
            space = input_shape[1:3]
        else:
            space = input_shape[2:4]
        new_space = []
        for i in range(2):
            new_dim = conv_utils.conv_output_length(
                space[i], self.kernel_size[i], padding=self.padding,
                stride=self.strides[i], dilation=self.dilation_rate[i]
            )
            new_space.append(new_dim)
        if self.data_format == "channels_last":
            return (input_shape[0], new_space[0], new_space[1], self.filters)
        return (input_shape[0], self.filters, new_space[0], new_space[1])
