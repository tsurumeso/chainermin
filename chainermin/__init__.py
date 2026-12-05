from ml_dtypes import bfloat16  # NOQA

from chainermin import functions  # NOQA
from chainermin.functions import basic_math
from chainermin import initializers  # NOQA
from chainermin import links  # NOQA
from chainermin import optimizers  # NOQA
from chainermin.config import inference_mode  # NOQA

from chainermin.link import Chain  # NOQA

basic_math.install_variable_arithmetics()
