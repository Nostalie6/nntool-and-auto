
import numpy as np
from bfloat16 import bfloat16
from nntool.generation.at_types.gen_ctrl import GenCtrl

def get_argdtype(dtype):
    if dtype == np.float32:
        # return 2 # ARG_FLOAT
        return 5 # ARG_FLOAT32
    elif dtype == np.float16:
        return 3 # ARG_BFLOAT16
    elif dtype == bfloat16:
        return 4 # ARG_IEEE16

    return 0 # ARG_INT


def get_gen_ctrl_argtype(gen_ctrl, cname, dtype):
    if gen_ctrl is None:
        gen_ctrl = GenCtrl(None, cname=cname)
    else:
        gen_ctrl.cname = cname

    if dtype is not None:
        gen_ctrl.arg_dtype = get_argdtype(dtype)

    return gen_ctrl