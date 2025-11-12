from nntool.utils.gen_twiddles import (gen_fft_swaptable_lut, gen_fft_twiddles_lut, gen_rfft_twiddles_lut)
import numpy as np
import math
import os
import argparse

def create_parser():
    # create the top-level parser
    parser = argparse.ArgumentParser(prog='mfcc_lut_gen')

    parser.add_argument('--dtype', default="float", required=True, choices=["float", "f16", "f16a"],
                        help="Path to directory where to store luts")
    parser.add_argument('--n_fft', type=int, default=1024)

    parser.add_argument('--fft_twid_path')
    parser.add_argument('--fft_swap_path')
    parser.add_argument('--rfft_twid_path', default=None)
    return parser

if __name__ == "__main__":

    parser = create_parser()
    args = parser.parse_args()

    is_real_fft = args.rfft_twid_path is not None
    n_cfft = args.n_fft // 2 if is_real_fft else args.n_fft
    print(n_cfft)
    is_rad4 = round(math.log(n_cfft, 4)) == math.log(n_cfft, 4) and n_cfft > 64

    twiddles = []
    twiddles.append(
        (args.fft_twid_path, args.dtype, gen_fft_twiddles_lut(n_cfft, rad4=is_rad4))
    )
    twiddles.append(
        (args.fft_swap_path, "short int", gen_fft_swaptable_lut(n_cfft, rad4=is_rad4).astype(np.int32))
    )
    if is_real_fft:
        twiddles.append(
            (args.rfft_twid_path, args.dtype, gen_rfft_twiddles_lut(args.n_fft))
        )

    for name, dtype, twid in twiddles:
        twid_name = os.path.splitext(os.path.split(name)[-1])[0]
        strout = f"{dtype} {twid_name}[{twid.size}] = {{"
        for i, val in enumerate(twid):
            if i % 2 == 0:
                strout += "\n\t"
            strout += f"{val:21}, "
        strout = strout[:-2] + "\n};\n"
        with open(name, "w") as f:
            f.write(strout)
