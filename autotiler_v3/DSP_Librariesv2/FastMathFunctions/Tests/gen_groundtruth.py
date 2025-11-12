import numpy as np
import argparse
import argcomplete
from bfloat16 import bfloat16

def create_parser():
    # create the top-level parser
    parser = argparse.ArgumentParser(prog='fft_at_generators')

    parser.add_argument('--input_file')
    parser.add_argument('--output_file')
    parser.add_argument('--buff_size', default=1000, type=int)
    parser.add_argument('--function', default="log", choices=["log", "db"])
    parser.add_argument('--dtype', default=0, choices=[0, 1, 2], type=int)

    return parser

if __name__ == '__main__':
    parser = create_parser()
    argcomplete.autocomplete(parser)
    args = parser.parse_args()
    print(f"Creating Ground truth for {args.function} with data type: {args.dtype}")

    in_arr = np.linspace(0.1, 100, args.buff_size).astype(np.float32)
    if args.function == "log":
        out_arr = np.log(in_arr)
    elif args.function == "db":
        out_arr = 10*np.log10(in_arr)
    else:
        raise ValueError("Not implemented")

    dtype = np.float32
    if args.dtype == 1:
        dtype = np.float16
    elif args.dtype == 2:
        dtype = bfloat16

    in_arr.astype(dtype).tofile(args.input_file)
    out_arr.astype(np.float32).tofile(args.output_file)
