# This script is used to plot the memory boxes of the AT memory.
# It takes a log file containing the output of the AT memory boxes.
# Example of usage:
#   python3 plot_at_mem_boxes.py at_memory_boxes.txt

from nntool.api import CompletedProcess
import matplotlib.pyplot as plt
import sys

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 plot_at_mem_boxes.py <at_memory_boxes_txt_file>")
        exit(1)

    at_memory_boxes_txt_file = sys.argv[1]
    at_log_stdout = ""
    if len(sys.argv) > 2:
        at_log_file = sys.argv[2]
        try:
            with open(at_log_file, "r") as f:
                at_log_stdout = f.read()
        except:
            print(f"Something went wrong with the at_log file {at_log_file}")

    res = CompletedProcess(
        returncode=0,
        stdout=at_log_stdout,
        at_boxes_txt_file=at_memory_boxes_txt_file
    )
    for k, v in res.basic_mem_infos.items():
        print(f"{k:>60}: {v}")
    res.plot_memory_boxes()
    plt.show()
