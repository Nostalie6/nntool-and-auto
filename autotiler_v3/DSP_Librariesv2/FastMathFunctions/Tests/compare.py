# %%
import numpy as np
import matplotlib.pyplot as plt
from nntool.api.utils import qsnr
import sys
from bfloat16 import bfloat16

dtype = int(sys.argv[1])

if dtype == 1:
    dtype = np.float16
elif dtype == 2:
    dtype = bfloat16
else:
    dtype = np.float32

out_gt = np.fromfile("build/OutGt.dat", np.float32)

# %%
out_gap = np.fromfile("build/OutFile.dat", dtype)
print(f"MSE {np.mean((out_gt-out_gap)**2):.3e}")
print(f"SNR {qsnr(out_gt, out_gap)}")

# %%
fig, ax = plt.subplots()
ax.plot(out_gt, label="numpy")
ax.plot(out_gap, label="gap")
plt.legend()
plt.show()
# %%
