# NNTool

NNTool is the Greenwaves-Technologies tool to facilitate users deploying Neural Networks onto GAP processors. It is a python based tool that is meant to read a NN graph description, quantize it to the desired quantization scheme and compile it to an intermidiate representation that is fed then to the Autotiler tool, the code generator that is used to finally create the NN C-code to run on the target. As the Autotiler, NNTool comes as part of the [GAP SDK](https://github.com/GreenWaves-Technologies/gap_sdk).

#  Table of Contents

- [Requirements](#requirements)
- [Documentation](#documentation)
- [Common Issues](#common-issues)


## Requirements

To install the necessary requirements for the NNTool to work properly:
```
pip install -r requirements.txt
```

## Documentation

To get the full documentation please refer to the GAP SDK Documentation. It contains also NNTool and Autotiler full documentation and application notes.

## Common Issues

<details open>
  <summary><b>RuntimeError: module compiled against API version 0x10 but this version of numpy is 0xe</b></summary>
	When changing the numpy version, the bfloat16 package underneath was compiled against a different numpy and can lead to segmentation fault. To solve it you need to uninstall bfloat16 and reinstall it making sure you don't use the pip cached version:

	pip uninstall bfloat16
	pip install bfloat16 --no-cache-dir
</details>
