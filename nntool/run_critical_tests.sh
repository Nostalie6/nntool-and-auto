python -m pytest -n 8 --runslow \
    tests/test_buildsystem.py \
    tests/test_critical_nn.py \
    tests/test_conv_ne16.py::test_conv_2 \
    tests/test_conv_ne16.py::test_matadd_node \
    tests/test_conv_ne16.py::test_rnn_node \
    tests/test_conv_ne16.py::test_resize \
    tests/test_tinyml.py
