nntool.api.types
----------------

.. automodule:: nntool.api.types

    Node Options Class
    ------------------

    .. autoclass:: NodeOptions

    Base Nodes classes
    ------------------

    .. autoclass:: NNNodeBase
        :members: at_options, get_valid_at_options

    .. autoclass:: ConstantInputNode
        :members: plot_distribution

    Filter Nodes classes
    --------------------

    .. autoclass:: Conv2DNode

    .. autoclass:: LinearNode

    Pooling Nodes classes
    ---------------------

    .. autoclass:: PoolingNodeBase

    .. autoclass:: MaxPoolNode

    .. autoclass:: AveragePoolNode

    .. autoclass:: GlobalPoolingNodeBase

    .. autoclass:: GlobalMaxPoolNode

    .. autoclass:: GlobalMinPoolNode

    .. autoclass:: GlobalSumPoolNode

    .. autoclass:: GlobalAveragePoolNode

    Activations Nodes classes
    -------------------------

    .. autoclass:: HSigmoidNode

    .. autoclass:: HSwishNode

    .. autoclass:: HTanHNode

    .. autoclass:: LeakyNode

    .. autoclass:: ReluNode

    .. autoclass:: PReLUOpNode

    .. autoclass:: SigmoidNode

    .. autoclass:: SoftMaxNode

    .. autoclass:: TanHNode

    RNN Filter Nodes classes
    ------------------------

    .. autoclass:: RNNNodeBase
        :members: set_states_as_inputs, set_h_state_as_output

    .. autoclass:: LSTMNode
        :members: set_c_state_as_output

    .. autoclass:: GRUNode

    .. autoclass:: RNNNode

    Image Pre/Post Processing Nodes classes
    ---------------------------------------

    .. autoclass:: ImageFormatNode

    .. autoclass:: BilinearResizerNode

    .. autoclass:: NearestNeighborResizerNode

    .. autoclass:: NMSNode

    .. autoclass:: SSDDetectorNode
        :members: nms_iou_threshold, nms_score_threshold

    DSP Nodes classes
    -----------------

    .. autoclass:: DSPNodeBase
        :members: frame_size, frame_step, n_frames, window_size, win_fn, window_pad, n_fft, power, pad_type

    .. autoclass:: RFFT2DPreprocessingNode
        :members: librosa_stft

    .. autoclass:: IRFFT2DPreprocessingNode
        :members:

    .. autoclass:: MFCCPreprocessingNode
        :members: sample_rate, fmin, fmax, fbank_type, librosa_norm, mel_filterbanks_file, log_type, log_offset, log_clipval, n_dct, dct_norm, librosa_mfcc, librosa_melspectrogram, librosa_logmelspectrogram

    Tensor Arithmetic Nodes classes
    -------------------------------

    .. autoclass:: MatMulOpNode

    .. autoclass:: MatMulTransposedNode

    .. autoclass:: MatrixAddNode

    .. autoclass:: MatrixDivNode

    .. autoclass:: MatrixMulNode

    .. autoclass:: MatrixSubNode

    .. autoclass:: MaxOpNode

    .. autoclass:: MinOpNode

    .. autoclass:: PowOpNode

    .. autoclass:: SquaredDifferenceNode

    Tensor Shape Nodes classes
    --------------------------

    .. autoclass:: BatchToSpaceNode

    .. autoclass:: ConcatNode

    .. autoclass:: ExpandNode

    .. autoclass:: GatherElementsNode

    .. autoclass:: GatherNDNode

    .. autoclass:: GatherNode

    .. autoclass:: RepeatNode

    .. autoclass:: ReshapeNode

    .. autoclass:: ReverseNode

    .. autoclass:: ScatterNdNode

    .. autoclass:: SpaceToBatchNode

    .. autoclass:: SplitNode

    .. autoclass:: StridedSliceNode

    .. autoclass:: TransposeNode

    Piecewise operators Nodes classes
    ---------------------------------

    .. autoclass:: ErfOpNode

    .. autoclass:: ExpOpNode

    .. autoclass:: LogOpNode

    .. autoclass:: NegOpNode

    .. autoclass:: RSqrtOpNode

    .. autoclass:: SqrtOpNode

    .. autoclass:: UnaryOpNodeBase
