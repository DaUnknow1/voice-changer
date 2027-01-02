#!/usr/bin/env python3
"""Makes the network of the vocal separation (src/apps/server-core/assets/vocals.xml / .bin).

Input: the Spleeter 2stems model of Deezer (MIT) as ONNX, in the form published by sherpa-onnx:
  https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/sherpa-onnx-spleeter-2stems.tar.bz2
Output: one OpenVINO IR (16 bit weights) that holds both halves, for one channel and a free number of frames:
  mag     [1, 1, T, 1024]  magnitudes of the 1024 lowest bins (44.1 kHz, Hann window of 4096, hop 1024); T: multiple of 64
  vocals  [1, 1, T, 1024]  how much of each bin is voice, 0..1, before the two halves are weighed against each other
  music   [1, 1, T, 1024]  the same for everything else
The model was trained on stereo.  Mono goes into both channels, which is the same as adding up the weights of the first
convolution; of the output the mean of both channels is taken.

  pip install openvino==2026.5.1 numpy
  make_vocals_ir.py <folder with vocals.onnx and accompaniment.onnx> <output folder>
"""
import os
import sys

import numpy as np
import openvino as ov
from openvino import opset13 as op


def mask_of(core, path, mag):
    """The network of `path` applied to `mag`, without its last step (mask x input)."""
    model = core.read_model(path)
    model.reshape([2, 1, ov.Dimension(64, 4096), 1024])
    result = model.get_results()[0]
    last = result.input_value(0).get_node()
    while last.get_type_name() != "Multiply":  # layout changes after the product
        last = last.input_value(0).get_node()
    sigmoid = next(v for v in last.input_values() if find_sigmoid(v.get_node()))
    stereo = op.concat([mag, mag], 0)  # [channels, 1, T, 1024]
    parameter = model.get_parameters()[0]
    for target in list(parameter.output(0).get_target_inputs()):
        target.replace_source_output(stereo.output(0))
    return sigmoid


def find_sigmoid(node, depth=6):
    if node.get_type_name() == "Sigmoid":
        return True
    return depth > 0 and len(node.inputs()) > 0 and node.get_type_name() in ("Transpose", "Reshape", "Unsqueeze", "Squeeze") and find_sigmoid(
        node.input_value(0).get_node(), depth - 1)


def main():
    source, out = sys.argv[1:]
    core = ov.Core()
    mag = op.parameter([1, 1, -1, 1024], np.float32, name="mag")
    mag.output(0).set_names({"mag"})
    outputs = []
    for file, name in (("vocals.onnx", "vocals"), ("accompaniment.onnx", "music")):
        mask = mask_of(core, os.path.join(source, file), mag)
        print(name, mask.get_node().get_type_name(), mask.get_partial_shape())
        mono = mask
        shape = mask.get_partial_shape()
        channel = next(i for i in range(4) if shape[i].is_static and shape[i].get_length() == 2)
        mono = op.reduce_mean(mask, np.array([channel], np.int64), keep_dims=True)
        if channel != 0:
            order = [channel] + [i for i in range(4) if i != channel]
            mono = op.transpose(mono, np.array(order, np.int64))
        mono.output(0).set_names({name})
        outputs.append(op.result(mono))
    model = ov.Model(outputs, [mag], "vocals")
    model.validate_nodes_and_infer_types()
    print(model)
    os.makedirs(out, exist_ok=True)
    ov.save_model(model, os.path.join(out, "vocals.xml"), compress_to_fp16=True)
    for f in ("vocals.xml", "vocals.bin"):
        print(f, os.path.getsize(os.path.join(out, f)))


main()
