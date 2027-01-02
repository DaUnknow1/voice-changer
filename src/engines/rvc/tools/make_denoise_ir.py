"""Makes the OpenVINO form of DeepFilterNet3 (src/apps/server-core/assets/denoise.xml / .bin) that runs on the NPU.

    python make_denoise_ir.py DeepFilterNet3_onnx.tar.gz OUT_DIR [--check]

DeepFilterNet3_onnx.tar.gz is the file in models/ of https://github.com/Rikorose/DeepFilterNet (MIT / Apache-2.0).
Needs openvino and numpy; --check compares the result with the original networks (onnxruntime).

The three networks of the original (encoder, ERB decoder, deep filter decoder) become one, for T new frames a call.
What it remembers between calls is not inside: the caller passes the frames before the new ones, and the states of the
five GRU layers go in and come out.  T is free in the file; the caller fixes it before compiling.

  in   feat_erb   [1, 1, 2 + T, 32]   2 old frames first (the first convolution looks back 2 frames)
       feat_spec  [1, 2, 6 + T, 96]   6 old frames first (that convolution, then one that looks back 4)
       state      [1, 5, 256]         zeros at the start
  out  mask       [1, 1, T, 32]
       coefs      [1, T, 96, 10]
       lsnr       [1, T, 1]
       state_out  [1, 5, 256]
"""
import io
import os
import sys
import tarfile
import tempfile

import numpy as np
import openvino as ov
from openvino import opset13 as op

CONTEXT_ERB, CONTEXT_SPEC, DF_PATH_LOOKBACK = 2, 6, 4
STATE = [1, 5, 256]


def constant(v):
    return op.constant(np.array(v, np.int64))


def build(files):
    core = ov.Core()
    with tempfile.TemporaryDirectory() as d:
        parts = {}
        for n in ("enc", "erb_dec", "df_dec"):
            path = os.path.join(d, n + ".onnx")
            with open(path, "wb") as f:
                f.write(files[n])
            parts[n] = core.read_model(path)
            keep = parts[n].clone()  # the file is mapped; let go of it before the folder is removed
            parts[n] = keep
        return merge(parts)


def merge(parts):
    def find(model, kind):
        return [o for o in model.get_ordered_ops() if o.get_type_name() == kind]

    def source(model, name):  # what a Result returns
        return next(r for r in model.outputs if name in r.get_names()).get_node().input_value(0)

    def param(model, name):
        return next(i for i in model.inputs if name in i.get_names()).get_node()

    def replace(output, new):
        for target in list(output.get_target_inputs()):
            target.replace_source_output(new)

    enc, erb, dfd = parts["enc"], parts["erb_dec"], parts["df_dec"]
    # looked up before the parts are connected: afterwards, a search in a decoder would find the encoder as well
    gru = [g for m in (enc, erb, dfd) for g in find(m, "GRUSequence")]  # encoder, ERB decoder (2), deep filter decoder (2)
    assert len(gru) == STATE[1]
    (c0_pad,) = find(dfd, "Pad")
    feat_erb = op.parameter([1, 1, -1, 32], np.float32, name="feat_erb")
    feat_spec = op.parameter([1, 2, -1, 96], np.float32, name="feat_spec")
    state = op.parameter(STATE, np.float32, name="state")

    # the encoder: old frames instead of zero padding
    pads = {p.input_value(0).get_node().get_friendly_name(): p for p in find(enc, "Pad")}
    replace(pads["feat_erb"].output(0), feat_erb.output(0))
    replace(pads["feat_spec"].output(0), feat_spec.output(0))
    out = {n: source(enc, n) for n in ("e0", "e1", "e2", "e3", "emb", "c0", "lsnr")}
    # c0 has 4 old frames in front, for the deep filter decoder only
    recent = op.slice(out["c0"].get_node(), constant([DF_PATH_LOOKBACK]), constant([np.iinfo(np.int64).max]), constant([1]), constant([2]))
    for target in list(out["c0"].get_target_inputs()):
        if target.get_node().get_type_name() not in ("Result", "Slice"):
            target.replace_source_output(recent.output(0))

    for n in ("e0", "e1", "e2", "e3", "emb"):
        replace(param(erb, n).output(0), out[n])
    replace(param(dfd, "emb").output(0), out["emb"])
    c0 = param(dfd, "c0")
    replace(c0_pad.output(0), out["c0"])
    replace(c0.output(0), recent.output(0))  # only its shape is read

    after = []
    for i, g in enumerate(gru):
        h = op.slice(state, constant([i]), constant([i + 1]), constant([1]), constant([1]))
        g.input(1).replace_source_output(h.output(0))
        after.append(g.output(1))

    def result(value, name):
        value = value.get_node() if value.get_node().get_output_size() == 1 else value
        r = op.result(value, name=name)
        r.output(0).get_tensor().set_names({name})
        return r

    results = [
        result(source(erb, "m"), "mask"),
        result(source(dfd, "coefs"), "coefs"),
        result(out["lsnr"], "lsnr"),
        result(op.concat(after, 1).output(0), "state_out"),
    ]
    for p, n in ((feat_erb, "feat_erb"), (feat_spec, "feat_spec"), (state, "state")):
        p.output(0).get_tensor().set_names({n})
    model = ov.Model(results, [feat_erb, feat_spec, state], "deepfilternet3")
    model.validate_nodes_and_infer_types()
    return model


def fix_frames(model, t):
    m = model.clone()
    m.reshape({"feat_erb": [1, 1, CONTEXT_ERB + t, 32], "feat_spec": [1, 2, CONTEXT_SPEC + t, 96], "state": STATE})
    return m


def check(files, model, what, tolerance):
    import onnxruntime as ort

    net = {n: ort.InferenceSession(files[n]) for n in ("enc", "erb_dec", "df_dec")}
    rng = np.random.default_rng(1)
    frames = 300
    a = rng.standard_normal((1, 1, frames, 32)).astype(np.float32) * 0.3
    b = rng.standard_normal((1, 2, frames, 96)).astype(np.float32) * 0.7
    e = dict(zip([o.name for o in net["enc"].get_outputs()], net["enc"].run(None, {"feat_erb": a, "feat_spec": b})))
    mask = net["erb_dec"].run(["m"], {k: e[k] for k in ("emb", "e3", "e2", "e1", "e0")})[0]
    coefs = net["df_dec"].run(["coefs"], {"emb": e["emb"], "c0": e["c0"]})[0]
    core = ov.Core()
    for t in (1, 25, 100):
        m = core.compile_model(fix_frames(model, t), "CPU")
        pa = np.concatenate([np.zeros((1, 1, CONTEXT_ERB, 32), np.float32), a], 2)
        pb = np.concatenate([np.zeros((1, 2, CONTEXT_SPEC, 96), np.float32), b], 2)
        s, got = np.zeros(STATE, np.float32), {"mask": [], "coefs": [], "lsnr": []}
        for i in range(0, frames, t):
            r = m([pa[:, :, i : i + t + CONTEXT_ERB], pb[:, :, i : i + t + CONTEXT_SPEC], s])
            s = r["state_out"].copy()
            for k in got:
                got[k].append(r[k].copy())
        # the original starts with 4 frames of zeros where this one has the response to silence
        for k, ref, axis in (("mask", mask, 2), ("coefs", coefs, 1), ("lsnr", e["lsnr"], 1)):
            g = np.concatenate(got[k], axis)
            d = np.abs(np.take(g - ref, range(DF_PATH_LOOKBACK, frames), axis)).max()
            print(f"{what} T={t:3d} {k:5s} largest difference {d:.2e} (values up to {np.abs(ref).max():.2f})")
            assert d < tolerance * max(1.0, np.abs(ref).max()), (t, k, d)


def main():
    src, out = sys.argv[1], sys.argv[2]
    with tarfile.open(src) as tar:
        files = {os.path.basename(m.name)[:-5]: tar.extractfile(m).read() for m in tar if m.name.endswith(".onnx")}
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "denoise.xml")
    model = build(files)
    ov.save_model(model, path, compress_to_fp16=True)
    print({f: os.path.getsize(os.path.join(out, f)) for f in ("denoise.xml", "denoise.bin")})
    if "--check" in sys.argv:
        check(files, model, "fp32 weights", 1e-4)
        check(files, ov.Core().read_model(path), "fp16 weights", 2e-2)


if __name__ == "__main__":
    main()
