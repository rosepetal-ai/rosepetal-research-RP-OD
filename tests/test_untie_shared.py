# RP-OD - Copyright (C) 2026 Rosepetal AI
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Rosepetal-Enterprise-License
# See LICENSE for licensing terms and commercial inquiries.
"""Shared weights in the ONNX (one initializer, several consumers, directly or through Identity) are compiled wrong
by the OpenVINO GPU plugin in fp16: the exporter gives every consumer its own copy."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
import torch.nn as nn

from rpod import RPOD
from rpod.engine.exporter import untie_shared_initializers, shared_initializers  # untie first: the red check names it

ATOL = 1e-6


def run(onnx_path, feeds):
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    return sess.run(None, feeds)


def assert_same_outputs(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=0, atol=ATOL)


class _Twice(nn.Module):
    """One Linear applied twice: its weight and bias are shared in the export."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        return self.fc(torch.relu(self.fc(x)))


def test_untie_a_submodule_used_twice(tmp_path):
    torch.manual_seed(0)
    x = torch.rand(1, 8)
    path = tmp_path / 'twice.onnx'
    torch.onnx.export(_Twice().eval(), (x,), str(path), input_names=['x'], output_names=['y'], opset_version=17,
                      dynamo=False)
    assert shared_initializers(path)
    before = run(path, {'x': x.numpy()})
    untie_shared_initializers(path)
    assert shared_initializers(path) == []
    onnx.checker.check_model(onnx.load(str(path)))
    assert_same_outputs(before, run(path, {'x': x.numpy()}))


def test_untie_follows_identity(tmp_path):
    """W -> Identity -> Wi, consumed by two MatMul: shared through the Identity."""
    w = numpy_helper.from_array(np.arange(4, dtype=np.float32).reshape(2, 2), 'W')
    graph = helper.make_graph(
        [helper.make_node('Identity', ['W'], ['Wi']),
         helper.make_node('MatMul', ['x', 'Wi'], ['a']),
         helper.make_node('MatMul', ['y', 'Wi'], ['b'])],
        'shared_through_identity',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 2]),
         helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info('a', TensorProto.FLOAT, [1, 2]),
         helper.make_tensor_value_info('b', TensorProto.FLOAT, [1, 2])],
        initializer=[w])
    path = tmp_path / 'identity.onnx'
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)]), str(path))
    feeds = {'x': np.array([[1, 2]], np.float32), 'y': np.array([[3, -1]], np.float32)}
    assert shared_initializers(path)
    before = run(path, feeds)
    untie_shared_initializers(path)
    assert shared_initializers(path) == []
    onnx.checker.check_model(onnx.load(str(path)))
    assert_same_outputs(before, run(path, feeds))


def test_export_without_untie_keeps_shared_weights(trained_ckpt, tmp_path, monkeypatch):
    """The decoder shares query_pos_head across layers: without the untie the export carries shared initializers."""
    monkeypatch.setattr('rpod.engine.exporter.untie_shared_initializers', lambda p: None)
    out = RPOD(trained_ckpt).export(tmp_path / 'tied')
    assert shared_initializers(out / 'model.onnx')


def test_export_unties_the_decoder(trained_ckpt, tmp_path, monkeypatch):
    m = RPOD(trained_ckpt)
    path = m.export(tmp_path / 'untied') / 'model.onnx'
    assert shared_initializers(path) == []
    assert [o.name for o in onnx.load(str(path)).graph.output] == ['dets', 'labels']
    # DECISION: "outputs unchanged" = same ORT outputs as the same checkpoint exported with the untie disabled
    monkeypatch.setattr('rpod.engine.exporter.untie_shared_initializers', lambda p: None)
    tied = m.export(tmp_path / 'tied') / 'model.onnx'
    feeds = {'images': torch.rand(1, 3, *m.imgsz, generator=torch.Generator().manual_seed(0)).numpy()}
    assert_same_outputs(run(tied, feeds), run(path, feeds))
