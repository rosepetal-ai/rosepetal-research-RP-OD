# RP-OD - Copyright (C) 2026 Rosepetal AI
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Rosepetal-Enterprise-License
# See LICENSE for licensing terms and commercial inquiries.
"""unfuse_inverse_sigmoid on graphs the RP-OD export does not produce but DEIMv2 or a repaired ONNX may."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest

from rpod.engine.exporter import (fusable_inverse_sigmoid, shared_initializers, unfuse_inverse_sigmoid,
                                  untie_shared_initializers)


def run(path, feeds):
    return ort.InferenceSession(str(path), providers=['CPUExecutionProvider']).run(None, feeds)


def save(path, nodes, inputs, outputs, inits, elem=TensorProto.FLOAT):
    graph = helper.make_graph(nodes, 'g', [helper.make_tensor_value_info(n, elem, [1, 4]) for n in inputs],
                              [helper.make_tensor_value_info(n, elem, [1, 4]) for n in outputs], initializer=inits)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)]), str(path))


def test_one_log_two_adds_in_fp16(tmp_path):
    """Both zeros take the Log input's real type, also on the second rewrite of the same Log."""
    path = tmp_path / 'fp16.onnx'
    save(path, [helper.make_node('Log', ['r'], ['lr']),
                helper.make_node('Add', ['a', 'lr'], ['ya']),
                helper.make_node('Add', ['lr', 'b'], ['yb'])],
         ['r', 'a', 'b'], ['ya', 'yb'], [], elem=TensorProto.FLOAT16)
    rng = np.random.default_rng(0)
    feeds = {'r': rng.uniform(0.01, 0.99, (1, 4)).astype(np.float16),
             'a': rng.standard_normal((1, 4)).astype(np.float16), 'b': rng.standard_normal((1, 4)).astype(np.float16)}
    before = run(path, feeds)
    unfuse_inverse_sigmoid(path)
    assert fusable_inverse_sigmoid(path) == []
    onnx.checker.check_model(onnx.load(str(path)), full_check=True)
    for x, y in zip(before, run(path, feeds)):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize('untie_first', [True, False], ids=['untie_then_unfuse', 'unfuse_then_untie'])
def test_initializer_operand_stays_untied(tmp_path, untie_first):
    """Add(Log(r), B) with B an initializer: the new Mul must not give B a second consumer."""
    path = tmp_path / 'const.onnx'
    b = numpy_helper.from_array(np.arange(4, dtype=np.float32).reshape(1, 4), 'B')
    save(path, [helper.make_node('Log', ['r'], ['lr']), helper.make_node('Add', ['lr', 'B'], ['y'])],
         ['r'], ['y'], [b])
    feeds = {'r': np.random.default_rng(0).uniform(0.01, 0.99, (1, 4)).astype(np.float32)}
    before = run(path, feeds)
    fixes = [untie_shared_initializers, unfuse_inverse_sigmoid]
    for fix in fixes if untie_first else fixes[::-1]:
        fix(path)
    assert shared_initializers(path) == []
    assert fusable_inverse_sigmoid(path) == []
    onnx.checker.check_model(onnx.load(str(path)))
    for x, y in zip(before, run(path, feeds)):
        np.testing.assert_array_equal(x, y)
