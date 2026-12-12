"""Print operators and input/output tensors of a .tflite model."""
import sys
from collections import Counter

import tflite

TENSOR_TYPES = {v: k for k, v in vars(tflite.TensorType).items() if not k.startswith("_")}
OP_NAMES = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith("_")}


def describe_tensor(graph, index):
    t = graph.Tensors(index)
    return t.Name().decode(), TENSOR_TYPES[t.Type()], list(t.ShapeAsNumpy())


def main(path):
    model = tflite.Model.GetRootAsModel(open(path, "rb").read(), 0)
    graph = model.Subgraphs(0)

    ops = []
    for i in range(graph.OperatorsLength()):
        code = model.OperatorCodes(graph.Operators(i).OpcodeIndex())
        builtin = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
        ops.append(OP_NAMES.get(builtin, builtin))

    print("subgraphs:", model.SubgraphsLength())
    print("operators:", len(ops), dict(Counter(ops)))
    for i in range(graph.InputsLength()):
        print("input :", describe_tensor(graph, graph.Inputs(i)))
    for i in range(graph.OutputsLength()):
        print("output:", describe_tensor(graph, graph.Outputs(i)))


if __name__ == "__main__":
    main(sys.argv[1])