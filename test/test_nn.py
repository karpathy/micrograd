from micrograd.engine import Value
from micrograd.nn import Layer


def test_layer_shares_iterator_inputs_across_neurons():
    layer = Layer(2, 2, nonlin=False)
    for neuron in layer.neurons:
        neuron.w = [Value(1.0), Value(2.0)]

    x = [Value(3.0), Value(4.0)]
    inputs = iter(x + [42])
    a, b = layer(inputs)
    assert next(inputs) == 42
    assert a.data == b.data == 11.0

    (a + b).backward()
    assert [v.grad for v in x] == [2.0, 4.0]
