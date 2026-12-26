import pytest
import torch

import metatensor.torch as mts
from metatensor.torch import Labels, TensorBlock, TensorMap


@pytest.mark.parametrize("script", [False, True])
@pytest.mark.parametrize("components", [[], [2], [3], [3, 2]])
@pytest.mark.parametrize("reduction", ["sum", "mean", "var", "std"])
def test_reduce_over_properties(reduction, components, script):
    """Check values and gradients of the reductions against autograd"""
    reduce_over_properties = getattr(mts, f"{reduction}_over_properties")
    if script:
        reduce_over_properties = torch.jit.script(reduce_over_properties)

    components_labels = [Labels.range(f"c_{i}", c) for i, c in enumerate(components)]
    properties = Labels(
        ["n", "m"], torch.tensor([[n, m] for n in range(3) for m in range(2)])
    )

    torch.manual_seed(0)
    x = torch.rand((4, *components, 6), dtype=torch.float64, requires_grad=True)
    scale = torch.rand((5, *components, 6), dtype=torch.float64)

    block = TensorBlock(
        values=x.detach() ** 3,
        samples=Labels.range("s", 4),
        components=components_labels,
        properties=properties,
    )
    # gradients with respect to a displacement of x along `scale`
    block.add_gradient(
        "g",
        TensorBlock(
            values=(3 * x.detach() ** 2).unsqueeze(1) * scale,
            samples=Labels.range("sample", 4),
            components=[Labels.range("direction", 5)] + components_labels,
            properties=properties,
        ),
    )
    reduced = reduce_over_properties(TensorMap(Labels.single(), [block]), "n").block()

    def reference(x):
        values = (x**3).reshape(4, *components, 3, 2)
        if reduction in ["var", "std"]:
            return getattr(torch, reduction)(values, dim=-2, correction=0)
        else:
            return getattr(torch, reduction)(values, dim=-2)

    assert reduced.properties.names == ["m"]
    torch.testing.assert_close(reduced.values, reference(x.detach()))

    gradients = reduced.gradient("g").values
    assert gradients.shape == (4, 5, *components, 2)
    for direction in range(5):
        _, expected = torch.autograd.functional.jvp(
            reference, x.detach(), scale[direction].expand_as(x)
        )
        torch.testing.assert_close(gradients[:, direction], expected)
