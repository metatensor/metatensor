import os

import numpy as np

import metatensor as mts
from metatensor import Labels, TensorBlock


DATA_ROOT = os.path.join(os.path.dirname(__file__), "data")


def test_std_samples_block():
    tensor_se = mts.load(os.path.join(DATA_ROOT, "qm7-spherical-expansion.mts"))
    tensor_ps = mts.load(os.path.join(DATA_ROOT, "qm7-power-spectrum.mts"))
    tensor_se = mts.remove_gradients(tensor_se)

    bl1 = tensor_ps[0]

    # check both passing a list and a single string for sample_names
    reduce_bl_ps = mts.std_over_samples_block(bl1, sample_names=["atom"])

    assert np.allclose(
        np.std(bl1.values[:4], axis=0),
        reduce_bl_ps.values[0],
        rtol=1e-13,
    )

    assert np.allclose(
        np.std(bl1.values[4:10], axis=0),
        reduce_bl_ps.values[1],
        rtol=1e-13,
    )
    assert np.allclose(
        np.std(bl1.values[22:26], axis=0),
        reduce_bl_ps.values[5],
        rtol=1e-13,
    )
    assert np.allclose(
        np.std(bl1.values[38:46], axis=0),
        reduce_bl_ps.values[8],
        rtol=1e-13,
    )
    assert np.allclose(
        np.std(bl1.values[46:], axis=0),
        reduce_bl_ps.values[9],
        rtol=1e-13,
    )

    # Test the gradients
    gr1 = tensor_ps[0].gradient("positions")

    XdX = get_XdX(block=tensor_ps[0], gradient=gr1, der_index=[0, 4, 8, 12])
    assert np.allclose(
        (
            np.mean(XdX, axis=0)
            - np.mean(bl1.values[:4], axis=0)
            * np.mean(gr1.values[[0, 4, 8, 12]], axis=0)
        )
        / np.std(bl1.values[:4], axis=0),
        reduce_bl_ps.gradient("positions").values[0],
        rtol=1e-13,
    )

    XdX = get_XdX(block=tensor_ps[0], gradient=gr1, der_index=[2, 6, 10, 14])
    assert np.allclose(
        (
            np.mean(XdX, axis=0)
            - np.mean(bl1.values[:4], axis=0)
            * np.mean(gr1.values[[2, 6, 10, 14]], axis=0)
        )
        / np.std(bl1.values[:4], axis=0),
        reduce_bl_ps.gradient("positions").values[2],
    )

    XdX = get_XdX(block=tensor_ps[0], gradient=gr1, der_index=[3, 7, 11, 15])
    assert np.allclose(
        (
            np.mean(XdX, axis=0)
            - np.mean(bl1.values[:4], axis=0)
            * np.mean(gr1.values[[3, 7, 11, 15]], axis=0)
        )
        / np.std(bl1.values[:4], axis=0),
        reduce_bl_ps.gradient("positions").values[3],
    )

    XdX = get_XdX(block=tensor_ps[0], gradient=gr1, der_index=[96, 99, 102])
    idx = [
        i
        for i in range(len(bl1.samples))
        if bl1.samples[i][0] == bl1.samples[gr1.samples[96][0]][0]
    ]

    # only 3 of the 8 atoms in this system have a non-zero gradient
    assert len(idx) == 8
    assert np.allclose(
        (
            np.sum(XdX, axis=0) / len(idx)
            - np.mean(bl1.values[idx], axis=0)
            * np.sum(gr1.values[[96, 99, 102]], axis=0)
            / len(idx)
        )
        / np.std(bl1.values[idx], axis=0),
        reduce_bl_ps.gradient("positions").values[40],
        rtol=1e-13,
    )

    # The TensorBlock with key=(8,8,8) has nothing to be averaged over
    values = mts.std_over_samples_block(
        tensor_ps.block(center_type=8, neighbor_1_type=8, neighbor_2_type=8),
        sample_names="atom",
    ).values
    assert np.allclose(
        np.zeros(values.shape),
        values,
    )

    for _ii, bl2 in enumerate([tensor_se[0], tensor_se[1], tensor_se[2], tensor_se[3]]):
        reduced_block = mts.std_over_samples_block(bl2, sample_names="atom")
        assert np.allclose(
            np.std(bl2.values[:4], axis=0),
            reduced_block.values[0],
            rtol=1e-13,
        )
        assert np.allclose(
            np.std(bl2.values[26:32], axis=0),
            reduced_block.values[6],
            rtol=1e-13,
        )
        assert np.allclose(
            np.std(bl2.values[32:38], axis=0),
            reduced_block.values[7],
            rtol=1e-13,
        )
        assert np.allclose(
            np.std(bl2.values[46:], axis=0),
            reduced_block.values[9],
            rtol=1e-13,
        )


def test_std_properties_block():
    tensor_se = mts.load(os.path.join(DATA_ROOT, "qm7-spherical-expansion.mts"))
    tensor_ps = mts.load(os.path.join(DATA_ROOT, "qm7-power-spectrum.mts"))
    tensor_se = mts.remove_gradients(tensor_se)

    bl1 = tensor_ps[0]

    reduce_bl_ps = mts.std_over_properties_block(bl1, property_names=["l"])

    assert np.allclose(
        np.std(bl1.values[..., ::16], axis=-1),
        reduce_bl_ps.values[..., 0],
        rtol=1e-13,
    )

    assert np.allclose(
        np.std(bl1.values[..., 1::16], axis=-1),
        reduce_bl_ps.values[..., 1],
        rtol=1e-13,
    )
    assert np.allclose(
        np.std(bl1.values[..., 5::16], axis=-1),
        reduce_bl_ps.values[..., 5],
        rtol=1e-13,
    )
    assert np.allclose(
        np.std(bl1.values[..., 8::16], axis=-1),
        reduce_bl_ps.values[..., 8],
        rtol=1e-13,
    )
    assert np.allclose(
        np.std(bl1.values[..., 15::16], axis=-1),
        reduce_bl_ps.values[..., 15],
        rtol=1e-13,
    )

    # Test the gradients
    gr1 = bl1.gradient("positions")
    sample_idx = gr1.samples["sample"]
    other_dims = len(gr1.values.shape) - 2
    assert np.allclose(
        (
            (
                gr1.values[..., ::16]
                * bl1.values[:, ::16][sample_idx].reshape(
                    (len(sample_idx),) + (1,) * other_dims + (-1,)
                )
            ).mean(axis=-1)
            - gr1.values[..., ::16].mean(axis=-1)
            * bl1.values[:, ::16].mean(axis=-1)[sample_idx][:, None]
        )
        / bl1.values[:, ::16].std(axis=-1)[sample_idx][:, None],
        reduce_bl_ps.gradient("positions").values[..., 0],
    )

    assert np.allclose(
        (
            (
                gr1.values[..., 1::16]
                * bl1.values[:, 1::16][sample_idx].reshape(
                    (len(sample_idx),) + (1,) * other_dims + (-1,)
                )
            ).mean(axis=-1)
            - gr1.values[..., 1::16].mean(axis=-1)
            * bl1.values[:, 1::16].mean(axis=-1)[sample_idx][:, None]
        )
        / bl1.values[:, 1::16].std(axis=-1)[sample_idx][:, None],
        reduce_bl_ps.gradient("positions").values[..., 1],
    )
    assert np.allclose(
        (
            (
                gr1.values[..., 5::16]
                * bl1.values[:, 5::16][sample_idx].reshape(
                    (len(sample_idx),) + (1,) * other_dims + (-1,)
                )
            ).mean(axis=-1)
            - gr1.values[..., 5::16].mean(axis=-1)
            * bl1.values[:, 5::16].mean(axis=-1)[sample_idx][:, None]
        )
        / bl1.values[:, 5::16].std(axis=-1)[sample_idx][:, None],
        reduce_bl_ps.gradient("positions").values[..., 5],
    )

    assert np.allclose(
        (
            (
                gr1.values[..., 15::16]
                * bl1.values[:, 15::16][sample_idx].reshape(
                    (len(sample_idx),) + (1,) * other_dims + (-1,)
                )
            ).mean(axis=-1)
            - gr1.values[..., 15::16].mean(axis=-1)
            * bl1.values[:, 15::16].mean(axis=-1)[sample_idx][:, None]
        )
        / bl1.values[:, 15::16].std(axis=-1)[sample_idx][:, None],
        reduce_bl_ps.gradient("positions").values[..., 15],
    )

    for _, bl2 in enumerate([tensor_se[0], tensor_se[1], tensor_se[2], tensor_se[3]]):
        reduce_bl_se = mts.std_over_properties_block(bl2, property_names="n")
        assert np.allclose(
            np.std(bl2.values, axis=-1, keepdims=True),
            reduce_bl_se.values,
            rtol=1e-13,
        )


def test_reduction_block_two_samples():
    block = TensorBlock(
        values=np.array(
            [
                [1, 2, 4],
                [3, 5, 6],
                [-1.3, 26.7, 4.54],
                [3.5, 5.3, 6.87],
                [6.1, 35.2, 44.5],
                [7.3, -7.65, 6.45],
                [11, 276.0, 4.09],
                [33, 55.5, -5.6],
            ]
        ),
        samples=Labels(
            ["s_1", "s_2", "s_3"],
            np.array(
                [
                    [0, 0, 0],
                    [0, 0, 1],
                    [0, 0, 2],
                    [0, 1, 1],
                    [0, 1, 0],
                    [2, 1, 1],
                    [1, 1, 1],
                    [1, 0, 0],
                ],
            ),
        ),
        components=[],
        properties=Labels(["p"], np.array([[0], [1], [5]])),
    )

    reduce_block_12 = mts.std_over_samples_block(block, sample_names=["s_3"])
    reduce_block_23 = mts.std_over_samples_block(block, sample_names="s_1")
    reduce_block_2 = mts.std_over_samples_block(block, sample_names=["s_1", "s_3"])

    assert np.allclose(
        np.std(block.values[:3], axis=0),
        reduce_block_12.values[0],
        rtol=1e-13,
    )
    assert np.allclose(
        np.std(block.values[3:5], axis=0),
        reduce_block_12.values[1],
        rtol=1e-13,
    )
    assert np.all(np.array([0.0]) == reduce_block_12.values[4])
    assert np.all(np.array([0.0]) == reduce_block_12.values[3])
    assert np.all(np.array([0.0]) == reduce_block_12.values[2])

    assert np.all(np.std(block.values[[0, 7]], axis=0) == reduce_block_23.values[0])
    assert np.allclose(
        np.std(block.values[[3, 5, 6]], axis=0),
        reduce_block_23.values[4],
        rtol=1e-13,
    )

    assert np.all(np.array([0.0]) == reduce_block_23.values[1])
    assert np.all(np.array([0.0]) == reduce_block_23.values[2])
    assert np.all(np.array([0.0]) == reduce_block_23.values[3])

    assert np.allclose(
        np.std(block.values[[0, 1, 2, 7]], axis=0),
        reduce_block_2.values[0],
        rtol=1e-13,
    )
    assert np.all(np.std(block.values[3:7], axis=0) == reduce_block_2.values[1])

    # check metadata
    assert reduce_block_12.properties == block.properties
    assert reduce_block_23.properties == block.properties
    assert reduce_block_2.properties == block.properties

    samples_12 = Labels(
        names=["s_1", "s_2"],
        values=np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 1]]),
    )
    samples_23 = Labels(
        names=["s_2", "s_3"],
        values=np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]]),
    )
    samples_2 = Labels(
        names=["s_2"],
        values=np.array([[0], [1]]),
    )
    assert reduce_block_12.samples == samples_12
    assert reduce_block_23.samples == samples_23
    assert reduce_block_2.samples == samples_2


def test_reduction_block_two_properties():
    block_1 = TensorBlock(
        values=np.array(
            [
                [1.0, 3.0, -1.3, 3.5, 6.1, 7.3, 11.0, 33.0],
                [2.0, 5.0, 26.7, 5.3, 35.2, -7.65, 276.0, 55.5],
                [4.0, 6.0, 4.54, 6.87, 44.5, 6.45, 4.09, -5.6],
            ]
        ),
        samples=Labels(["s"], np.array([[0], [1], [5]])),
        components=[],
        properties=Labels(
            ["p_1", "p_2", "p_3"],
            np.array(
                [
                    [0, 0, 0],
                    [0, 0, 1],
                    [0, 0, 2],
                    [0, 1, 1],
                    [0, 1, 0],
                    [2, 1, 1],
                    [1, 1, 1],
                    [1, 0, 0],
                ],
            ),
        ),
    )

    reduce_bl_12 = mts.std_over_properties_block(block_1, property_names=["p_3"])
    reduce_bl_23 = mts.std_over_properties_block(block_1, property_names="p_1")
    reduce_bl_2 = mts.std_over_properties_block(block_1, property_names=["p_1", "p_3"])

    assert np.allclose(
        np.std(block_1.values[..., :3], axis=-1),
        reduce_bl_12.values[..., 0],
        rtol=1e-13,
    )
    assert np.allclose(
        np.std(block_1.values[..., 3:5], axis=-1),
        reduce_bl_12.values[..., 1],
        rtol=1e-13,
    )
    assert np.all(np.array([0.0]) == reduce_bl_12.values[..., 4])
    assert np.all(np.array([0.0]) == reduce_bl_12.values[..., 3])
    assert np.all(np.array([0.0]) == reduce_bl_12.values[..., 2])

    assert np.all(
        np.std(block_1.values[..., [0, 7]], axis=-1) == reduce_bl_23.values[..., 0]
    )
    assert np.allclose(
        np.std(block_1.values[..., [3, 5, 6]], axis=-1),
        reduce_bl_23.values[..., 4],
        rtol=1e-13,
    )

    assert np.all(np.array([0.0]) == reduce_bl_23.values[..., 1])
    assert np.all(np.array([0.0]) == reduce_bl_23.values[..., 2])
    assert np.all(np.array([0.0]) == reduce_bl_23.values[..., 3])

    assert np.allclose(
        np.std(block_1.values[..., [0, 1, 2, 7]], axis=-1),
        reduce_bl_2.values[..., 0],
        rtol=1e-13,
    )
    assert np.all(
        np.std(block_1.values[..., 3:7], axis=-1) == reduce_bl_2.values[..., 1]
    )

    # check metadata
    assert reduce_bl_12.samples == block_1.samples
    assert reduce_bl_23.samples == block_1.samples
    assert reduce_bl_2.samples == block_1.samples

    properties_12 = Labels(
        names=["p_1", "p_2"],
        values=np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 1]]),
    )
    properties_23 = Labels(
        names=["p_2", "p_3"],
        values=np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]]),
    )
    properties_2 = Labels(
        names=["p_2"],
        values=np.array([[0], [1]]),
    )
    assert reduce_bl_12.properties == properties_12
    assert reduce_bl_23.properties == properties_23
    assert reduce_bl_2.properties == properties_2


def get_XdX(block, gradient, der_index):
    XdX = []
    for ig in der_index:
        idx = gradient.samples[ig][0]
        XdX.append(block.values[idx] * gradient.values[ig])
    return np.stack(XdX)


def test_issue_902():
    block_f64 = mts.block_from_array(
        np.array(
            [[-0.27714047], [-0.27715549], [-0.27721998], [-0.27707845]],
            dtype=np.float64,
        )
    )
    reduced = mts.std_over_samples_block(
        block_f64, sample_names=block_f64.samples.names
    )
    assert not np.isnan(reduced.values)

    block_f32 = block_f64.to(dtype=np.float32)
    reduced = mts.std_over_samples_block(
        block_f32, sample_names=block_f32.samples.names
    )
    assert not np.isnan(reduced.values)
