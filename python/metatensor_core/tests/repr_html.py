import collections
import html.parser

import numpy as np
import pytest

from metatensor import Labels, TensorBlock, TensorMap

from . import _tests_utils


class HTMLChecker(html.parser.HTMLParser):
    # tags that do not need to be closed
    VOID_TAGS = {"col", "hr", "br"}
    # allowed parents for some of the tags we generate
    PARENTS = {
        "thead": {"table"},
        "tbody": {"table"},
        "colgroup": {"table"},
        "col": {"colgroup"},
        "tr": {"thead", "tbody"},
        "th": {"tr"},
        "td": {"tr"},
        "summary": {"details"},
    }

    def __init__(self):
        super().__init__()
        self.stack = []
        self.counts = collections.Counter()

    def handle_starttag(self, tag, attrs):
        if tag in self.PARENTS:
            parent = self.stack[-1] if self.stack else None
            assert parent in self.PARENTS[tag], f"<{tag}> inside <{parent}>"

        self.counts[tag] += 1
        if tag not in self.VOID_TAGS:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert len(self.stack) != 0, f"unexpected </{tag}>"
        opened = self.stack.pop()
        assert opened == tag, f"</{tag}> closes <{opened}>"


def check_html(text):
    """
    Check that ``text`` is well-formed HTML (all tags are closed in the right order,
    and table elements are properly nested), and return a ``Counter`` with the number
    of times each tag was opened.
    """
    checker = HTMLChecker()
    checker.feed(text)
    checker.close()
    assert len(checker.stack) == 0, f"unclosed tags: {checker.stack}"
    return checker.counts


def create_block(n_samples=3, n_properties=2, components=()):
    shape = (n_samples, *[len(c) for c in components], n_properties)
    return TensorBlock(
        values=np.zeros(shape),
        samples=Labels.range("s", n_samples),
        components=list(components),
        properties=Labels.range("p", n_properties),
    )


@pytest.mark.parametrize(
    "n_entries, n_rows, expected, not_expected",
    [
        # everything is visible
        (3, 1 + 3, [], ["<details>", " more"]),
        # some entries are hidden in a <details>
        (10, 1 + 10, ["Show 3 more entries"], ["... and"]),
        # some entries are hidden in a <details>, and some are not rendered at all
        (250, 1 + 200 + 1, ["Show 243 more entries", "... and 50 more"], []),
    ],
)
@pytest.mark.parametrize("array_backend", ["numpy", "torch"])
def test_labels(n_entries, n_rows, expected, not_expected, array_backend):
    values = np.arange(2 * n_entries).reshape(n_entries, 2)
    labels = Labels(["first", "second"], values).to(array_backend=array_backend)

    html = labels._repr_html_()
    counts = check_html(html)

    assert html.startswith("<div><strong>metatensor.Labels</strong></div>")
    assert ">first</th>" in html
    assert ">second</th>" in html
    assert counts["th"] == 2
    assert counts["tr"] == n_rows

    for text in expected:
        assert text in html

    for text in not_expected:
        assert text not in html


@pytest.mark.parametrize("array_backend", ["numpy", "torch"])
def test_labels_entry(array_backend):
    values = np.arange(20).reshape(10, 2)
    labels = Labels(["first", "second"], values).to(array_backend=array_backend)

    html = labels[3]._repr_html_()
    counts = check_html(html)

    assert html.startswith("<div><strong>metatensor.LabelsEntry</strong></div>")
    assert counts["tr"] == 1 + 1
    assert "<td style='text-align: center;'>6</td>" in html
    assert "<td style='text-align: center;'>7</td>" in html


def test_block():
    html = create_block()._repr_html_()
    check_html(html)

    assert html.startswith(
        "<div><strong>metatensor.TensorBlock</strong> with shape (3, 2)</div>"
    )
    assert "<strong>samples:</strong>" in html
    assert "<strong>properties:</strong>" in html
    assert "<strong>components:</strong>" not in html
    assert "<strong>gradients:</strong>" not in html


def test_block_labels():
    # labels are displayed horizontally, with one row per dimension
    html = create_block(n_samples=3, n_properties=2)._repr_html_()
    counts = check_html(html)
    assert counts["tr"] == 2
    assert counts["td"] == 3 + 2

    # some entries are hidden, and the full vertical table is in a <details>
    html = create_block(n_samples=25)._repr_html_()
    counts = check_html(html)
    assert "Show all 25 entries (vertical)" in html
    assert html.count("<td style='text-align: center;'>...</td>") == 1
    # samples: 1 horizontal row with 20 entries + "...", then the vertical table
    # with a header row and 25 entries; properties: 1 row with 2 entries
    assert counts["tr"] == 1 + (1 + 25) + 1
    assert counts["td"] == 21 + 25 + 2

    # empty labels
    html = create_block(n_samples=0)._repr_html_()
    check_html(html)
    assert html.count("(empty)") == 1

    block = TensorBlock(
        values=np.zeros((0, 2)),
        samples=Labels([], np.empty((0, 0), dtype=np.int32)),
        components=[],
        properties=Labels.range("p", 2),
    )
    html = block._repr_html_()
    check_html(html)
    assert html.count("(empty)") == 1


@pytest.mark.parametrize("array_backend", ["numpy", "torch"])
def test_block_components_gradients(array_backend):
    components = [Labels.range("c_1", 4), Labels.range("c_2", 3)]
    block = create_block(components=components)

    gradient = TensorBlock(
        values=np.zeros((6, 4, 3, 2)),
        samples=Labels(["sample", "g"], np.array([[i % 3, i] for i in range(6)])),
        components=components,
        properties=block.properties,
    )
    nested = TensorBlock(
        values=np.zeros((5, 4, 3, 2)),
        samples=Labels(["sample", "h"], np.array([[i, i] for i in range(5)])),
        components=components,
        properties=block.properties,
    )
    gradient.add_gradient("h", nested)
    block.add_gradient("g", gradient)
    block = block.to(array_backend=array_backend)

    html = block._repr_html_()
    check_html(html)

    assert html.startswith(
        "<div><strong>metatensor.TensorBlock</strong> with shape (3, 4, 3, 2)</div>"
    )
    assert "<strong>components:</strong>" in html
    assert ">c_1</th>" in html
    assert ">c_2</th>" in html
    assert html.count("<strong>gradients:</strong>") == 2
    assert html.count("<strong>metatensor.TensorBlock</strong>") == 1 + 2
    assert "with shape (6, 4, 3, 2)" in html
    assert "with shape (5, 4, 3, 2)" in html

    html = block.gradient("g")._repr_html_()
    check_html(html)
    assert html.startswith(
        "<div><strong>metatensor.TensorBlock</strong> gradient for 'g', "
        "with shape (6, 4, 3, 2)</div>"
    )


@pytest.mark.parametrize(
    "n_blocks, n_rendered, expected, not_expected",
    [
        # everything is visible
        (1, 1, ["with 1 block</div>"], ["<details><summary>Show", " more</"]),
        (3, 3, ["with 3 blocks</div>"], ["<details><summary>Show", " more</"]),
        # some blocks are hidden in a <details>
        (10, 10, ["Show 3 more entries"], ["... and"]),
        # some blocks are hidden in a <details>, and some are not rendered at all
        (30, 20, ["Show 23 more entries", "... and 10 more"], []),
    ],
)
@pytest.mark.parametrize("array_backend", ["numpy", "torch"])
def test_tensor(n_blocks, n_rendered, expected, not_expected, array_backend):
    keys = Labels(["key_1", "key_2"], np.array([[i, 2 * i] for i in range(n_blocks)]))
    tensor = TensorMap(keys, [create_block() for _ in range(n_blocks)])
    tensor = tensor.to(array_backend=array_backend)

    html = tensor._repr_html_()
    check_html(html)

    assert html.startswith("<div><strong>metatensor.TensorMap</strong> with ")
    assert "<strong>keys:</strong> [key_1, key_2]" in html
    assert html.count("<strong>metatensor.TensorBlock</strong>") == n_rendered

    for text in expected:
        assert text in html

    for text in not_expected:
        assert text not in html


def test_empty_tensor():
    tensor = TensorMap(Labels([], np.empty((0, 0), dtype=np.int32)), [])

    html = tensor._repr_html_()
    check_html(html)

    assert html.startswith(
        "<div><strong>metatensor.TensorMap</strong> with 0 blocks</div>"
    )
    assert "<strong>keys:</strong> []" in html
    assert "<strong>metatensor.TensorBlock</strong>" not in html


def test_tensor_gradients():
    tensor = _tests_utils.tensor()

    html = tensor._repr_html_()
    check_html(html)

    assert html.startswith(
        "<div><strong>metatensor.TensorMap</strong> with 4 blocks</div>"
    )
    # 4 blocks, each with one gradient
    assert html.count("<strong>gradients:</strong>") == 4
    assert html.count("<strong>metatensor.TensorBlock</strong>") == 4 + 4
