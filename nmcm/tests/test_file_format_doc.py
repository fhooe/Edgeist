"""The exporter's layout tables against the tables of ``doc/file_format.md``.

``doc/file_format.md`` is the binding description of the model format. This
test reads its Markdown tables (field tables of the model header and of every
layer header type, the enumerations, the layer ids and the header sizes) and
compares them, entry by entry, with ``nmcm_common.nmcf.layout`` and
``nmcm_common.ir.ops``. A change on either side shows up here.
"""

import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support  # noqa: E402
from nmcm_common.ir import ACTIVATION_IDS, ENCODING_IDS, KIND_IDS  # noqa: E402
from nmcm_common.ir.ops import ENCODING_BYTES, RUNTIME_ENCODINGS  # noqa: E402
from nmcm_common.nmcf import (  # noqa: E402
    MAX_LAYERS,
    PARAM_OFFSETS,
    PARTITION_DESCRIPTOR,
    TENSOR_QUANT,
    field_offsets,
    kinds_in_layout,
    layer_header_fields,
    layer_prefix_fields,
    model_header_fields,
    struct_size,
)

DOCUMENT = os.path.join(support.REPO_DIR, "doc", "file_format.md")
TYPES = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t", "i16": "int16_t", "f32": "float32_t"}


def table_rows(lines: list[str], start: int) -> list[list[str]]:
    """Cells of the first Markdown table at or behind line ``start`` (without the two header lines)."""
    while start < len(lines) and not lines[start].startswith("|"):
        start += 1
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def flatten(fields) -> list[tuple[int, int, str, str]]:
    """``(offset, size, type, name)`` per value, arrays as ``name[k]`` like the document writes them."""
    offsets = field_offsets(fields)
    result = []
    for item in fields:
        if item.count == 1:
            result.append((offsets[item.name], item.size, item.ctype, item.name))
            continue
        step = item.size // item.count
        for k in range(item.count):
            result.append((offsets[item.name] + k * step, step, item.ctype, f"{item.name}[{k}]"))
    return result


@unittest.skipUnless(os.path.isfile(DOCUMENT), "doc/file_format.md is not part of this checkout")
class FileFormatDocumentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(DOCUMENT, encoding="utf-8") as handle:
            cls.lines = handle.read().splitlines()
        # "### 6.1 Linear (69 bytes) — id 1" -> title "Linear", 69 bytes, line number
        cls.sections = {}
        for number, line in enumerate(cls.lines):
            match = re.match(r"^### \d+\.\d+ (.+?) \((\d+) bytes\)", line)
            if match:
                cls.sections[match.group(1)] = (int(match.group(2)), number)

    def line_of(self, text: str) -> int:
        return next(number for number, line in enumerate(self.lines) if line.startswith(text))

    def documented(self, title: str) -> tuple[int, list[tuple[int, int, str, str]]]:
        """Size and ``(offset, size, type, name)`` rows of the field table of a section."""
        size, start = self.sections[title]
        rows = []
        for offset, width, ctype, name, _meaning in table_rows(self.lines, start):
            name = name.strip("`")
            array = re.match(r"^(\w+)\[(\d+)\]$", ctype)
            if array:  # "u8[8]": one row for the whole array
                step = int(width) // int(array.group(2))
                for k in range(int(array.group(2))):
                    rows.append((int(offset) + k * step, step, TYPES[array.group(1)], f"{name}[{k}]"))
            else:
                rows.append((int(offset), int(width), TYPES[ctype], name))
        return size, rows

    def assert_same_table(self, title: str, fields) -> None:
        size, rows = self.documented(title)
        self.assertEqual(flatten(fields), rows, title)
        self.assertEqual(struct_size(fields), size, title)
        self.assertEqual(rows[-1][0] + rows[-1][1], size, f"{title}: the documented table has no gaps at its end")
        for (offset, width, _, _), (following, _, _, _) in zip(rows, rows[1:]):
            self.assertEqual(offset + width, following, f"{title}: the documented table is packed")

    def layer_ids(self) -> list[tuple[int, str, str, int, tuple[int, ...]]]:
        """``(id, layer, header type, header bytes, layouts)`` of the layer id table."""
        result = []
        for number, layer, header, size, layouts in table_rows(self.lines, self.line_of("Layer ids:")):
            name = re.match(r"^`(\w+)`", layer).group(1)
            result.append((int(number), name, header, int(size), tuple(int(v) for v in layouts.split(","))))
        return result

    def test_document_has_the_expected_sections(self):
        self.assertEqual(
            sorted(self.sections),
            sorted(
                [
                    "Model header",
                    "Partition descriptor",
                    "Layer prefix",
                    "Quantisation trailer `TensorQuant`",
                    "Parameter offsets `ParamOffsets`",
                    "Linear",
                    "Conv2d",
                    "MaxPool2d",
                    "Unary",
                    "BatchNorm1d",
                    "BatchNorm2d",
                    "AdaptiveAvgPool1d",
                    "AdaptiveAvgPool2d",
                    "Dropout",
                    "Binary",
                    "Recurrent",
                ]
            ),
        )

    def test_model_header_and_shared_parts(self):
        self.assert_same_table("Model header", model_header_fields(3))
        self.assert_same_table("Partition descriptor", PARTITION_DESCRIPTOR)
        self.assert_same_table("Layer prefix", layer_prefix_fields(3))
        self.assert_same_table("Quantisation trailer `TensorQuant`", TENSOR_QUANT)
        self.assert_same_table("Parameter offsets `ParamOffsets`", PARAM_OFFSETS)

    def test_every_layer_header(self):
        ids = self.layer_ids()
        self.assertEqual(len(ids), 20)
        for number, name, header, size, _layouts in ids:
            with self.subTest(layer=name):
                fields = layer_header_fields(name, 3)
                self.assert_same_table(header, fields)
                self.assertEqual(struct_size(fields), size)
                self.assertEqual(KIND_IDS[name], number)
        self.assertEqual(sorted(name for _, name, _, _, _ in ids), sorted(KIND_IDS))
        # The sections in front of the layer headers: model header, partition descriptor, layer prefix, trailer, offsets.
        self.assertEqual({header for _, _, header, _, _ in ids}, set(self.sections) - set(list(self.sections)[:5]))

    def test_layouts_of_the_layers(self):
        for _number, name, _header, _size, layouts in self.layer_ids():
            self.assertEqual(tuple(layout for layout in (2, 3) if name in kinds_in_layout(layout)), layouts, name)

    def test_sizes_at_a_glance(self):
        rows = {name.strip("`"): (three, two) for name, three, two in table_rows(self.lines, self.line_of("## 7."))}
        shared = {
            "Model header": model_header_fields,
            "Partition descriptor": lambda layout: PARTITION_DESCRIPTOR,
            "Layer prefix": layer_prefix_fields,
            "TensorQuant": lambda layout: TENSOR_QUANT,
            "ParamOffsets": lambda layout: PARAM_OFFSETS,
        }
        kind_of_header = {header: name for _, name, header, _, _ in reversed(self.layer_ids())}
        self.assertEqual(sorted(rows), sorted(list(shared) + list(kind_of_header)))
        for name, (three, two) in rows.items():
            for layout, documented in ((3, three), (2, two)):
                if not documented.isdigit():  # "–": does not exist in layout 2
                    self.assertTrue(name in ("TensorQuant", "Partition descriptor") or kind_of_header[name] not in kinds_in_layout(2), name)
                    continue
                if name in shared:
                    fields = shared[name](layout)
                else:
                    fields = layer_header_fields(kind_of_header[name], layout)
                self.assertEqual(struct_size(fields), int(documented), (name, layout))

    def test_data_encodings(self):
        rows = table_rows(self.lines, self.line_of("`DataEncodingId`"))
        self.assertEqual(len(rows), len(ENCODING_IDS))
        for value, encoding, size, accepted in rows:
            name = encoding.split()[0]
            self.assertEqual(ENCODING_IDS[name], int(value))
            self.assertEqual(ENCODING_BYTES[name], int(size))
            self.assertEqual(name in RUNTIME_ENCODINGS, accepted == "yes", name)

    def test_activation_kinds(self):
        start = self.line_of("`ActivationKind`")
        text = " ".join(self.lines[start : start + 3])
        pairs = {name: int(value) for value, name in re.findall(r"(\d) `(\w+)`", text)}
        self.assertEqual(pairs, ACTIVATION_IDS)

    def test_limits(self):
        text = "\n".join(self.lines)
        self.assertIn(f"number of layers, 1 to {MAX_LAYERS[3]}", text)
        self.assertIn(f"at most {MAX_LAYERS[2]} layers", text)
        self.assertIn("Writers write `03.00.00`", text)


if __name__ == "__main__":
    unittest.main()
