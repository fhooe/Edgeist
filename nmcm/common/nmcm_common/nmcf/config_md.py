"""The layout tables in the syntax of ``nmcm/parser/config.md``.

``config.md`` used to drive the previous exporter. The C++ runtime reads fixed
structures, so the layout is not configurable any more: the tables in
:mod:`nmcm_common.nmcf.layout` are authoritative. The file is kept as the
readable description of the layout. A configuration passed to the parser
selects the format version (and with it the layout) and is checked against the
tables, so a file that describes something the runtime cannot read is rejected
instead of producing an unreadable model.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from nmcm_common.nmcf.layout import (
    DEFAULT_VERSION,
    PARAM_OFFSETS,
    Field,
    FormatError,
    check_layout,
    kinds_in_layout,
    layer_header_fields,
    layout_from_version,
    model_header_fields,
)

_OFFSET_NAMES = [item.name for item in PARAM_OFFSETS]


def layout_config(layout: int, version: str | None = None, layer_count: int | None = None) -> "OrderedDict[str, Any]":
    """The layout as the dictionary :class:`~nmcm_common.utils.config_parser.ConfigParser` returns.

    Every section maps a field name to ``(amount, datatype)``. ``amount`` 0
    marks the variable-length predecessor table. ``layer_count`` sets the length
    of the layer offset table (1 if not given).
    """
    check_layout(layout)
    config: "OrderedDict[str, Any]" = OrderedDict()
    config["Config-Info"] = OrderedDict(
        [
            ("version", (1, version or DEFAULT_VERSION[layout])),
            ("id", (1, "uint8_t")),
            ("Offset_Table", (1, "uint32_t")),
        ]
    )
    config["Offset_Table"] = OrderedDict((item.name, (item.count, item.ctype)) for item in PARAM_OFFSETS)
    header = OrderedDict((item.name, (item.count, item.ctype)) for item in model_header_fields(layout))
    header["layerOffsetTable"] = (1 if layer_count is None else int(layer_count), "uint32_t")
    config["Header"] = header
    for kind in kinds_in_layout(layout):
        section = OrderedDict((item.name, (item.count, item.ctype)) for item in layer_header_fields(kind, layout))
        section["predecessors"] = (0, "uint16_t")
        config[kind] = section
    return config


def _line(number: int, item: Field) -> str:
    amount = f"{item.count} * " if item.count != 1 else ""
    return f"{number}. {item.name}: {amount}{item.ctype}"


def render_config_md(layout: int) -> str:
    """Text of the ``config.md`` that describes ``layout``."""
    check_layout(layout)
    lines = [
        "## Layout description of the NMCF model format, layout " + str(layout),
        "## GENERATED from nmcm_common.nmcf.layout (render_config_md); the tables there are authoritative.",
        "## The C++ runtime reads fixed structures: this file documents them and is checked against the",
        "## tables when it is passed to the parser with --config. Only the version can be chosen freely,",
        "## and its major number selects the layout (00 to 02: layout 2, 03: layout 3).",
        "##",
        "## Syntax: '# Name' starts a section, '##' lines are comments.",
        "## One line per field: Idx. Name: Amount * Datatype (Amount is optional, default 1;",
        "## 0 marks an array of variable length). All structures are packed, little endian.",
        "",
        "# Config-Info",
        f"- version: {DEFAULT_VERSION[layout]}",
        "## Type of the id in front of every layer header",
        "- id: uint8_t",
        "## Type of one entry of every offset table",
        "- Offset_Table: uint32_t",
        "",
        "# Offset_Table",
        "## Offsets of the parameter blocks of a layer (used below as datatype Offset_Table_t).",
        "## Trainable offsets address the trainable image, all others the layer blob.",
    ]
    lines += [f"{number}. {item.name}: Offset_Table" for number, item in enumerate(PARAM_OFFSETS, 1)]
    lines += ["", "# Header"]
    header = model_header_fields(layout)
    lines += [_line(number, item) for number, item in enumerate(header, 1)]
    lines.append(f"{len(header) + 1}. layerOffsetTable: Anzahl_Schichten * uint32_t")
    for kind in kinds_in_layout(layout):
        lines += ["", f"# {kind}"]
        number = 2  # the id is field 1 of every layer
        fields = [item for item in layer_header_fields(kind, layout) if item.name != "id"]
        position = 0
        while position < len(fields):
            item = fields[position]
            if item.name == _OFFSET_NAMES[0]:
                lines.append(f"{number}. Offset_Table: Offset_Table_t")
                position += len(_OFFSET_NAMES)
            else:
                lines.append(_line(number, item))
                position += 1
            number += 1
        lines.append(f"{number}. predecessors: 0 * uint16_t")
    return "\n".join(lines) + "\n"


def config_layout(config: dict[str, Any]) -> tuple[int, str]:
    """Layout and version a parsed ``config.md`` selects."""
    try:
        version = str(config["Config-Info"]["version"][1])
    except (KeyError, IndexError, TypeError):
        raise FormatError("the configuration has no 'version' entry in its 'Config-Info' section") from None
    return layout_from_version(version), version


def verify_config(config: dict[str, Any], layout: int) -> None:
    """Raises :class:`FormatError` if a parsed ``config.md`` differs from the tables of ``layout``.

    Sections the file does not contain are not checked; a section or field the
    layout does not know, a missing field, a different order, type or array
    length are errors.
    """
    expected = layout_config(layout)
    for section, entries in config.items():
        if section not in expected:
            raise FormatError(f"configuration section '{section}' does not exist in layout {layout}")
        if section == "Config-Info":
            for key in ("id", "Offset_Table"):
                if key in entries and tuple(entries[key]) != tuple(expected[section][key]):
                    raise FormatError(
                        f"configuration: Config-Info.{key} is {entries[key][1]}, layout {layout} needs "
                        f"{expected[section][key][1]}"
                    )
            continue
        have = [(name, tuple(value)) for name, value in entries.items()]
        want = [(name, tuple(value)) for name, value in expected[section].items()]
        if section == "Header":
            # The length of the layer offset table depends on the model.
            have = [(n, v if n != "layerOffsetTable" else (1, v[1])) for n, v in have]
        for position in range(max(len(have), len(want))):
            got = have[position] if position < len(have) else None
            need = want[position] if position < len(want) else None
            if got != need:
                raise FormatError(
                    f"configuration section '{section}', field {position + 1}: found "
                    f"{_describe(got)}, layout {layout} needs {_describe(need)} "
                    "(the layout is fixed by the C++ runtime and cannot be changed in the configuration)"
                )


def _describe(entry: Any) -> str:
    if entry is None:
        return "nothing"
    name, (amount, datatype) = entry
    return f"'{name}: {amount} * {datatype}'"
