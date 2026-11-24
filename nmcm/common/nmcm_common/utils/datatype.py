"""Data encodings of the model format (``DataEncodingId`` of the runtime)."""

from __future__ import annotations

from typing import Any

from nmcm_common.ir.ops import ENCODING_IDS, ID_ENCODINGS


class Datatype:
    """Maps a dtype to the number stored in the ``dataEncoding`` field.

    Accepts an encoding name (``"float32"``) or any dtype object whose text ends
    in such a name (``torch.float32``, ``numpy.dtype("float32")``), so no
    framework has to be imported here.
    """

    #: Encoding name to number.
    dtype_map = dict(ENCODING_IDS)

    def __init__(self, type: Any):  # pylint: disable=redefined-builtin
        name = str(type).split(".")[-1].strip().strip("'>")
        self.type = self.dtype_map.get(name, None)
        if self.type is None:
            raise ValueError(f"Unknown type '{type}'")

    def get_number(self) -> int:
        return self.type

    @staticmethod
    def get_str(val: int) -> str:
        """C-style type name of an encoding number, e.g. ``float32_t``."""
        if val not in ID_ENCODINGS:
            raise ValueError(f"Unknown encoding number '{val}'")
        return ID_ENCODINGS[val] + "_t"

    @staticmethod
    def get_all_datatypes() -> list[int]:
        return list(Datatype.dtype_map.values())
