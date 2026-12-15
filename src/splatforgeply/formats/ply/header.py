"""PLY header tokenizer.

A PLY header is an ASCII preamble that declares:

- the format (ascii, binary_little_endian, binary_big_endian)
- one or more *elements* (e.g. ``vertex``, ``face``)
- each element's *properties* (scalar or list)

Example::

    ply
    format binary_little_endian 1.0
    element vertex 100000
    property float x
    property float y
    property float z
    property uchar red
    property uchar green
    property uchar blue
    end_header
"""

from __future__ import annotations

from dataclasses import dataclass, field

from splatforgeply.exceptions import PLYError

_VALID_FORMATS = ("ascii", "binary_little_endian", "binary_big_endian")


@dataclass(frozen=True)
class Property:
    """A single PLY property declaration."""

    name: str
    data_type: str
    is_list: bool = False
    count_type: str | None = None  # only used when is_list is True


@dataclass
class Element:
    """A PLY element (e.g. ``vertex``) with its declared properties."""

    name: str
    count: int
    properties: list[Property] = field(default_factory=list)


@dataclass
class PLYHeader:
    """Parsed PLY header."""

    format: str
    version: str
    elements: list[Element] = field(default_factory=list)

    @property
    def vertex_element(self) -> Element:
        """Return the ``vertex`` element, or raise if missing."""
        for el in self.elements:
            if el.name == "vertex":
                return el
        raise PLYError("PLY file has no 'vertex' element")


def parse_header(lines: list[str]) -> PLYHeader:
    """Parse header text lines into a :class:`PLYHeader`.

    Args:
        lines: Header lines from a PLY file, including the leading ``ply``
            line but **excluding** ``end_header``.

    Raises:
        PLYError: If the header is malformed.
    """
    if not lines or lines[0].strip() != "ply":
        raise PLYError("PLY file must start with the magic word 'ply'")

    format_name: str | None = None
    version: str | None = None
    elements: list[Element] = []
    current: Element | None = None

    for lineno, raw_line in enumerate(lines[1:], start=2):
        line = raw_line.strip()
        if not line:
            continue

        tokens = line.split()
        keyword = tokens[0]

        if keyword == "format":
            if len(tokens) != 3:
                raise PLYError(f"Line {lineno}: malformed 'format' line")
            format_name, version = tokens[1], tokens[2]
            if format_name not in _VALID_FORMATS:
                raise PLYError(f"Line {lineno}: unsupported format '{format_name}'")

        elif keyword == "comment":
            continue

        elif keyword == "element":
            if len(tokens) != 3:
                raise PLYError(f"Line {lineno}: malformed 'element' line")
            try:
                count = int(tokens[2])
            except ValueError as exc:
                raise PLYError(
                    f"Line {lineno}: invalid element count '{tokens[2]}'"
                ) from exc
            current = Element(name=tokens[1], count=count)
            elements.append(current)

        elif keyword == "property":
            if current is None:
                raise PLYError(f"Line {lineno}: 'property' before any 'element'")

            if len(tokens) == 5 and tokens[1] == "list":
                # property list <count_type> <data_type> <name>
                current.properties.append(
                    Property(
                        name=tokens[4],
                        data_type=tokens[3],
                        is_list=True,
                        count_type=tokens[2],
                    )
                )
            elif len(tokens) == 3:
                # property <data_type> <name>
                current.properties.append(
                    Property(name=tokens[2], data_type=tokens[1])
                )
            else:
                raise PLYError(f"Line {lineno}: malformed 'property' line")

        else:
            raise PLYError(f"Line {lineno}: unknown keyword '{keyword}'")

    if format_name is None or version is None:
        raise PLYError("PLY header missing 'format' declaration")

    return PLYHeader(format=format_name, version=version, elements=elements)