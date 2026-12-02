"""A small real DXF cut from the source by byte range.

Entities and blocks are the original tags, so handles, styles, layers and block definitions are what the
drafter left. Only blocks the window references keep their bodies; the rest stay as empty stubs so the
block record table stays consistent. The source file is opened read-only.
"""

from __future__ import annotations

import io
from pathlib import Path

import ezdxf
from ezdxf import recover

from .dxfstream import BlockRange, DrawingModel, _entity_groups, _fields, _Reader


class SubdocBuilder:
    """Holds the file open and remembers block dependencies across windows."""

    def __init__(self, model: DrawingModel):
        self.model = model
        self.f = Path(model.path).open("rb")
        s = model.sections
        self.head = self._read(*s.header) + self._read(*s.classes) + self._read(*s.tables)
        self.deps: dict[str, set[str]] = {}
        self.stubs = {name: self._read(b.start, b.body) + self._read(b.end, b.stop) for name, b in model.blocks.items()}

    def close(self) -> None:
        self.f.close()

    def _read(self, a: int, b: int) -> bytes:
        self.f.seek(a)
        return self.f.read(b - a)

    def _block_deps(self, name: str) -> set[str]:
        known = self.deps.get(name)
        if known is not None:
            return known
        out: set[str] = set()
        b: BlockRange | None = self.model.blocks.get(name)
        if b is not None:
            rd = _Reader(self.f)
            rd.seek(b.body)
            for kind, tags, _, _, _ in _entity_groups(rd, (b"ENDBLK",), stop_at=b.end + 1):
                if kind in ("INSERT", "DIMENSION"):
                    ref = _fields(tags).get(b"2")
                    if ref:
                        out.add(ref.decode(self.model.encoding, "replace"))
        self.deps[name] = out
        return out

    def required_blocks(self, srcs: list[int]) -> set[str]:
        need: set[str] = set()
        stack = [self.model.ent_block[i] for i in srcs if self.model.ent_block[i]]
        while stack:
            name = stack.pop()
            if name in need:
                continue
            need.add(name)
            stack.extend(self._block_deps(name))
        return need

    def build_bytes(self, srcs: list[int]) -> bytes:
        m = self.model
        need = self.required_blocks(srcs)
        out = io.BytesIO()
        out.write(self.head)
        out.write(b"  0\r\nSECTION\r\n  2\r\nBLOCKS\r\n")
        for name, b in m.blocks.items():
            if name in need:
                out.write(self._read(b.start, b.stop))
            else:
                out.write(self.stubs[name])
        out.write(b"  0\r\nENDSEC\r\n  0\r\nSECTION\r\n  2\r\nENTITIES\r\n")
        for i in sorted(srcs):
            out.write(self._read(int(m.ent_off[i]), int(m.ent_off[i]) + int(m.ent_len[i])))
        out.write(b"  0\r\nENDSEC\r\n  0\r\nEOF\r\n")
        return out.getvalue()

    def load(self, srcs: list[int]) -> tuple[ezdxf.document.Drawing, object]:
        return recover.read(io.BytesIO(self.build_bytes(srcs)))
