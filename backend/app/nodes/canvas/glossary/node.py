from __future__ import annotations

from pydantic import Field

from instruction_engine import GlossaryTerm

from ....schema import Loose, Node
from ...base import CanvasBox


class TermEntry(Loose):
    name: str
    description: str = ""
    synonyms: str | list[str] = ""


class GlossaryData(Loose):
    title: str = "Glossary"
    terms: list[TermEntry] = Field(default_factory=list)


class GlossaryBox(CanvasBox):
    type = "glossary"
    Data = GlossaryData

    def contribute(self, out, box: Node) -> None:
        d = GlossaryData.model_validate(box.data)
        for i, t in enumerate(d.terms):
            if not t.name.strip():
                continue
            syn = t.synonyms if isinstance(t.synonyms, list) else [s.strip() for s in t.synonyms.split(",")]
            out.out.terms.append(GlossaryTerm(id=f"{box.id}:{i}", name=t.name.strip(), description=t.description,
                                              synonyms=[s for s in syn if s]))


NODE = GlossaryBox()
