"""SVG working-copy identity and unsaved state, independent of editing providers."""
from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4
from lxml import etree

NS = "urn:gridsketch-workbench:document:1"
TAG = "{" + NS + "}document"


def identity(raw: bytes) -> dict[str, str]:
    root = etree.fromstring(raw, etree.XMLParser(resolve_entities=False, no_network=True))
    for metadata in root:
        if isinstance(metadata.tag, str) and etree.QName(metadata).localname == "metadata":
            for item in metadata:
                if item.tag == TAG and item.get("schema") == "1" and item.get("kind") == "working-copy":
                    if item.get("document-id") and item.get("version-id"):
                        return dict(item.attrib)
    return {}


def saved_copy(raw: bytes, previous: bytes, source_name: str, operation: str) -> bytes:
    root = etree.fromstring(raw, etree.XMLParser(resolve_entities=False, no_network=True))
    prior = identity(previous)
    owner = None
    for metadata in root:
        if isinstance(metadata.tag, str) and etree.QName(metadata).localname == "metadata":
            for item in list(metadata):
                if item.tag == TAG:
                    metadata.remove(item)
                    owner = metadata
    svg_ns = etree.QName(root).namespace
    metadata = owner if owner is not None else etree.SubElement(root, f"{{{svg_ns}}}metadata" if svg_ns else "metadata")
    item = etree.SubElement(metadata, TAG, nsmap={"htw": NS})
    values = {"schema": "1", "kind": "working-copy",
              "document-id": prior.get("document-id", str(uuid4())),
              "version-id": str(uuid4()), "parent-version-id": prior.get("version-id", ""),
              "source-name": prior.get("source-name", source_name), "operation": operation or "copy"}
    item.attrib.update(values)
    return etree.tostring(root, encoding="utf-8", xml_declaration=True)


@dataclass
class SvgVersions:
    opened: bytes = b""
    saved: bytes = b""
    working: bytes = b""
    operation: str = ""

    def load(self, raw: bytes):
        self.opened = self.saved = self.working = raw
        self.operation = ""

    @property
    def dirty(self):
        return self.working != self.saved

    @property
    def is_working_copy(self):
        return bool(self.saved and identity(self.saved))

    def change(self, raw: bytes, operation: str):
        self.working = raw
        self.operation = operation if self.dirty else ""

    def accept_save(self, raw: bytes):
        self.saved = self.working = raw
        self.operation = ""

    def discard(self):
        self.working = self.saved
        self.operation = ""
