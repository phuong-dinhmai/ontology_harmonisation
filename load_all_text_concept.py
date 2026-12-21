from owlready2 import *
from dataclasses import dataclass, field
from typing import List, Optional
import re

# ─────────────────────────────────────────────
# 1. Define Concept Data Class
# ─────────────────────────────────────────────

@dataclass
class ConceptInfo:
    uri: str
    name: str                          # local name from URI
    labels: List[str]                  = field(default_factory=list)
    alternative_labels: List[str]      = field(default_factory=list)
    definitions: List[str]             = field(default_factory=list)
    exact_synonyms: List[str]          = field(default_factory=list)
    broad_synonyms: List[str]          = field(default_factory=list)
    narrow_synonyms: List[str]         = field(default_factory=list)
    related_synonyms: List[str]        = field(default_factory=list)
    has_synonyms: List[str]            = field(default_factory=list)
    axiom_labels: List[str]            = field(default_factory=list)

    def all_text(self) -> str:
        """Concatenate all textual fields into one rich text blob."""
        parts = (
            self.labels  +                  # highest weight
            self.alternative_labels +
            self.exact_synonyms +
            self.broad_synonyms +
            self.narrow_synonyms +
            self.related_synonyms +
            self.has_synonyms
            # self.axiom_labels +
            # self.definitions                   # lowest weight
        )
        return parts
        # return ". ".join(p for p in parts if p.strip())

    def summary(self) -> str:
        """Human-readable summary of the concept."""
        lines = [f"URI       : {self.uri}",
                 f"Name      : {self.name}"]
        if self.labels:             lines.append(f"Labels    : {self.labels}")
        if self.alternative_labels: lines.append(f"Alt Labels: {self.alternative_labels}")
        if self.definitions:        lines.append(f"Definition: {self.definitions}")
        if self.exact_synonyms:     lines.append(f"Exact Syn : {self.exact_synonyms}")
        if self.broad_synonyms:     lines.append(f"Broad Syn : {self.broad_synonyms}")
        if self.narrow_synonyms:    lines.append(f"Narrow Syn: {self.narrow_synonyms}")
        if self.related_synonyms:   lines.append(f"Related S : {self.related_synonyms}")
        if self.has_synonyms:       lines.append(f"Synonyms  : {self.has_synonyms}")
        if self.axiom_labels:       lines.append(f"Axiom Lbl : {self.axiom_labels}")
        return "\n".join(lines)


# ─────────────────────────────────────────────
# 2. Annotation Property Resolver
# ─────────────────────────────────────────────

def get_annotation_values(onto, cls, prop_names: List[str]) -> List[str]:
    """
    Try multiple ways to read an annotation property:
      - as a direct Python attribute on the class
      - by searching annotation properties in the ontology by local name
      - via rdflib triples as fallback
    """
    results = []

    for prop_name in prop_names:
        # (a) direct attribute access
        if hasattr(cls, prop_name):
            val = getattr(cls, prop_name)
            if isinstance(val, list):
                results.extend([str(v) for v in val if v])
            elif val:
                results.append(str(val))

        # (b) search annotation properties by local name
        for ap in onto.annotation_properties():
            local = ap.name  # local name without namespace
            if local == prop_name or local.lower() == prop_name.lower():
                val = ap[cls]
                if isinstance(val, list):
                    results.extend([str(v) for v in val if v])
                elif val:
                    results.append(str(val))

    return list(dict.fromkeys(results))  # deduplicate, preserve order


def get_rdflib_values(graph, uri: str, predicates: List[str]) -> List[str]:
    """Fallback: read annotations directly from the rdflib graph."""
    from rdflib import URIRef, Literal
    results = []
    subject = URIRef(uri)
    for pred_uri in predicates:
        for _, _, o in graph.triples((subject, URIRef(pred_uri), None)):
            if isinstance(o, Literal):
                results.append(str(o))
    return results


# ─────────────────────────────────────────────
# 3. Main Loader
# ─────────────────────────────────────────────

# Well-known annotation property URIs
PROP_URIS = {
    "label":           ["http://www.w3.org/2000/01/rdf-schema#label"],
    "alternative_labels": [
        "http://www.w3.org/2004/02/skos/core#altLabel",
    ],
    "definitions": [
        "http://www.w3.org/2004/02/skos/core#definition",
        "http://purl.obolibrary.org/obo/IAO_0000115",          # OBO definition
    ],
    "exact_synonyms": [
        "http://www.geneontology.org/formats/oboInOwl#hasExactSynonym",
    ],
    "broad_synonyms": [
        "http://www.geneontology.org/formats/oboInOwl#hasBroadSynonym",
    ],
    "narrow_synonyms": [
        "http://www.geneontology.org/formats/oboInOwl#hasNarrowSynonym",
    ],
    "related_synonyms": [
        "http://www.geneontology.org/formats/oboInOwl#hasRelatedSynonym",
    ],
    "has_synonyms": [
        "http://www.geneontology.org/formats/oboInOwl#hasSynonym",
    ],
    "axiom_labels": [
        "http://www.geneontology.org/formats/oboInOwl#hasAxiom",
        "http://www.w3.org/2004/02/skos/core#scopeNote",
    ],
}

# Attribute/local names to try via owlready2 direct access
PROP_ATTR_NAMES = {
    "label":              ["label", "prefLabel"],
    "alternative_labels": ["altLabel", "alternative_label", "hasAlternativeLabel"],
    "definitions":        ["definition", "hasDefinition", "IAO_0000115"],
    "exact_synonyms":     ["hasExactSynonym", "exact_synonym"],
    "broad_synonyms":     ["hasBroadSynonym", "broad_synonym"],
    "narrow_synonyms":    ["hasNarrowSynonym", "narrow_synonym"],
    "related_synonyms":   ["hasRelatedSynonym", "related_synonym"],
    "has_synonyms":       ["hasSynonym", "synonym"],
    "axiom_labels":       ["hasAxiom", "axiomLabel", "scopeNote"],
}


def extract_local_name(uri: str) -> str:
    """Extract a readable local name from a URI."""
    local = uri.split("#")[-1].split("/")[-1]
    # CamelCase → words
    local = re.sub(r"([A-Z])", r" \1", local).strip()
    return local.replace("_", " ")


def load_ontology(owl_path: str, max_concepts: int = None) -> dict[str, ConceptInfo]:
    """
    Load an OWL file and extract all concept metadata.
    Returns a dict of {uri: ConceptInfo}.
    """
    print(f"Loading ontology: {owl_path}")
    onto = get_ontology(owl_path).load()

    # Also get the underlying rdflib graph for fallback
    graph = default_world.as_rdflib_graph()

    all_classes = list(onto.classes())
    concepts = {}

    # ── limit if specified ──────────────────────
    if max_concepts is not None:
        all_classes = all_classes[:max_concepts]

    for cls in all_classes:
        uri = cls.iri
        if not uri:
            continue

        concept = ConceptInfo(
            uri=uri,
            name=extract_local_name(uri)
        )

        # ── labels ──────────────────────────────────────────────
        concept.labels = (
            get_annotation_values(onto, cls, PROP_ATTR_NAMES["label"]) or
            get_rdflib_values(graph, uri, PROP_URIS["label"])
        )
        # fallback to local name
        if not concept.labels:
            concept.labels = [concept.name]

        # ── alternative labels ───────────────────────────────────
        concept.alternative_labels = (
            get_annotation_values(onto, cls, PROP_ATTR_NAMES["alternative_labels"]) or
            get_rdflib_values(graph, uri, PROP_URIS["alternative_labels"])
        )

        # ── definitions ──────────────────────────────────────────
        concept.definitions = (
            get_annotation_values(onto, cls, PROP_ATTR_NAMES["definitions"]) or
            get_rdflib_values(graph, uri, PROP_URIS["definitions"])
        )

        # ── synonyms ─────────────────────────────────────────────
        concept.exact_synonyms = (
            get_annotation_values(onto, cls, PROP_ATTR_NAMES["exact_synonyms"]) or
            get_rdflib_values(graph, uri, PROP_URIS["exact_synonyms"])
        )
        concept.broad_synonyms = (
            get_annotation_values(onto, cls, PROP_ATTR_NAMES["broad_synonyms"]) or
            get_rdflib_values(graph, uri, PROP_URIS["broad_synonyms"])
        )
        concept.narrow_synonyms = (
            get_annotation_values(onto, cls, PROP_ATTR_NAMES["narrow_synonyms"]) or
            get_rdflib_values(graph, uri, PROP_URIS["narrow_synonyms"])
        )
        concept.related_synonyms = (
            get_annotation_values(onto, cls, PROP_ATTR_NAMES["related_synonyms"]) or
            get_rdflib_values(graph, uri, PROP_URIS["related_synonyms"])
        )
        concept.has_synonyms = (
            get_annotation_values(onto, cls, PROP_ATTR_NAMES["has_synonyms"]) or
            get_rdflib_values(graph, uri, PROP_URIS["has_synonyms"])
        )

        # ── axiom labels ─────────────────────────────────────────
        concept.axiom_labels = (
            get_annotation_values(onto, cls, PROP_ATTR_NAMES["axiom_labels"]) or
            get_rdflib_values(graph, uri, PROP_URIS["axiom_labels"])
        )

        concepts[uri] = concept

    print(f"Loaded {len(concepts)} concepts.")
    return concepts


def load_properties(owl_path: str) -> dict[str, "PropertyInfo"]:
    """
    Load an OWL file and extract all object property metadata.
    Returns a dict of {uri: PropertyInfo}.
    """
    from dataclasses import dataclass, field

    @dataclass
    class PropertyInfo:
        uri:    str
        name:   str
        labels: list[str] = field(default_factory=list)

    print(f"Loading object properties from: {owl_path}")
    onto  = get_ontology(owl_path).load()
    graph = default_world.as_rdflib_graph()

    all_props  = list(onto.object_properties())
    properties = {}

    for prop in all_props:
        uri = prop.iri
        if not uri:
            continue

        info       = PropertyInfo(uri=uri, name=extract_local_name(uri))
        info.labels = (
            get_annotation_values(onto, prop, PROP_ATTR_NAMES["label"]) or
            get_rdflib_values(graph, uri, PROP_URIS["label"])
        )

        # fallback to local name
        if not info.labels:
            info.labels = [info.name]

        properties[uri] = info

    print(f"Loaded {len(properties)} object properties.")
    return properties

# ─────────────────────────────────────────────
# 4. Run & Inspect
# ─────────────────────────────────────────────

if __name__ == "__main__":
    concepts = load_ontology("data/foodon.owl")

    # Print first 3 concepts
    for uri, concept in list(concepts.items())[:3]:
        print("=" * 60)
        print(concept.summary())
        print()
        print("Rich text blob:")
        print(concept.all_text())
        print()