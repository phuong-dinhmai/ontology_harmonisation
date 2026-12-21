from deeponto.onto import Ontology, OntologyReasoner
from org.semanticweb.owlapi.model import AddAxiom
from java.util import HashSet, ArrayList

import pandas as pd

import csv
import os

from compare import build_information_units


LABEL_IRI = "http://www.w3.org/2000/01/rdf-schema#label"

onto     = Ontology("data/foodon.owl")
reasoner = OntologyReasoner(onto, reasoner_type="hermit")
factory  = onto.owl_data_factory

def get_class(label: str):
    for iri, owl_class in onto.owl_classes.items():
        labels = onto.get_annotations(
            owl_class,
            annotation_property_iri=LABEL_IRI,
            annotation_language_tag=None,
            apply_lowercasing=True,
            normalise_identifiers=False,
        )
        if label.strip().lower() in labels:
            return owl_class
    return None

def get_property(label: str):
    for iri, owl_prop in onto.owl_object_properties.items():
        labels = onto.get_annotations(
            owl_prop,
            annotation_property_iri=LABEL_IRI,
            annotation_language_tag=None,
            apply_lowercasing=True,
            normalise_identifiers=False,
        )
        if label.strip().lower() in labels:
            return owl_prop
    return None


def build_conjunction(pairs: list[tuple]) -> object:
    """
    Build an OWL intersection (AND) expression from a list of:
      - ("is",       "class label")         → plain named class
      - ("property", "filler label")        → ObjectSomeValuesFrom restriction

    Example:
      [("is", "piece of animal"), ("derives from", "cow")]
      → 'piece of animal' AND ('derives from' some 'cow')
    """
    operands = []

    for key, value in pairs:
        if key.lower() == "is":
            cls = get_class(value)
            if cls is None:
                raise ValueError(f"Class not found in ontology: '{value}'")
            operands.append(cls)
        else:
            prop   = get_property(key)
            filler = get_class(value)
            if prop is None:
                raise ValueError(f"Property not found in ontology: '{key}'")
            if filler is None:
                raise ValueError(f"Class not found in ontology: '{value}'")
            restriction = factory.getOWLObjectSomeValuesFrom(prop, filler)
            operands.append(restriction)

    if len(operands) == 1:
        return operands[0]

    # Convert list to Java Set for OWLAPI
    operand_set = HashSet()
    for op in operands:
        operand_set.add(op)

    return factory.getOWLObjectIntersectionOf(operand_set)


def check_complex_subsumption(
    sub_pairs:   list[tuple],
    super_pairs: list[tuple],
    verbose:     bool = True,
) -> bool:
    """
    Check whether a complex conjunction (sub) is subsumed by another (super).

    sub_pairs / super_pairs: list of (key, value) where
      key = "is"         → named class
      key = <property>   → ObjectSomeValuesFrom restriction

    Example:
      sub_pairs   = [("is", "piece of animal"), ("derives from", "cow")]
      super_pairs = [("is", "piece of beef"),   ("has characteristic", "raw")]
    """
    sub_expr   = build_conjunction(sub_pairs)
    super_expr = build_conjunction(super_pairs)

    axiom  = factory.getOWLSubClassOfAxiom(sub_expr, super_expr)
    result = reasoner.owl_reasoner.isEntailed(axiom)

    if verbose:
        sub_str   = " AND ".join(
            f"'{v}'" if k == "is" else f"('{k}' some '{v}')"
            for k, v in sub_pairs
        )
        super_str = " AND ".join(
            f"'{v}'" if k == "is" else f"('{k}' some '{v}')"
            for k, v in super_pairs
        )
        print(f"SUB   : {sub_str}")
        print(f"SUPER : {super_str}")
        print(f"Entailed (SubClassOf): {result}")

    return result


def add_property_chain(
    chain_labels: list[str],
    super_property_label: str,
    onto,
    verbose: bool = True,
) -> bool:
    """
    Add a SubObjectPropertyOf axiom with a property chain.

    Example:
        chain_labels         = ["derives from", "in taxon"]
        super_property_label = "in taxon"

        Adds: derives from o in taxon SubPropertyOf in taxon
    """
    factory = onto.owl_data_factory
    manager = onto.owl_onto.getOWLOntologyManager()

    # ── Resolve chain properties ──────────────────────────────────────
    chain_props = []
    for label in chain_labels:
        prop = get_property(label)
        if prop is None:
            raise ValueError(f"Property not found in ontology: '{label}'")
        chain_props.append(prop)

    # ── Resolve super property ────────────────────────────────────────
    super_prop = get_property(super_property_label)
    if super_prop is None:
        raise ValueError(f"Property not found in ontology: '{super_property_label}'")

    # ── Build the chain axiom ─────────────────────────────────────────
    chain_list = ArrayList()
    for prop in chain_props:
        chain_list.add(prop)

    axiom = factory.getOWLSubPropertyChainOfAxiom(chain_list, super_prop)

    # ── Add to ontology ───────────────────────────────────────────────
    manager.applyChange(AddAxiom(onto.owl_onto, axiom))

    if verbose:
        chain_str = " o ".join(f"'{p}'" for p in chain_labels)
        print(f"Added: {chain_str}  SubPropertyOf  '{super_property_label}'")

    # ── Flush reasoner so it picks up the new axiom ───────────────────
    reasoner.owl_reasoner.flush()

    return True


def check_and_save_subsumptions(
    conjuncts_list: list[tuple],
    onto,
    reasoner,
    output_path: str = "results/subsumption_results.csv",
):
    """
    For each (label, conjuncts) pair, check:
      - sub_class:   conjuncts SubClassOf label
      - super_class: label SubClassOf conjuncts
      - equivalence: both directions hold

    Saves results to a CSV file.
    """
    full_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)

    headers = [
        "label",
        "conjuncts",
        "sub_class",        # conjuncts ⊑ label
        "super_class",      # label ⊑ conjuncts
        "equivalence",      # label ≡ conjuncts
        "error",
    ]

    rows = []

    for label in conjuncts_list:
        conjuncts = conjuncts_list[label]
        conjuncts_str = " AND ".join(
            f"'{v}'" if k.lower() == "is" else f"('{k}' some '{v}')"
            for k, v in conjuncts
        )

        try:
            sub_class   = check_complex_subsumption(conjuncts,          [("is", label)], verbose=False)
            super_class = check_complex_subsumption([("is", label)],    conjuncts,       verbose=False)
            equivalence = sub_class and super_class

            print(f"[{label}]  sub={sub_class}  super={super_class}  equiv={equivalence}")

            rows.append({
                "label":       label,
                "conjuncts":   conjuncts_str,
                "sub_class":   sub_class,
                "super_class": super_class,
                "equivalence": equivalence,
                "error":       "",
            })

        except Exception as e:
            print(f"[{label}]  ERROR: {e}")
            rows.append({
                "label":       label,
                "conjuncts":   conjuncts_str,
                "sub_class":   "",
                "super_class": "",
                "equivalence": "",
                "error":       str(e),
            })

    with open(full_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    total     = len(rows)
    errors    = sum(1 for r in rows if r["error"])
    equiv     = sum(1 for r in rows if r["equivalence"] is True)
    sub_only  = sum(1 for r in rows if r["sub_class"] is True  and r["super_class"] is False)
    super_only= sum(1 for r in rows if r["super_class"] is True and r["sub_class"] is False)
    neither   = sum(1 for r in rows if r["sub_class"] is False and r["super_class"] is False)

    print(f"\n{'─'*50}")
    print(f"  Total          : {total}")
    print(f"  Equivalent     : {equiv}")
    print(f"  Sub only       : {sub_only}")
    print(f"  Super only     : {super_only}")
    print(f"  Neither        : {neither}")
    print(f"  Errors         : {errors}")
    print(f"  Saved → {full_path}")
    print(f"{'─'*50}\n")

    return rows


if __name__ == "__main__":
    add_property_chain(
        chain_labels         = ["derives from", "in taxon"],
        super_property_label = "in taxon",
        onto                 = onto,
    )

    add_property_chain(
        chain_labels         = ["derives from"],
        super_property_label = "in taxon",
        onto                 = onto,
    )

    file2_path = "data/defNL_mannually.xlsx"

    df2_s1 = pd.read_excel(file2_path, sheet_name=0)
    df2_s2 = pd.read_excel(file2_path, sheet_name=1, usecols=range(5))

    df2_s2.columns = ["label", "DefNL", "Column3", "Column4", "Column5"]

    conjuncts_list = build_information_units(
        df2_s1, df2_s2,
        key_col="Column1",
        value_col="Column2",
    )


    check_and_save_subsumptions(
        conjuncts_list = conjuncts_list,
        onto           = onto,
        reasoner       = reasoner,
        output_path    = "results/subsumption_results.csv",
    )