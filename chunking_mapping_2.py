from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import linear_sum_assignment
from deeponto.onto import Ontology
import numpy as np

LABEL_IRI = "http://www.w3.org/2000/01/rdf-schema#label"

def max_weight_bipartite_matching_flexible(weight_matrix):
    """
    Minimum-Cost Bipartite Matching 
    - Not perfect (not full pair compulsory)
    - Different size of bipartite
    - Allow negative weight
    """
    W = np.array(weight_matrix, dtype=float)
    n, m = W.shape
    
    dummy_cols = np.zeros((n, n))
    W_extended = np.hstack((W, dummy_cols))
    
    row_ind, col_ind = linear_sum_assignment(W_extended, maximize=True)
    
    valid_matches = []
    total_weight = 0
    
    for r, c in zip(row_ind, col_ind):
        if c < m and W[r, c] > 0:
            valid_matches.append((r, c))
            total_weight += W[r, c]
                
    return valid_matches, total_weight


class InformationUnitEvaluator:

    def __init__(
        self,
        model_name="sentence-transformers/all-mpnet-base-v2",
        threshold=0.7,
        ontology_path=None,
    ):
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold

        # Load ontology and build label index if path is provided
        if ontology_path:
            self.onto = Ontology(ontology_path)
            self._label_index          = self._build_label_index()
            self._property_label_index = self._build_property_label_index()
        else:
            self.onto                  = None
            self._label_index          = None
            self._property_label_index = None

    # ---------------------------------------------------------
    # Ontology label index
    # ---------------------------------------------------------

    def _build_label_index(self) -> dict[str, list]:
        """Build a dict mapping lowercase label → list of OWL classes."""
        index = {}
        for iri, owl_class in self.onto.owl_classes.items():
            labels = self.onto.get_annotations(
                owl_class,
                annotation_property_iri=LABEL_IRI,
                annotation_language_tag=None,
                apply_lowercasing=True,
                normalise_identifiers=False,
            )
            for label in labels:
                index.setdefault(label, []).append(owl_class)
        return index

    def _build_property_label_index(self) -> dict[str, list]:
        """Build a dict mapping lowercase label → list of OWL object properties."""
        index = {}
        for iri, owl_prop in self.onto.owl_object_properties.items():
            labels = self.onto.get_annotations(
                owl_prop,
                annotation_property_iri=LABEL_IRI,
                annotation_language_tag=None,
                apply_lowercasing=True,
                normalise_identifiers=False,
            )
            for label in labels:
                index.setdefault(label, []).append(owl_prop)
        return index


    def _exists_as_class(self, term: str) -> bool:
        """Return True if term matches any OWL class label in the ontology."""
        if self._label_index is None:
            return True  # no ontology loaded — treat all as existing
        return term.strip().lower() in self._label_index

    def _exists_as_property(self, term: str) -> bool:
        """Return True if term matches any OWL object property label in the ontology."""
        if self._property_label_index is None:
            return True  # no ontology loaded — treat all as existing
        return term.strip().lower() in self._property_label_index or term == "is"

    def _exists_in_ontology(self, term: str) -> bool:
        """Return True if term matches either a class label or object property label."""
        return self._exists_as_class(term) or self._exists_as_property(term)
    # ---------------------------------------------------------
    # Cosine similarity
    # ---------------------------------------------------------

    def _cosine_similarity(self, text1, text2):
        embeddings = self.model.encode(
            [text1, text2],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return float(
            cosine_similarity(
                embeddings[0].reshape(1, -1),
                embeddings[1].reshape(1, -1)
            )[0][0]
        )

    # ---------------------------------------------------------
    # Information Unit Comparison
    # ---------------------------------------------------------

    def unit_compare(self, k1, v1, k2, v2):

        s1 = f"{k1} {v1}"
        s2 = f"{k2} {v2}"

        s_sem = self._cosine_similarity(s1, s2)
        s_k   = self._cosine_similarity(k1, k2)
        s_v   = self._cosine_similarity(v1, v2)
        s_repr = (s_k + s_v) / 2

        if s_sem < self.threshold:
            decision = 0
        elif s_repr >= self.threshold:
            decision = 1
        else:
            decision = 0.5

        scoring = s_sem

        return {
            "s_sem":     s_sem,
            "s_k":       s_k,
            "s_v":       s_v,
            "s_repr":    s_repr,
            "decision":  decision,
            "scoring":   scoring,
        }

    # ---------------------------------------------------------
    # Set Comparisons
    # ---------------------------------------------------------

    def scoring_set_compare(self, A, B, check_existence=False):
        weighted_matrix = np.zeros((len(A), len(B)))

        for idx, (k1, v1) in enumerate(A):
            for index, (k2, v2) in enumerate(B):

                # If existence check is on and k2 is not in ontology → score stays 0
                if check_existence \
                    and not(self._exists_as_class(v2) and self._exists_as_class(v1)) \
                    and not(self._exists_as_property(k2) and self._exists_as_property(k1)):
                    continue

                result = self.unit_compare(k1, v1, k2, v2)
                weighted_matrix[idx][index] = result["scoring"]

        weighted_matrix[weighted_matrix < self.threshold] = 0

        valid_matches, total_weight = max_weight_bipartite_matching_flexible(weighted_matrix)

        return {
            "matched_count":  total_weight,
            "matches":        valid_matches,
            "weighted_score": weighted_matrix,
        }

    def counting_set_compare(self, A, B, check_existence=False):
        weighted_matrix = np.zeros((len(A), len(B)))

        for idx, (k1, v1) in enumerate(A):
            for index, (k2, v2) in enumerate(B):

                # If existence check is on and k2 is not in ontology → score stays 0
                if check_existence \
                    and not(self._exists_as_class(v2) and self._exists_as_class(v1)) \
                    and not(self._exists_as_property(k2) and self._exists_as_property(k1)):
                    continue

                result = self.unit_compare(k1, v1, k2, v2)
                weighted_matrix[idx][index] = result["scoring"]

        weighted_matrix[weighted_matrix < self.threshold] = 0
        weighted_matrix[weighted_matrix >= self.threshold] = 1

        valid_matches, total_weight = max_weight_bipartite_matching_flexible(weighted_matrix)

        return {
            "matched_count":  total_weight,
            "matches":        valid_matches,
            "weighted_score": weighted_matrix,
        }

    def existence_set_compare(self, A, B, check_existence=False):
        """
        Compare two lists of information units.

        A and B have the form:
            [
                ("key1", "value1"),
                ("key2", "value2"),
                ...
            ]

        A unit is considered a match if its scoring is
        greater than or equal to the threshold.
        """

        matched_count = 0
        matches = []

        for idx, (k1, v1) in enumerate(A):
            selected_index = None
            selected_score = 0

            for index, (k2, v2) in enumerate(B):

                # If existence check is on and k2 is not in ontology → score stays 0
                if check_existence \
                    and not(self._exists_as_class(v2) and self._exists_as_class(v1)) \
                    and not(self._exists_as_property(k2) and self._exists_as_property(k1)):
                    continue

                res = self.unit_compare(k1, v1, k2, v2)
                scoring = res["scoring"]
                decision = res["decision"]

                if scoring >= self.threshold:
                    if scoring > selected_score:
                        selected_index = index
                        selected_score = scoring
                        selected_result = {
                            "scoring": scoring,
                            "decision": decision
                        }

            if selected_index is not None:
                matched_key, matched_value = B[selected_index]

                matched_count += 1

                matches.append((idx, selected_index))

        return {
            "matched_count":  matched_count,
            "matches":        matches,
        }

# =============================================================
# Example
# =============================================================

if __name__ == "__main__":

    evaluator = InformationUnitEvaluator(
        model_name="sentence-transformers/sentence-t5-xxl",
        threshold=0.0
    )

    # JSON-like information units
    # A = [
    #     ("is", "preservation process"),
    #     ("method", "cooling and storage at low temperature or freezing"),
    #     ("purpose",	"prevent microbial or enzymatic spoilage")
    # ]

    # B = [
    #     ("preservation_method",	"cooling and storage at low temperature"),
    #     ("chilling_temperature", "0-5°C (32 to 41°F)"),
    #     ("freezing_temperature", "-18°C (0°F)"),
    #     ("purpose",	"to prevent or retard microbial or enzymatic spoilage")
    # ]

    # A = [("main_topic",	"seed"),
    #     ("plant", "water chestnut plant"),
    #     ("scientific_name", "Eleocharis dulcis")]
    
    # B = [("is", "seed"),
    #      ("derive from", "water chestnut (eleocharis dulcis)")
	# ]

    # A = [("derive from", "apple"), ("made from", "apple"), ("contain", "apple"), ("has ingredient", "apple"), ("has defining ingredient", "apple"), ("of", "apple"), ("from", "apple")]
    # B = [("derive from", "apple"), ("made from", "apple"), ("contain", "apple"), ("has ingredient", "apple"), ("has defining ingredient", "apple"), ("of", "apple"), ("from", "apple")]

    # A = [("output of", "food cooking process"), ("has characteristic", "cooked"), ("is", "food (cooked)")]
    # B = [("output of", "food cooking process"), ("has characteristic", "cooked"), ("is", "food (cooked)")]

    # A = [
    #     ("main_topic", "fiddlehead fern"),
    #     ("component", "frond"),
    #     ("condition", "furled"),
    #     ("age", "young"),
    # ]

    # B = [
    #     ("is", "frond"),
    #     ("has characteristic", "furled"),
    #     ("derive from", "(young) fiddlehead fern")
    # ]

    A = [('is', "piece"), ("is", "organism piece")]
    B = [('is', "piece"), ("is", "organism piece")]

    # A = [("is", "plant"),
    #     ("has characteristic", "herbaceous"),
    #     ("has characteristic", "woody"),
    #     ("has characteristic", "perennial"),
    #     ("in taxon", "dandelion (Asteraceae)")]
    # B = [("common_name", "Common chicory"),
    #     ("scientific_name", "Cichorium intybus"),
    #     ("plant_description", "somewhat woody, perennial herbaceous plant"),
    #     ("family", "Asteraceae"),
    #     ("flower_colors", "usually bright blue, rarely white or pink")]

    result = evaluator.counting_set_compare(A, B)


    print("\nMatched count:")
    print(result["matched_count"])
    print(result["matches"])
    print(result["weighted_score"])

    result = evaluator.scoring_set_compare(A, B)
   
    print("\nMatched count:")
    print(result["matched_count"])
    print(result["matches"])
    print(result["weighted_score"])

   
