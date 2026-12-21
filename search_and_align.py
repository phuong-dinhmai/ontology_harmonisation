from sentence_transformers import SentenceTransformer, util
import torch
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List
import pickle
import os
from formating import extract_csv_to_structure, extract_or_values_from_column_e

import csv
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from datetime import datetime


from load_all_text_concept import load_ontology, load_properties


# ─────────────────────────────────────────────
# 1. Data Classes
# ─────────────────────────────────────────────

@dataclass
class SearchResult:
    uri:        str
    name:       str
    label:      str
    score:      float                          # best chunk score for this concept
    matched_text: str = ""                     # the chunk that matched
    definition: str = ""
    synonyms:   List[str] = field(default_factory=list)


class ConceptIndex:
    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        print(f"Loading model: {model_name}")
        self.model            = SentenceTransformer(model_name)
        self.concepts         = {}
        self.chunk_texts      = []
        self.chunk_to_uri     = []
        self.class_embeddings = None

        # ── Object property index ──
        self.prop_texts      = []
        self.prop_to_uri     = []
        self.prop_labels     = {}
        self.prop_embeddings = None

    # ─────────────────────────────────────────
    # 2. Build Index
    # ─────────────────────────────────────────

    def build(self, concepts: dict, properties: dict = None, batch_size: int = 64, show_progress: bool = True):
        """
        Embed each text in all_text() independently for classes.
        Optionally embed object property labels separately.

        properties: dict of iri -> OWLObjectProperty (from onto.owl_object_properties)
        """
        self.concepts     = concepts
        self.chunk_texts  = []
        self.chunk_to_uri = []

        # ── Flatten all chunks across all concepts ──
        for uri, concept in concepts.items():
            texts = concept.all_text()
            if not texts:
                texts = [concept.name]
            for i in range(len(texts)):
                text = texts[i]
                if text.strip():
                    if i > 0:
                        self.chunk_texts.append(f"{texts[0]}, so called {text}")
                    else:
                        self.chunk_texts.append(text)
                    self.chunk_to_uri.append(uri)

        print(f"Embedding {len(self.chunk_texts)} chunks from {len(concepts)} concepts ...")
        self.class_embeddings = self.model.encode(
            self.chunk_texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        print(f"Class index built. Chunks: {self.class_embeddings.shape[0]}, Dim: {self.class_embeddings.shape[1]}")

        # ── Build object property index ──
        if properties:
            self._build_property_index(properties, batch_size, show_progress)

    def _build_property_index(self, properties: dict, batch_size: int = 64, show_progress: bool = True):
        """Embed object property labels into a separate index."""
        self.prop_texts  = []
        self.prop_to_uri = []
        self.prop_labels = {}

        for iri, prop_info in properties.items():
            labels = prop_info.labels
            
            first = True
            for label in labels:
                if label.strip():
                    self.prop_texts.append(label.strip())
                    self.prop_to_uri.append(iri)
                    if first:
                        self.prop_labels[iri] = label.strip()
                        first = False

        if not self.prop_texts:
            print("No object property labels found — skipping property index.")
            return

        print(f"Embedding {len(self.prop_texts)} object property labels ...")
        self.prop_embeddings = self.model.encode(
            self.prop_texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        print(f"Property index built. Labels: {self.prop_embeddings.shape[0]}, Dim: {self.prop_embeddings.shape[1]}")

    # ─────────────────────────────────────────
    # 3. Save / Load
    # ─────────────────────────────────────────

    def save(self, path: str):
        data = {
            "concepts":        self.concepts,
            "chunk_texts":     self.chunk_texts,
            "chunk_to_uri":    self.chunk_to_uri,
            "embeddings":      self.class_embeddings.cpu(),
            "prop_texts":      self.prop_texts,
            "prop_to_uri":     self.prop_to_uri,
            "prop_labels":     self.prop_labels,
            "prop_embeddings": self.prop_embeddings.cpu() if self.prop_embeddings is not None else None,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"Index saved → {path}")

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.concepts         = data["concepts"]
        self.chunk_texts      = data["chunk_texts"]
        self.chunk_to_uri     = data["chunk_to_uri"]
        self.class_embeddings = data["embeddings"].to("cuda")
        self.prop_texts       = data.get("prop_texts",  [])
        self.prop_to_uri      = data.get("prop_to_uri", [])
        self.prop_labels      = data.get("prop_labels", {})
        prop_emb              = data.get("prop_embeddings")
        self.prop_embeddings  = prop_emb.to("cuda") if prop_emb is not None else None
        print(f"Index loaded ← {path}  "
              f"({len(self.concepts)} concepts, "
              f"{len(self.chunk_texts)} chunks, "
              f"{len(self.prop_texts)} property labels)")

    # ─────────────────────────────────────────
    # 4. Core Search (single query)
    # ─────────────────────────────────────────

    def search(
        self,
        query:        str,
        top_k:        int   = 5,
        threshold:    float = 0.0,
        aggregation:  str   = "max",
    ) -> tuple[List[SearchResult], List[SearchResult]]:
        """Returns (class_results, property_results) for a single query."""

        if self.class_embeddings is None:
            raise RuntimeError("Index is empty. Call build() or load() first.")

        query_emb = self.model.encode(
            query,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

        # ── Class search ──────────────────────────────────────────────────
        chunk_scores = util.dot_score(query_emb, self.class_embeddings)[0]

        uri_scores  = {}
        uri_matched = {}
        for chunk_idx, (score, uri) in enumerate(zip(chunk_scores.tolist(), self.chunk_to_uri)):
            if score < threshold:
                continue
            if aggregation == "max":
                if uri not in uri_scores or score > uri_scores[uri]:
                    uri_scores[uri]  = score
                    uri_matched[uri] = self.chunk_texts[chunk_idx]
            elif aggregation == "mean":
                if uri not in uri_scores:
                    uri_scores[uri]  = []
                    uri_matched[uri] = self.chunk_texts[chunk_idx]
                uri_scores[uri].append(score)
                if score > chunk_scores[chunk_idx - 1]:
                    uri_matched[uri] = self.chunk_texts[chunk_idx]

        if aggregation == "mean":
            uri_scores = {uri: sum(s) / len(s) for uri, s in uri_scores.items()}

        ranked = sorted(uri_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        class_results = []
        for uri, score in ranked:
            concept = self.concepts[uri]
            class_results.append(SearchResult(
                uri          = uri,
                name         = concept.name,
                label        = concept.labels[0] if concept.labels else concept.name,
                score        = round(score, 4),
                matched_text = uri_matched.get(uri, ""),
                definition   = concept.definitions[0] if concept.definitions else "",
                synonyms     = (concept.exact_synonyms + concept.broad_synonyms + concept.has_synonyms)[:5],
            ))

        # ── Property search ───────────────────────────────────────────────
        prop_results = []
        if self.prop_embeddings is not None:
            prop_scores = util.dot_score(query_emb, self.prop_embeddings)[0]
            p_uri_scores  = {}
            p_uri_matched = {}
            for idx, (score, uri) in enumerate(zip(prop_scores.tolist(), self.prop_to_uri)):
                if score < threshold:
                    continue
                if uri not in p_uri_scores or score > p_uri_scores[uri]:
                    p_uri_scores[uri]  = score
                    p_uri_matched[uri] = self.prop_texts[idx]

            for uri, score in sorted(p_uri_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]:
                prop_results.append(SearchResult(
                    uri          = uri,
                    name         = uri.split("/")[-1].split("#")[-1],
                    label        = self.prop_labels.get(uri, uri),
                    score        = round(score, 4),
                    matched_text = p_uri_matched.get(uri, ""),
                ))

        return class_results, prop_results

    # ─────────────────────────────────────────
    # 5. Batch Search — Classes
    # ─────────────────────────────────────────

    def search_batch_classes(
        self,
        queries:     List[str],
        top_k:       int   = 5,
        threshold:   float = 0.0,
        aggregation: str   = "max",
    ) -> dict[str, List[SearchResult]]:
        """Batch search against class embeddings only."""

        if self.class_embeddings is None:
            raise RuntimeError("Class index is empty. Call build() or load() first.")

        query_embs = self.model.encode(
            queries,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=len(queries) > 20,
        )

        all_chunk_scores = util.dot_score(query_embs, self.class_embeddings)  # [Q, total_chunks]

        results = {}
        for q_idx, query in enumerate(queries):
            chunk_scores = all_chunk_scores[q_idx]

            uri_scores  = {}
            uri_matched = {}
            for chunk_idx, (score, uri) in enumerate(zip(chunk_scores.tolist(), self.chunk_to_uri)):
                if score < threshold:
                    continue
                if aggregation == "max":
                    if uri not in uri_scores or score > uri_scores[uri]:
                        uri_scores[uri]  = score
                        uri_matched[uri] = self.chunk_texts[chunk_idx]
                elif aggregation == "mean":
                    if uri not in uri_scores:
                        uri_scores[uri]  = []
                        uri_matched[uri] = self.chunk_texts[chunk_idx]
                    uri_scores[uri].append(score)
                    if score > max(uri_scores[uri], default=0):
                        uri_matched[uri] = self.chunk_texts[chunk_idx]

            if aggregation == "mean":
                uri_scores = {uri: sum(s) / len(s) for uri, s in uri_scores.items()}

            ranked = sorted(uri_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

            matches = []
            for uri, score in ranked:
                concept = self.concepts[uri]
                matches.append(SearchResult(
                    uri          = uri,
                    name         = concept.name,
                    label        = concept.labels[0] if concept.labels else concept.name,
                    score        = round(score, 4),
                    matched_text = uri_matched.get(uri, ""),
                    definition   = concept.definitions[0] if concept.definitions else "",
                    synonyms     = (concept.exact_synonyms + concept.broad_synonyms + concept.has_synonyms)[:5],
                ))
            results[query] = matches

        return results

    # ─────────────────────────────────────────
    # 6. Batch Search — Properties
    # ─────────────────────────────────────────

    def search_batch_properties(
        self,
        queries:   List[str],
        top_k:     int   = 5,
        threshold: float = 0.0,
    ) -> dict[str, List[SearchResult]]:
        """Batch search against object property embeddings only."""

        if self.prop_embeddings is None:
            raise RuntimeError("Property index is empty. Call build(properties=...) or load() first.")

        query_embs = self.model.encode(
            queries,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=len(queries) > 20,
        )

        all_prop_scores = util.dot_score(query_embs, self.prop_embeddings)  # [Q, total_props]

        results = {}
        for q_idx, query in enumerate(queries):
            prop_scores = all_prop_scores[q_idx]

            uri_scores  = {}
            uri_matched = {}
            for idx, (score, uri) in enumerate(zip(prop_scores.tolist(), self.prop_to_uri)):
                if score < threshold:
                    continue
                if uri not in uri_scores or score > uri_scores[uri]:
                    uri_matched[uri] = self.prop_texts[idx]
                    uri_scores[uri] = score

            ranked = sorted(uri_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

            matches = []
            for uri, score in ranked:
                matches.append(SearchResult(
                    uri          = uri,
                    name         = uri.split("/")[-1].split("#")[-1],
                    label        = self.prop_labels.get(uri, uri),
                    score        = round(score, 4),
                    matched_text = uri_matched.get(uri, ""),
                ))
            results[query] = matches

        return results

    # ─────────────────────────────────────────
    # 7. Batch Search — Combined
    # ─────────────────────────────────────────

    def search_batch(
        self,
        queries:     List[str],
        top_k:       int   = 5,
        threshold:   float = 0.0,
        aggregation: str   = "max",
    ) -> dict[str, dict]:
        """Combined wrapper — calls both and merges into {query: {'class': ..., 'property': ...}}."""

        class_results = self.search_batch_classes(queries, top_k, threshold, aggregation)
        prop_results  = self.search_batch_properties(queries, top_k, threshold)

        return {
            query: {
                "class":    class_results.get(query, []),
                "property": prop_results.get(query, []),
            }
            for query in queries
        }

    # ─────────────────────────────────────────
    # 8. Pretty Print
    # ─────────────────────────────────────────

    def print_results(self, query: str, results: dict):
        print(f"\n{'═'*60}")
        print(f"  Query : {query}")
        print(f"{'═'*60}")

        class_results = results.get("class", [])
        prop_results  = results.get("property", [])

        if not class_results and not prop_results:
            print("  No results found.")
            return

        if class_results:
            print("  ── Classes ──")
            for i, r in enumerate(class_results, 1):
                print(f"\n  #{i}  [{r.score:.4f}]  {r.label}  ({r.name})")
                print(f"       URI     : {r.uri}")
                matched = r.matched_text
                print(f"       Matched : {matched[:80]}{'...' if len(matched) > 80 else ''}")
                if r.definition:
                    print(f"       Def     : {r.definition[:100]}{'...' if len(r.definition) > 100 else ''}")
                if r.synonyms:
                    print(f"       Syn     : {', '.join(r.synonyms[:3])}")

        if prop_results:
            print("\n  ── Object Properties ──")
            for i, r in enumerate(prop_results, 1):
                print(f"\n  #{i}  [{r.score:.4f}]  {r.label}  ({r.name})")
                print(f"       URI     : {r.uri}")
                print(f"       Matched : {r.matched_text}")
        print()

    # ─────────────────────────────────────────
    # 9. Save Results
    # ─────────────────────────────────────────

    def save_results_to_files(self, batch_results: dict, filepath: str = "search_results"):
        full_path = os.path.abspath(filepath)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        base_path = os.path.splitext(full_path)[0]
        csv_path  = f"{base_path}.csv"
        xlsx_path = f"{base_path}.xlsx"

        rows = []
        for query, results in batch_results.items():
            class_results = results.get("class", [])
            prop_results  = results.get("property", [])

            top_class = class_results[0] if class_results else None
            top_prop  = prop_results[0]  if prop_results  else None

            rows.append({
                "query":         query,
                "class_label":   top_class.label        if top_class else "",
                "class_matched": top_class.matched_text if top_class else "No results found",
                "class_score":   top_class.score        if top_class else "",
                "class_uri":     top_class.uri          if top_class else "",
                "prop_label":    top_prop.label         if top_prop  else "",
                "prop_matched":  top_prop.matched_text  if top_prop  else "No results found",
                "prop_score":    top_prop.score         if top_prop  else "",
                "prop_uri":      top_prop.uri           if top_prop  else "",
            })

        headers = [
            "query",
            "class_label", "class_matched", "class_score", "class_uri",
            "prop_label",  "prop_matched",  "prop_score",  "prop_uri",
        ]

        # ── CSV ───────────────────────────────────────────────────────────
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV saved   → {csv_path}")

        # ── Excel ─────────────────────────────────────────────────────────
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Search Results"

        header_font  = Font(name="Arial", bold=True, color="FFFFFF")
        header_fill  = PatternFill("solid", fgColor="2F5496")
        center_align = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for col_idx, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_idx, value=header.replace("_", " ").title())
            cell.font      = header_font
            cell.fill      = header_fill
            cell.alignment = center_align

        light_fill = PatternFill("solid", fgColor="DCE6F1")
        wrap       = Alignment(vertical="top", wrap_text=True)

        col_widths = [30, 25, 50, 10, 50, 25, 50, 10, 50]
        for col_idx, width in enumerate(col_widths, 1):
            ws.column_dimensions[openpyxl.utils.get_column_letter(col_idx)].width = width

        for row_idx, row in enumerate(rows, 2):
            for col_idx, key in enumerate(headers, 1):
                cell = ws.cell(row=row_idx, column=col_idx, value=row[key])
                cell.font      = Font(name="Arial", size=10)
                cell.alignment = wrap
                if row_idx % 2 == 0:
                    cell.fill = light_fill

        ws.freeze_panes = "A2"
        wb.save(xlsx_path)
        print(f"Excel saved → {xlsx_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    INDEX_PATH = "results/conjuncts/ontology_index_sentencet5xxl_with_label.pkl"

    # ── Build / load index ────────────────────────────────────────────────
    concepts   = load_ontology("data/foodon.owl")
    properties = load_properties("data/foodon.owl")

    index = ConceptIndex(model_name="sentence-transformers/sentence-t5-xxl")
    # index.build(concepts, properties=properties)
    # index.save(INDEX_PATH)

    index.load(INDEX_PATH)

    print(index.search("piece", 5, 0.85))
    raise Exception("?")

    file_path   = "data/defNL_mannually.xlsx"
    OUT_PATH   = "results/conjuncts/search_manual_gtrxxl_result.xlsx"

    # CSV_PATH   = "results/information_units/information_units/qwen3_20261203_results.csv"
    # OUT_PATH   = "results/conjuncts/search_qwen_mnet_result.xlsx"

    # # ── Read CSV and extract queries from Column4 ─────────────────────────
    # df       = extract_csv_to_structure(CSV_PATH)
    # queries  = df["Column4"].tolist()   # class queries
    # key_queries = df["Column3"].tolist()  # property queries (relation/key column)
    df = pd.read_excel(file_path, sheet_name="handcraft")
    queries  = df["value"].tolist()   # class queries
    key_queries = df["key"].tolist()  # property queries (relation/key column)

    # ── Run batch search separately for classes and properties ────────────
    class_results = index.search_batch_classes(
        queries,
        top_k=2,               # top 2 so we can skip same-label matches
        threshold=0.85,
        aggregation="max",
    )

    prop_results = index.search_batch_properties(
        key_queries,
        top_k=1,
        threshold=0.85,
    )

    # ── Attach predictions back to the original rows ──────────────────────
    pred_labels  = []
    pred_uris    = []
    pred_scores  = []
    pred_matched = []

    prop_pred_labels  = []
    prop_pred_uris    = []
    prop_pred_scores  = []
    prop_pred_matched = []

    for ind in range(len(queries)):
        # ── Class prediction ──────────────────────────────────────────────
        query          = queries[ind]
        original_label = df.iloc[ind]["Column1"]
        results        = class_results.get(query, [])

        r = results[1] \
            if results and results[0].label == original_label and len(results) > 1 \
            else results[0] if results and results[0].label != original_label else None

        pred_labels.append(r.label        if r else "")
        pred_uris.append(r.uri            if r else "")
        pred_scores.append(r.score        if r else None)
        pred_matched.append(r.matched_text if r else "No results found")

        # ── Property prediction ───────────────────────────────────────────
        key_query  = key_queries[ind]
        p_results  = prop_results.get(key_query, [])
        p          = p_results[0] if p_results else None

        prop_pred_labels.append(p.label        if p else "")
        prop_pred_uris.append(p.uri            if p else "")
        prop_pred_scores.append(p.score        if p else None)
        prop_pred_matched.append(p.matched_text if p else "No results found")

    df["pred_label"]        = pred_labels
    df["pred_uri"]          = pred_uris
    df["pred_score"]        = pred_scores
    df["pred_matched"]      = pred_matched

    df["prop_pred_label"]   = prop_pred_labels
    df["prop_pred_uri"]     = prop_pred_uris
    df["prop_pred_score"]   = prop_pred_scores
    df["prop_pred_matched"] = prop_pred_matched

    # ── Save ──────────────────────────────────────────────────────────────
    full_path = os.path.abspath(OUT_PATH)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    base_path = os.path.splitext(full_path)[0]

    df.to_excel(f"{base_path}.xlsx", index=False)

    print(f"Excel saved → {base_path}.xlsx")
    print(f"Total rows  : {len(df)}")
