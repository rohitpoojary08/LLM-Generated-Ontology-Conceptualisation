# ODRL 2.2: revised positive scoping dataset

## Research objective
The intended label (1) means that the candidate conceptual triple is relevant to digital rights, permissions, prohibitions, obligations, constraints and related policies within the ODRL domain. It does not mean that the retrieved text logically entails the triple. Grounding against competency questions is a separate task. These are candidate positives, not independently human-adjudicated gold labels.

## Inputs
Use the exact previously supplied ODRL22.ttl, ODRL Information Model 2.2.html, and ODRL Vocabulary & Expression 2.2.html. Input SHA-256 values are in the statistics file. Sources: https://www.w3.org/TR/odrl-model/ and https://www.w3.org/TR/odrl-vocab/. The source passages preserve original words; HTML and whitespace are normalized, and omitted blocks are not reconstructed or paraphrased.

## Extraction and selection
1. Parse the TTL with RDFLib and canonicalize blank nodes. Exclude deprecated terms, external/blank subjects, structural or annotation triples, controlled-vocabulary type memberships, and property taxonomy from the pilot candidate extraction. Keep explicit native OWL class declarations, named native subclass axioms, separate domain/range axioms (union expressions preserved), and actual active includedIn/implies relations. Raw audit records the disposition of all parsed RDF statements, including those that do not represent conceptual triples.
2. For native active non-abstract object properties having one explicit domain and range, construct conceptual class-to-class projections. Expand union members as possible typing alternatives, not mandatory connections or RDF assertions. Explicitly restrict partOf to Asset–AssetCollection and Party–PartyCollection. Do not infer a missing range, assume inherited domains, or expand external/complex classes. The source file contains zero owl:Restriction nodes, so no OWL restriction extraction was performed for this ontology.
3. Add a curated list of 43 model-prose mappings (some duplicate projections); the code validates each section and substring against the original HTML. These are hand-designed conceptual mappings, not automatically mined RDF or guaranteed logical entailments. Preserve evidence in provenance fields, not the critic's input.
4. Deduplicate by (subject, predicate, object) and retain multiple extraction methods when they agree. The 214 unique candidates are a pool. The pilot selects 115, keeping 69 class-level relational triples, 12 action relationships, 12 subclass, 10 class declarations and 12 separate domain/range axioms. The 99 remaining candidates are retained for future selection, not labelled negative. Selection is deterministic with explicit lists of types, actions and property pairs; some near-synonymous prose relations are held out. The distribution is a pragmatic initial design and not yet calibrated to the empirical NeOn-GPT triple-type distribution.

## Domain context and retrieval
The Information Model narrative is the primary corpus (abstract, introduction, information model, profiles, privacy), with the Vocabulary introduction/abstract as supplementary domain context. The ontology term-card definitions are retained only as provenance. This corpus is a proxy for the original domain description because ODRL is a published ontology, rather than a raw pre-ontology requirements document. Exclude tables, code blocks, figures, headings, navigation, formal metadata and schema-style cardinality lists. Original prose can still name ontology concepts and explain their semantics. The filter does not guarantee removal of every normative or ontology-specific phrase.

For short descriptions use the complete cleaned description if it is <=700 whitespace words. For longer descriptions, create overlapping windows of about 240 whitespace words and 50 words overlap, preferring sentence boundaries, without crossing documents. Word limits are not model-token counts; validate against the actual critic tokenizer and context window before training. The resulting ODRL corpus has 7,763 words, 46 chunks.

Use a single retrieval iteration, candidate query = subject + predicate + object (camel-case splitting), score = 0.5 TF-IDF cosine similarity + 0.5 latent semantic analysis (32-dimensional truncated SVD, fixed seed 42) cosine similarity. Select three ranked passages, preferring non-overlapping windows; no adaptive query expansion, no gold passage selection, no filtering using the label. The actual run uses locally fitted LSA embeddings rather than pretrained Sentence Transformer embeddings. An optional --retriever sentence-transformer switches the semantic component to all-MiniLM-L6-v2, which was not executed here and requires the package/model to be available. Choose one mode for both positive and negative construction and for inference. Fit the LSA model on the intended domain context, not candidate labels (for a new domain, fit on its own context). The mode has not been validated against an embedding retrieval benchmark.

The 115 pilot records have nonempty retrieved context (94 unique context combinations); no candidate was rejected for missing context. This is mechanically ensured by top-k retrieval from a nonempty corpus and does not demonstrate that every passage is sufficiently informative. Similarity is recorded for auditing but is not the scope label. No arbitrary relevance threshold or negative label on missing passage is used. Manually inspect context adequacy and scope before using as gold training data. Original NeOn-GPT supporting_passage can remain null; run independent context retrieval on the original domain description at inference. Do not use ontology URI, provenance, extraction method, source identity, retrieval scores, or review status as critic inputs. Group train/validation/test by domain or related concept families to avoid leakage; do not treat held-out candidates as independent ontology test data.

## Files
- ODRL_positive_training_dataset.csv: selected pilot positives with context and audit fields.
- ODRL_model_inputs.csv: compact training input/target view (ID, subject, predicate, object, triple, source_passage, label). Feed only triple and source_passage as features.
- ODRL_full_candidate_pool.csv: all unique candidates, including the held-out rows.
- ODRL_context_chunks.csv: exact text of each chunk and section URL(s); word offsets are document-local within the cleaned corpus.
- ODRL_natural_language_domain.txt: cleaned source corpus, not a substitute for the complete unmodified HTML documents.
- ODRL_raw_axiom_audit.csv: 2,157 raw statements with mutually exclusive dispositions. The 138 candidate-disposition statements are distinct RDF statements, not the number of projected or prose triples.
- ODRL_projection_exclusions.csv: 20 projection-level exclusions (16 missing or multiple explicit domain/range, four abstract properties). These are not 20 positives rejected due to missing text.
- ODRL_extraction_statistics.json: counts, input hashes and retrieval settings.
- build_odrl_scoping_dataset.py: executable script actually used to generate these results.

## Reproduction
From the extracted bundle directory:
```bash
python -m pip install -r requirements.txt
python build_odrl_scoping_dataset.py --input-dir odrl_inputs --output-dir regenerated
```
This run used Python 3.12.16, RDFLib 7.6.0, lxml 6.1.1, numpy 2.3.5, sklearn 1.8.0. The script was run twice against the original inputs; pilot and full candidate pool CSVs were byte-identical on this environment. All label=1, triples unique, source_passage nonempty, and each chunk checked as a contiguous substring of the whitespace-normalized cleaned corpus. The RDF audit totals reconcile. No independent expert scope validation or comparison across experimental domains has yet been performed.
