import json
from pathlib import Path
import sys

from api_utils import send_prompt
from neon_gpt_ontology_generation import ONTOLOGY_CONFIGS

# Allow this script to import the sibling critic when launched from neon-gpt/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def generate_requirements(domain_description, domain_name, persona, keywords, ontology_metrics, model=None):
    prompt = f"""You are a {persona}.

            The ontology domain is:

            DOMAIN NAME:
            {domain_name}

            DOMAIN DESCRIPTION:
            {domain_description}

            KEYWORDS:
            {keywords}

            Use all the keywords, not just a snippet, and your own knowledge
            and domain understanding to generate the ontology requirements
            based on the NeOn methodology.

            The original ontology has:
            {ontology_metrics}

            The NeOn methodology starts by specifying the following ontology
            requirements:

            - The purpose of the ontology
            - The scope of the ontology
            - The target group of the ontology
            - The intended uses
            - The functional requirements
            - The non-functional requirements
        """

    return send_prompt(
        prompt,
        persona,
        "experiment_requirements",
        model=model
    )

def extend_requirements_with_reuse(domain_description, requirements, persona, reuse_example_desc, few_shot_reuse, model=None):
    prompt = f"""
            DOMAIN DESCRIPTION:
            {domain_description}

            ONTOLOGY REQUIREMENTS:
            ###start_requirements###
            {requirements}
            ###end_requirements###

            Based on these ontology specifications developed using the NeOn
            methodology, extend and improve them through ontology reuse principles.

            The ontology should accurately represent the complexity and hierarchical
            structure of the domain. It should be detailed, with well-defined
            hierarchy levels and interconnected relationships between concepts.
            This can be achieved with ontology reuse.
            Reuse refers to utilizing existing ontological knowledge or structures
            as input in the development of new ontologies.
            It allows for more efficient and consistent knowledge representation across applications.
            Reuse the following example to improve the ontology structure from:
            {reuse_example_desc}

            EXAMPLE TRIPLES:
            {few_shot_reuse}
        """

    return send_prompt(
        prompt,
        persona,
        "experiment_requirements_reuse",
        model=model
    )

def generate_cqs(domain_description, requirements, persona, ontology_metrics, few_shot_cqs, model=None):
    prompt = f"""
            DOMAIN DESCRIPTION:
            ###start_domain_description###
            {domain_description}
            ###end_domain_description###

            ONTOLOGY REQUIREMENTS:
            ###start_requirements###
            {requirements}
            ###end_requirements###

            Based on the domain description and ontology requirements above,
            write a list of Competency Questions that the core module of the
            ontology should be able to answer.
            Make the list as complete as possible.
            The original ontology has: {ontology_metrics}
            Make sure that the generated ontology reflects the previous metrics and has a high subclass count;
            if the class count is n, the subclass count should at least be n-1.

            Here are some examples of Competency Questions to guide you: {few_shot_cqs}
        """

    return send_prompt(
        prompt,
        persona,
        "experiment_cqs",
        model=model
    )

def extract_elements(domain_description,cqs,persona,ontology_metrics,few_shot_entity_extraction,model=None):
    prompt = f"""
            DOMAIN DESCRIPTION:
            ###start_domain_description###
            {domain_description}
            ###end_domain_description###

            COMPETENCY QUESTIONS:
            ###start_competency_questions###
            {cqs}
            ###end_competency_questions###

            For each Competency Question, extract the entities, relations (properties), and axioms that must be introduced
            in the ontology.
            A single competency question can help in extracting more than one triple.
            Do this for ALL competency questions, not just a snippet.

            Here are some examples to guide extraction: {few_shot_entity_extraction}
            These examples guide the content only; follow the output format below.

            Preserve CQ provenance in the output. Create one block per input CQ,
            in the original order, copying the complete CQ text verbatim.
            Under each CQ, list its entities, relations (properties), and axioms.
            Do not combine different CQs into a single block. If an element is
            motivated by multiple CQs, repeat it under each relevant CQ.
            Include every CQ, even if a category has no elements; write None
            for that category. Do not invent or paraphrase CQs.

            Include a supporting_passage for every entity, relation, and axiom.
            Copy the shortest sufficient passage verbatim from DOMAIN DESCRIPTION.
            Preserve its original wording; do not paraphrase or invent evidence.
            For relations and axioms, the passage must support the relationship,
            not merely mention the entities involved.
            Use null when no passage explicitly supports the item, including
            items introduced through inference or general domain knowledge.
            Do not use competency questions, examples, or previously generated
            statements as factual evidence. Ontology metrics never justify
            inventing a supporting passage.

            Use this format for each block:
            CQ: <exact input CQ text>
            Entities:
            - <entity>
              supporting_passage: <quoted verbatim passage or null>
            Relations (properties):
            - <relation>
              supporting_passage: <quoted verbatim passage or null>
            Axioms:
            - <axiom>
              supporting_passage: <quoted verbatim passage or null>

            Write each supporting_passage as a double-quoted JSON string or
            literal null, not the string "null". Escape quotes and newlines
            within passage strings. If a category has no items, write None
            without a supporting_passage for that category.

            Put all CQ blocks between ###start_output### and ###end_output###.

            The original ontology has: {ontology_metrics}
            Make sure that the generated ontology reflects the previous metrics 
            and has a high subclass count; if the class count is n, 
            the subclass count should at least be n-1.

            Only classes, properties and axioms; no individuals or instances.
        """

    return send_prompt(
        prompt,
        persona,
        "experiment_elements",
        model=model
    )

def generate_conceptual_model(domain_description,cqs,elements,persona,ontology_metrics,model=None):
    prompt = f"""
            DOMAIN DESCRIPTION:
            ###start_domain_description###
            {domain_description}
            ###end_domain_description###

            COMPETENCY QUESTIONS:
            ###start_competency_questions###
            {cqs}
            ###end_competency_questions###

            EXTRACTED ENTITIES, RELATIONS, AND AXIOMS:
            ###start_elements###
            {elements}
            ###end_elements###

            Considering all the generated entities, relations (properties),
            and axioms, generate a conceptual model expressing the triples of the entities, properties (relations), 
            and axioms, grouped by the exact CQ that motivates them.
            Preserve the CQ-to-element associations in the extracted elements.
            Include every input CQ exactly once, in its original order, and copy
            the complete CQ text verbatim into the "cq" field.
            Include all triples motivated by that CQ in its "triples" array.
            If a triple supports multiple CQs, repeat it under each relevant CQ.
            Use an empty array if no triples are justified for a CQ.
            Do not invent or paraphrase CQs or add unmotivated triples merely
            to meet ontology metrics. Attribute any necessary supporting
            hierarchy or axiom triples to the CQ(s) they help answer.

            Include a supporting_passage for every triple.
            Copy the shortest sufficient passage verbatim from DOMAIN DESCRIPTION.
            Preserve its original wording; do not paraphrase or invent evidence.
            The passage must support the relationship expressed by the complete
            triple, not merely mention the subject and object.
            Use null when no passage explicitly supports the triple, including
            triples introduced through inference or general domain knowledge.
            Do not use competency questions, examples, or previously generated
            statements as factual evidence. Ontology metrics never justify
            inventing a supporting passage.

            Carry forward the corresponding extracted axiom's supporting_passage
            when it supports the complete triple and appears verbatim in DOMAIN
            DESCRIPTION. Otherwise, select a suitable passage from DOMAIN
            DESCRIPTION or use null. Evidence for an entity alone does not
            establish a relationship between entities.

            Return a valid JSON array, with one object per CQ, using this schema:
            [
              {{
                "cq": "<exact input CQ text>",
                "triples": [
                  {{
                    "subject": "<subject name>",
                    "predicate": "<relation name>",
                    "object": "<object name>",
                    "supporting_passage": "<verbatim passage from domain description>"
                  }}
                ]
              }}
            ]

            Each triple must have exactly four keys: "subject", "predicate",
            "object", and "supporting_passage". The first three values must be
            nonempty strings. supporting_passage must be a nonempty string
            containing a verbatim passage from DOMAIN DESCRIPTION, or JSON null.
            Do not write "null" as a string. Use double-quoted JSON keys and strings,
            escape quotes and newlines within strings, and omit trailing commas.
            Use names, not RDF prefixes or URIs. Do not output Turtle,
            @prefix declarations, RDF/OWL syntax, Markdown tables, code fences,
            comments, or explanatory prose.
            Put only the complete JSON array between ###start_output### and
            ###end_output###.

            The original ontology has:
            {ontology_metrics}
            Make sure that the generated ontology reflects the previous metrics 
            and has a high subclass count; if the class count is n, 
            the subclass count should at least be n-1.

            Make sure that your conceptual model is logically consistent and free from common pitfalls 
            (e.g., Wrong inverse relationships, Cycles in a class hierarchy, Multiple domains or ranges, 
            and Wrong transitive relationships).
            
            Only classes, properties and axioms; no individuals or instances.
        """

    return send_prompt(
        prompt,
        persona,
        "experiment_conceptual_model",
        model=model
    )

def run_experiment(
    domain_description,
    requirements=None,
    cqs=None,
    config=None,
    model=None,
    grounding=True,
    grounding_artifacts_dir=None,
    grounding_threshold=0.5,
    grounding_output_path=None,
):
    if config is None:
        raise ValueError("Ontology configuration must be provided.")

    critic = None
    if grounding:
        from grounding_critic.inference import GroundingCritic, save_grounded_model

        # Check/load the local checkpoint before making paid generation calls.
        critic = GroundingCritic(grounding_artifacts_dir, threshold=grounding_threshold)

    persona = config["persona"]
    domain_name = config["domain_name"]
    keywords = config["keywords"]
    ontology_metrics = config["ontology_metrics"]

    # ----------------------------------
    # CASE A: Requirements not supplied
    # ----------------------------------
    if requirements is None:

        print("\n=== Generating requirements ===")

        generated_requirements = generate_requirements(
            domain_description=domain_description,
            domain_name=domain_name,
            persona=persona,
            keywords=keywords,
            ontology_metrics=ontology_metrics,
            model=model
        )

        print("\n=== Extending requirements through reuse ===")

        reused_requirements = extend_requirements_with_reuse(
            domain_description=domain_description,
            requirements=generated_requirements,
            persona=persona,
            reuse_example_desc=config["reuse_example_desc"],
            few_shot_reuse=config["few_shot_reuse"],
            model=model
        )

        requirements = (
            generated_requirements
            + "\n\n"
            + reused_requirements
        )

    # ----------------------------------
    # CASE A/B: CQs not supplied
    # ----------------------------------
    if cqs is None:

        print("\n=== Generating competency questions ===")

        cqs = generate_cqs(
            domain_description=domain_description,
            requirements=requirements,
            persona=persona,
            ontology_metrics=ontology_metrics,
            few_shot_cqs=config["few_shot_cqs"],
            model=model
        )

    # ----------------------------------
    # ALWAYS: extract elements
    # ----------------------------------

    print("\n=== Extracting elements ===")

    elements = extract_elements(
        domain_description=domain_description,
        cqs=cqs,
        persona=persona,
        ontology_metrics=ontology_metrics,
        few_shot_entity_extraction=
        config["few_shot_entity_extraction"],
        model=model
    )

    # ----------------------------------
    # ALWAYS: conceptual model
    # ----------------------------------

    print("\n=== Generating conceptual model ===")

    conceptual_model = generate_conceptual_model(
        domain_description=domain_description,
        cqs=cqs,
        elements=elements,
        persona=persona,
        ontology_metrics=ontology_metrics,
        model=model
    )

    grounded_conceptual_model = None
    grounded_path = None
    if critic is not None:
        print("\n=== Scoring CQ/triple grounding ===")
        grounded_conceptual_model = critic.annotate(conceptual_model)
        grounded_path = save_grounded_model(
            grounded_conceptual_model,
            grounding_output_path or Path("outputs") / "experiment_conceptual_model_grounded.json",
        )
        print(f"Saved grounded conceptual model to {grounded_path}")

    return {
        "requirements": requirements,
        "cqs": cqs,
        "elements": elements,
        "conceptual_model": conceptual_model,
        "grounded_conceptual_model": grounded_conceptual_model,
        "grounded_conceptual_model_path": str(grounded_path) if grounded_path is not None else None,
    }

if __name__ == "__main__":

    config = ONTOLOGY_CONFIGS["GeothermalEnergy"]

    # Case A
    result = run_experiment(
        domain_description=config["domain_description"],
        config=config,
        model="deepseek/deepseek-v3.2-exp",
        grounding=False,
    )

    # Load requirements generated during Case A
    with open("outputs/Case_A/DeepSeek_GeoThermal_requirements_A.txt","r",encoding="utf-8") as f:
        generated_requirements = f.read()
    
    with open("outputs/Case_A/DeepSeek_GeoThermal_requirements_reuse_A.txt","r",encoding="utf-8") as f:
        reused_requirements = f.read()

    supplied_requirements = (generated_requirements+ "\n\n"+ reused_requirements)

    with open("outputs/Case_A/DeepSeek_GeoThermal_cqs_A.txt","r",encoding="utf-8") as f:
        supplied_cqs = f.read()

    # Case B
    '''result = run_experiment(
        domain_description=config["domain_description"],
        requirements=supplied_requirements,
        config=config, 
        model="deepseek/deepseek-v3.2-exp"
    )'''

    # Case C
    '''result = run_experiment(
        domain_description=config["domain_description"],
        requirements=supplied_requirements,
        cqs=supplied_cqs,
        config=config,
        model="deepseek/deepseek-v3.2-exp"
    )'''

    print("\n\n========== FINAL CONCEPTUAL MODEL ==========\n")
    if result["grounded_conceptual_model"] is not None:
        print(json.dumps(result["grounded_conceptual_model"], indent=2, ensure_ascii=False))
    else:
        print(result["conceptual_model"])
