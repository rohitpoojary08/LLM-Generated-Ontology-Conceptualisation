#!/usr/bin/env python3
"""Build ODRL 2.2 scoping-positive candidates and a relation-focused pilot.
pip install rdflib lxml numpy scikit-learn
Optional: pip install sentence-transformers (for --retriever sentence-transformer)
Run: python build_odrl_scoping_dataset.py --input-dir ./odrl_inputs --output-dir ./out
Only subject/predicate/object and source_passage are critic inputs; label is target.
All other fields are for auditing. No reasoning or claim of RDF entailment is made
for projected class-level relations. The curated list is deliberately explicit.
"""
import argparse, csv, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from lxml import html
from rdflib import Graph, Namespace, URIRef, BNode, Literal, RDF, RDFS, OWL
from rdflib.namespace import SKOS
from rdflib.compare import to_canonical_graph
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

ODRL = Namespace("http://www.w3.org/ns/odrl/2/")
MODEL = "https://www.w3.org/TR/odrl-model/"
VOCAB = "https://www.w3.org/TR/odrl-vocab/"
FILES = ["ODRL22.ttl", "ODRL Information Model 2.2.html", "ODRL Vocabulary & Expression 2.2.html"]
ABSTRACT = {"relation", "function", "failure", "operand"}
# Explicit prose mappings with section and substring anchors. These are curated
# conceptual relations, not asserted RDF triples or automatic NLP extraction.
# Anchor is checked against the uploaded HTML on every run.
CURATED = [
 ("Offer","assigner","Party","policy-offer","MUST have one assigner property value"),
 ("Agreement","assigner","Party","policy-agreement","MUST have one assigner property value"),
 ("Agreement","assignee","Party","policy-agreement","MUST have one assignee property value"),
 ("Permission","target","Asset","permission","MUST have one target property value"),
 ("Prohibition","target","Asset","prohibition","MUST have one target property value"),
 ("Duty","target","Asset","duty","MAY have none or one target property"),
 ("Permission","assigner","Party","permission","assigner and/or assignee"),
 ("Permission","assignee","Party","permission","assigner and/or assignee"),
 ("Prohibition","assigner","Party","prohibition","assigner and/or assignee"),
 ("Prohibition","assignee","Party","prohibition","assigner and/or assignee"),
 ("Duty","assigner","Party","duty","assigner and/or assignee"),
 ("Duty","assignee","Party","duty","assigner and/or assignee"),
 ("Action","operatesOn","Asset","action","operation that can be exercised on an Asset"),
 ("Permission","permits","Action","action","permitted to be exercised"),
 ("Prohibition","disallows","Action","prohibition","A Prohibition disallows an action"),
 ("Duty","requires","Action","duty","A Duty is the obligation to exercise an action"),
 ("Party","performs","Action","party","The Party performs"),
 ("Permission","action","Action","action","permitted to be exercised"),
 ("Prohibition","action","Action","action","When related to a Prohibition"),
 ("Duty","action","Action","action","When related to a Duty"),
 ("Party","issues","Rule","function","Party that is issuing the Rule"),
 ("Party","receives","Rule","function","Party that is the recipient"),
 ("Asset","partOf","AssetCollection","asset","to identify the AssetCollection that this Asset"),
 ("Party","partOf","PartyCollection","party","to identify the PartyCollection that this Party"),
 ("AssetCollection","contains","Asset","asset","representing a set of member resources"),
 ("PartyCollection","contains","Party","party","representing a set of member entities"),
 ("Constraint","leftOperand","LeftOperand","constraint-class","one leftOperand property value"),
 ("Constraint","rightOperand","RightOperand","constraint-class","one rightOperand property value"),
 ("LogicalConstraint","combines","Constraint","constraint-logical","compare two or more operands"),
 ("LogicalConstraint","and","Constraint","constraint-logical","and - all of the Constraints"),
 ("LogicalConstraint","or","Constraint","constraint-logical","or - at least one of the Constraints"),
 ("LogicalConstraint","xone","Constraint","constraint-logical","xone - only one"),
 ("Policy","inheritsRulesFrom","Policy","inheritance","may inherit all the atomic Rules"),
 ("Policy","conformsTo","Profile","policy","to identify the ODRL Profile"),
 ("Permission","requiresFulfilmentOf","Duty","duty-perm","A Duty MAY be specified as a pre-condition"),
 ("Prohibition","requiresRemedy","Duty","duty-prohib","agreed Duty that MUST be fulfilled"),
 ("Duty","requiresConsequence","Duty","duty-conseq","all consequence Duties MUST also be fulfilled"),
 ("Action","isRefinedBy","Constraint","constraint-action","narrows the semantics of the Action"),
 ("AssetCollection","isRefinedBy","Constraint","constraint-asset","refinement context under which"),
 ("PartyCollection","isRefinedBy","Constraint","constraint-party","refinement context under which"),
 ("Permission","constraint","Constraint","constraint-rule","such as a Permission, Prohibition, or Duty"),
 ("Prohibition","constraint","Constraint","constraint-rule","such as a Permission, Prohibition, or Duty"),
 ("Duty","constraint","Constraint","constraint-rule","such as a Permission, Prohibition, or Duty"),
]
def ws(s): return " ".join(s.split())
def local(x):
    s=str(x)
    if s.startswith(str(ODRL)): return s[len(str(ODRL)):]
    for ns,prefix in [(RDF,"rdf"),(RDFS,"rdfs"),(OWL,"owl"),(SKOS,"skos")]:
        if s.startswith(str(ns)): return prefix+":"+s[len(str(ns)):]
    if s.startswith("http://www.w3.org/2001/XMLSchema#"): return "xsd:"+s.split("#")[-1]
    if s.startswith("http://schema.org/"): return "schema:"+s.rsplit("/",1)[-1]
    return s
def native(x): return isinstance(x,URIRef) and str(x).startswith(str(ODRL)) and local(x) and not local(x).startswith("#")
def write_csv(path, rows, fields=None):
    fields=fields or list(rows[0])
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def prose_blocks(doc, sections, url):
    # Keep only natural language paragraphs, definitions, and leaf list items.
    # Exclude tables, code examples, figures, headings, bibliography, navigation.
    blocks=[]
    for sid in sections:
        root=doc.xpath("//section[@id=$id]",id=sid)[0]
        for e in root.xpath(".//p|.//li|.//dd"):
            a=list(e.iterancestors())
            if any(x.tag in {"table","pre","figure","nav","script","style","li","dd"} for x in a): continue
            if any(x.get("id") in {"conformance","terminology"} for x in a): continue
            if any("example" in (x.get("class") or "").split() for x in a): continue
            if e.tag in {"li","dd"} and e.xpath(".//p|.//li|.//dd"): continue
            t=ws(e.text_content())
            if len(t.split())<8 or t=="This section is non-normative.": continue
            # Remove schema-style property/cardinality sentences, even when HTML
            # renders them as lists rather than tables. Keep narrative semantics.
            if re.search(r"\b(?:must|may|should) (?:not )?have\b.{0,130}\bproperty values?\b",t,re.I): continue
            if re.search(r"\bhas the following (?:properties|subclasses?|additional property semantics)\b",t,re.I): continue
            if re.search(r"\bclass is a subclass of, and inherits all the properties from\b",t,re.I): continue
            if re.match(r"^(Parent class|Domain|Range|Identifier|Label|In Range Of|Properties):",t,re.I): continue
            sec=next((x.get("id") for x in a if x.tag=="section" and x.get("id")),sid)
            blocks.append((t,url+"#"+sec))
    return blocks

def chunk_blocks(blocks, size=240, overlap=50, full_limit=700):
    # Windows of whitespace words, not tokenizer tokens. No cross-document windows.
    # Retain exact words and section provenance. Never use candidate labels here.
    chunks=[]
    bydoc=defaultdict(list)
    for t,u in blocks: bydoc[u.split("#")[0]].append((t,u))
    total=sum(len(t.split()) for t,u in blocks)
    if total<=full_limit:
        return [{"chunk_id":"C001","text":"\n\n".join(t for t,u in blocks),
                 "source_urls":" | ".join(dict.fromkeys(u for t,u in blocks)),"word_start":0,"word_end":total}]
    for document,group in bydoc.items():
        tokens=[]; urls=[]; boundaries=[0]
        for t,u in group:
            # Preserve sentence boundaries when practical. Regex approximates
            # sentence segmentation; source words themselves are never rewritten.
            for sentence in re.split(r"(?<=[.!?])\s+",t):
                w=sentence.split()
                if not w: continue
                tokens.extend(w); urls.extend([u]*len(w))
                boundaries.append(len(tokens))
        start=0
        while start<len(tokens):
            end=max((b for b in boundaries if start<b<=start+size), default=min(start+size,len(tokens)))
            if end-start<size//2 and end<len(tokens):
                end=min(start+size,len(tokens))
            chunks.append({"chunk_id":f"C{len(chunks)+1:03d}","text":" ".join(tokens[start:end]),
               "source_urls":" | ".join(dict.fromkeys(urls[start:end])),"word_start":start,"word_end":end})
            if end==len(tokens): break
            target=max(start+1,end-overlap)
            next_start=max((b for b in boundaries if start<b<=target),default=target)
            start=next_start
    return chunks

def split_camel(text):
    # Split camel case for query matching without modifying context text.
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])"," ",text).replace("_"," ")

def retrieve(chunks, candidates, method, k=3):
    docs=[c["text"] for c in chunks]
    queries=[split_camel(" ".join(t)) for t in candidates]
    if len(chunks)==1:
        return [(list(range(1)),[1.0]) for q in queries]
    v=TfidfVectorizer(stop_words="english",ngram_range=(1,2),sublinear_tf=True)
    X=v.fit_transform([split_camel(d) for d in docs]); Q=v.transform(queries)
    lex=(Q@X.T).toarray()
    if method=="sentence-transformer":
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        dense=model.encode(docs,normalize_embeddings=True)
        query=model.encode(queries,normalize_embeddings=True)
        sem=query@dense.T
    else:
        svd=TruncatedSVD(n_components=min(32,X.shape[0]-1,X.shape[1]-1),random_state=42)
        dense=normalize(svd.fit_transform(X)); query=normalize(svd.transform(Q))
        sem=query@dense.T
    # Single ranking, no iterative/adaptive query or per-entity lookup.
    score=0.5*lex+0.5*sem
    out=[]
    for row in score:
        order=sorted(range(len(row)),key=lambda i:(-row[i],i))
        # Avoid retrieving two almost-identical overlapping windows where possible.
        selected=[]
        for i in order:
            if len(selected)>=k: break
            if any(chunks[i]["source_urls"].split("#")[0]==chunks[j]["source_urls"].split("#")[0] and
                   max(chunks[i]["word_start"],chunks[j]["word_start"])<min(chunks[i]["word_end"],chunks[j]["word_end"])
                   for j in selected): continue
            selected.append(i)
        selected+=( [i for i in order if i not in selected][:k-len(selected)] )
        out.append((selected,[round(float(row[i]),6) for i in selected]))
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input-dir",type=Path,required=True); ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--retriever",choices=["lsa","sentence-transformer"],default="lsa")
    args=ap.parse_args(); inp=args.input_dir; out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    g=to_canonical_graph(Graph().parse(inp/FILES[0],format="turtle"))
    model=html.parse(str(inp/FILES[1])); vocab=html.parse(str(inp/FILES[2]))
    dep=set(g.subjects(OWL.deprecated,Literal(True)))
    classes={s for s in g.subjects(RDF.type,OWL.Class) if native(s) and s not in dep}
    def union(x):
        if isinstance(x,URIRef): return [x]
        h=g.value(x,OWL.unionOf)
        return list(g.items(h)) if h else []
    def fmt(x):
        if isinstance(x,BNode):
            vals=union(x)
            return "unionOf("+", ".join(sorted(local(z) for z in vals))+")" if vals else "_:"+str(x)
        return local(x)
    def ax(s,p,o): return f"({fmt(s)}, {fmt(p)}, {fmt(o)})"
    def definition(x):
        return ws(str(g.value(x,SKOS.definition) or ""))
    candidates={}; exclusion=[]
    def add(s,p,o,typ,method,prov,evidence="",url="",uri=""):
        key=(s,p,o)
        if key in candidates:
            r=candidates[key]
            if method not in r["extraction_method"].split(" | "): r["extraction_method"]+=" | "+method
            if prov not in r["axiom_provenance"]: r["axiom_provenance"]+=" | "+prov
            if evidence and evidence not in r["provenance_text"]: r["provenance_text"]+=" | "+evidence
            if url and url not in r["provenance_url"]: r["provenance_url"]+=" | "+url
            return
        candidates[key]={"subject":s,"predicate":p,"object":o,"triple_type":typ,"extraction_method":method,
                         "axiom_provenance":prov,"provenance_text":evidence,"provenance_url":url,"ontology_uri":uri,
                         "review_status":"candidate_positive"}
    def exclude(s,p,o,why): exclusion.append({"subject":fmt(s),"predicate":fmt(p),"object":fmt(o),"reason":why})
    # Raw ontology triple inventory with a mutually exclusive disposition.
    # Distinguish declarations, taxonomy, property schema and actual action links.
    raw=[]
    for s,p,o in sorted(g,key=lambda t:tuple(map(str,t))):
        reason="annotation_or_structural_metadata"
        if s in dep or o in dep or p in dep or (isinstance(o,BNode) and any(x in dep for x in union(o))):
            reason="deprecated_term"
        elif not native(s): reason="external_or_blank_subject"
        elif p==RDF.type and o==OWL.Class and s in classes:
            add(local(s),"type","Class","type","asserted_class_declaration",ax(s,p,o),definition(s),VOCAB+"#term-"+local(s),str(s)); reason="candidate"
        elif p==RDFS.subClassOf and isinstance(o,URIRef) and o in classes and s in classes:
            add(local(s),"subClassOf",local(o),"subclass","asserted_subclass",ax(s,p,o),definition(s),VOCAB+"#term-"+local(s),str(s)); reason="candidate"
        elif p==RDFS.subClassOf: reason="external_or_complex_superclass"
        elif p in (RDFS.domain,RDFS.range):
            if not union(o): reason="unsupported_class_expression"
            else:
                add(local(s),"domain" if p==RDFS.domain else "range",fmt(o),"domain_range","asserted_schema_axiom",ax(s,p,o),definition(s),VOCAB+"#term-"+local(s),str(s)); reason="candidate"
        elif p in (ODRL.includedIn,ODRL.implies) and native(o):
            add(local(s),local(p),local(o),"action_relation","asserted_individual_relation",ax(s,p,o),definition(s),VOCAB+"#term-"+local(s),str(s)); reason="candidate"
        elif p==RDF.type and native(o): reason="controlled_vocabulary_membership_not_class_declaration"
        elif p==RDFS.subPropertyOf: reason="property_taxonomy_not_pilot_target"
        raw.append({"subject":fmt(s),"predicate":fmt(p),"object":fmt(o),"disposition":reason})
    # Class-level conceptual projection; preserve union expressions in provenance.
    props=sorted(set(g.subjects(RDF.type,OWL.ObjectProperty)),key=str)
    for prop in props:
        if not native(prop) or prop in dep: continue
        ds=list(g.objects(prop,RDFS.domain)); rs=list(g.objects(prop,RDFS.range))
        if local(prop) in ABSTRACT:
            exclude(prop,RDFS.domain,ds[0] if ds else prop,"abstract_property_not_projected"); continue
        if len(ds)!=1 or len(rs)!=1:
            exclude(prop,RDFS.domain,ds[0] if ds else prop,"missing_or_multiple_explicit_domain_range"); continue
        d,r=ds[0],rs[0]
        if local(prop)=="partOf":
            pairs=[(ODRL.Asset,ODRL.AssetCollection),(ODRL.Party,ODRL.PartyCollection)]
        else: pairs=[(a,b) for a in union(d) for b in union(r)]
        for a,b in pairs:
            if a not in classes or b not in classes:
                exclude(a,prop,b,"external_deprecated_or_nonclass_endpoint"); continue
            add(local(a),local(prop),local(b),"domain_relation","domain_range_projection",
                ax(prop,RDFS.domain,d)+"; "+ax(prop,RDFS.range,r),
                definition(prop),VOCAB+"#term-"+local(prop),str(prop))
    # Curated natural-language model relations: verify anchors exactly, preserve evidence.
    for s,p,o,sid,anchor in CURATED:
        sec=model.xpath("//section[@id=$id]",id=sid)[0]
        blocks=[ws(x.text_content()) for x in sec.xpath("./p|./ul/li|./ol/li|./div/p")]
        hit=next((b for b in blocks if anchor.lower() in b.lower()),None)
        if not hit:
            exclusion.append({"subject":s,"predicate":p,"object":o,"reason":"curated_anchor_not_found:"+sid}); continue
        add(s,p,o,"domain_relation","curated_model_prose","not asserted as a triple; model section "+sid,hit,MODEL+"#"+sid)
    # Domain context is independent of extraction evidence. The model body is
    # primary; use vocabulary introduction only, never vocabulary entity cards.
    blocks=prose_blocks(model,["abstract","intro","infoModel","profile","privacyConsiderations"],MODEL)
    blocks+=prose_blocks(vocab,["abstract","introduction"],VOCAB)
    if not blocks: raise RuntimeError("No source text parsed")
    chunks=chunk_blocks(blocks)
    write_csv(out/"ODRL_context_chunks.csv",chunks)
    (out/"ODRL_natural_language_domain.txt").write_text("\n\n".join(t for t,u in blocks),encoding="utf-8")
    keys=sorted(candidates); results=retrieve(chunks,keys,args.retriever)
    rows=[]
    for key,(idx,scores) in zip(keys,results):
        r=candidates[key]
        r.update(record_id="ODRL-"+hashlib.sha256("\x1f".join(key).encode()).hexdigest()[:12],
                 source="ODRL 2.2",label=1,triple="("+", ".join(key)+")",
                 source_passage="\n\n".join(chunks[i]["text"] for i in idx),
                 passage_ids=" | ".join(chunks[i]["chunk_id"] for i in idx),
                 source_urls=" | ".join(dict.fromkeys(u for i in idx for u in chunks[i]["source_urls"].split(" | "))),
                 retrieval_method="full_description" if len(chunks)==1 else "tfidf+"+args.retriever+" cosine, single-stage top3",
                 retrieval_scores=json.dumps(scores),context_available=1)
        rows.append(r)
    # Relation-focused pilot: all conceptual relations, representative taxonomy,
    # cap repeated includedIn edges and declarations. Domain/range stay separate.
    # All remaining eligible rows remain in full pool, not negative labels.
    chosen_actions={"play","reproduce","distribute","display","modify","print","sell","give","derive","translate","extract","watermark"}
    chosen_types={"Policy","Asset","Action","Rule","Party","Constraint","Permission","Prohibition","Duty","LogicalConstraint"}
    chosen_props={"permission","prohibition","target","duty","assigner","constraint"}
    for r in rows:
        t=r["triple_type"]
        redundant_predicates={"isRefinedBy","inheritsRulesFrom","requiresFulfilmentOf","requiresRemedy","requiresConsequence"}
        keep=(t in {"domain_relation","subclass"} or t=="action_relation" and r["subject"] in chosen_actions or
              t=="type" and r["subject"] in chosen_types or t=="domain_range" and r["subject"] in chosen_props)
        if r["predicate"] in redundant_predicates: keep=False
        r["pilot_selected"]=int(keep)
        r["selection_reason"]="relation-focused pilot" if keep else "held out to limit repetitive schema/action patterns or synonymous relations"
    fields=["record_id","source","subject","predicate","object","triple","source_passage","label","triple_type",
            "extraction_method","passage_ids","source_urls","retrieval_method","retrieval_scores","context_available",
            "axiom_provenance","provenance_text","provenance_url","ontology_uri","review_status","pilot_selected","selection_reason"]
    pilot=[r for r in rows if r["pilot_selected"]]
    write_csv(out/"ODRL_positive_training_dataset.csv",pilot,fields)
    write_csv(out/"ODRL_model_inputs.csv",pilot,["record_id","subject","predicate","object","triple","source_passage","label"])
    write_csv(out/"ODRL_full_candidate_pool.csv",rows,fields)
    write_csv(out/"ODRL_raw_axiom_audit.csv",raw)
    write_csv(out/"ODRL_projection_exclusions.csv",exclusion,["subject","predicate","object","reason"])
    stats={"input_sha256":{f:hashlib.sha256((inp/f).read_bytes()).hexdigest() for f in FILES},
           "rdf_statements":len(g),"deprecated_entities":len(dep),"owl_restrictions":len(list(g.subjects(RDF.type,OWL.Restriction))),
           "raw_disposition":dict(Counter(r["disposition"] for r in raw)),
           "projection_or_curated_exclusions":dict(Counter(r["reason"] for r in exclusion)),
           "full_pool":len(rows),"full_pool_types":dict(Counter(r["triple_type"] for r in rows)),
           "pilot_count":len(pilot),"pilot_types":dict(Counter(r["triple_type"] for r in pilot)),
           "held_out_count":len(rows)-len(pilot),"missing_context":sum(not r["source_passage"] for r in rows),
           "excluded_for_missing_context":0,"chunks":len(chunks),"words":sum(len(t.split()) for t,u in blocks),
           "retriever":args.retriever,"curated_prose_mappings":len(CURATED)}
    (out/"ODRL_extraction_statistics.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    assert len(set(r["triple"] for r in rows))==len(rows)
    assert all(r["source_passage"] and r["label"]==1 for r in rows)
    assert all(r["source_passage"]=="\n\n".join(next(c["text"] for c in chunks if c["chunk_id"]==i) for i in r["passage_ids"].split(" | ")) for r in rows)
    print(json.dumps(stats,indent=2))
if __name__=="__main__": main()
