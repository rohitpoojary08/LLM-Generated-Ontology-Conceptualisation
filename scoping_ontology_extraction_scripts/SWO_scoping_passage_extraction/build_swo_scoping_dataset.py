#!/usr/bin/env python3
"""SWO 2023-03-05 graph extraction and relation-focused scoping pilot.
Run: python build_swo_scoping_dataset.py --input-dir swo_inputs --output-dir regenerated
Only triple and source_passage are critic features. All other data are audit fields.
"""
import argparse,csv,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache
import numpy as np
from lxml import html
from rdflib import Graph,URIRef,BNode,Literal,RDF,RDFS,OWL,Namespace
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
PAPER="The Software Ontology (SWO).html"
URL="https://pmc.ncbi.nlm.nih.gov/articles/PMC4098953/"
LIC="https://github.com/allysonlister/swo/blob/master/LicenceHierarchy.md"
README="https://github.com/allysonlister/swo"
FILES=["swo-non-classified.txt","swo-base.txt",PAPER,"LicenceHierarchy.txt","README.txt"]
# Curated conceptual relations from source prose, not inferred RDF facts.
# No candidate-directed selection of the scoping passages.
CURATED=[
("Software","hasSpecifiedDataInput","Data","sec12","links a software to its input data"),
("Software","hasSpecifiedDataOutput","Data","sec12","links software to its output data"),
("Software","implements","Algorithm","sec12","algorithms which a piece of software implements"),
("Software","isExecutedIn","InformationProcessing","sec12","information processing class in which it is executed"),
("Software","hasVersion","VersionName","sec12","Software can have a version"),
("Software","hasInterface","SoftwareInterface","sec12","related to software by the property has interface"),
("Software","isEncodedIn","ProgrammingLanguage","sec12","Software is encoded within a programming language"),
("Software","hasLicense","SoftwareLicense","licence","software can be related to the licences"),
("SoftwareLicense","hasClause","LicenseClause","sec12","Software licenses are described in terms of license clause classes"),
("LicenseClause","specifies","DistributionConstraint","licence","Attribution, cost and distribution"),
("LicenseClause","specifies","AttributionRequirement","licence","Attribution, cost and distribution"),
("LicenseClause","specifies","CostRequirement","licence","Attribution, cost and distribution"),
("SoftwareLicense","isDevelopedBy","Organization","licence","organization that developed them"),
("Software","isDevelopedBy","Organization","sec12","Organizations involved in developing or publishing software"),
("Software","isPublishedBy","Organization","sec12","Organizations involved in developing or publishing software"),
("Software","hasDocumentation","DocumentationLocation","sec12","documentation locations to software with has documentation"),
("Software","hasWebsiteHomepage","Homepage","sec12","homepage for software has website homepage"),
("Software","hasDownloadLocation","DownloadURL","sec12","a download URL with has download location"),
("Data","hasFormatSpecification","DataFormatSpecification","sec12","Data format is separated from the data itself"),
("ImageData","hasFormatSpecification","ImageFormat","sec12","image data"),
("SoftwareSuite","hasPart","Software","sec12","property has part to relate the software components"),
("VersionName","directlyFollowedBy","VersionName","sec12","directly followed by and directly preceded by"),
("VersionName","directlyPrecededBy","VersionName","sec12","directly followed by and directly preceded by"),
("Software","supportsPlatform","Platform","sec19","supported platform"),
("Software","hasMaturity","SoftwareMaturity","sec19","software maturity"),
("Software","hasCost","Cost","sec19","license and cost"),
("MicrosoftExcel2007","acceptsInputFormat","XLS","sec12","XLS spreadsheet format"),
("MicrosoftExcel2007","acceptsInputFormat","TabDelimitedFormat","sec12","tab delimited format"),
("MicrosoftExcel2007","producesOutputFormat","XLS","sec12","Excel is also specified as inputting and outputting"),
("MicrosoftExcel2007","hasInterface","GraphicalUserInterface","sec12","It has a graphical user interface"),
("MicrosoftExcel2007","hasLicense","ProprietaryCommercialSoftwareLicense","sec12","It has a proprietary commercial license"),
("MicrosoftExcel2007","isPublishedBy","Microsoft","sec12","developed and published by Microsoft"),
("MicrosoftExcel2007","isDevelopedBy","Microsoft","sec12","developed and published by Microsoft"),
("MicrosoftExcel2007","isExecutedIn","SpreadsheetEditing","sec12","Excel can be used to edit spreadsheets"),
("BLAST2.2.26","hasSpecifiedDataInput","DNASequenceData","sec12","DNA sequence data in FASTA format"),
("BLAST2.2.26","acceptsInputFormat","FASTA","sec12","DNA sequence data in FASTA format"),
("BLAST2.2.26","acceptsInputFormat","GenBank","sec12","or in GenBank format"),
("BLAST2.2.26","hasInterface","CommandLineInterface","sec12","command line interface and web based"),
("BLAST2.2.26","hasInterface","WebUserInterface","sec12","command line interface and web based"),
("BLAST2.2.26","isDevelopedBy","NIH","sec12","This version is developed by the NIH"),
("BLAST2.2.26","isExecutedIn","MultipleSequenceAlignment","sec12","Blast can be used to perform multiple sequence alignment"),
("BLAST2.2.26","isExecutedIn","PairwiseSequenceAlignment","sec12","perform pairwise sequence alignment"),
("Software","consumes","Data","sec24","the data it consumes and produces"),
("Software","produces","Data","sec24","the data it consumes and produces"),
]
def ws(x):return " ".join(x.split())
def camel(x,lower=False):
 # Keep names readable and deterministic; raw URI and source labels in provenance.
 parts=re.findall(r"[^\W_]+(?:[.][0-9]+)*",str(x),flags=re.U)
 if not parts:return str(x)
 v="".join(p[:1].upper()+p[1:] for p in parts)
 return v[:1].lower()+v[1:] if lower else v
def native(x):
 return isinstance(x,URIRef) and str(x).startswith(("http://www.ebi.ac.uk/swo/","http://www.ebi.ac.uk/efo/swo/")) and ("SWO_" in str(x) or str(x).endswith("/has_license"))
def write_csv(path,rows,fields=None):
 fields=fields or list(rows[0])
 with path.open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
def get_blocks(inp):
 d=html.parse(str(inp/PAPER));blocks=[];bysec=defaultdict(list)
 for sid in ["abstract1","sec5","sec10","sec24"]:
  root=d.xpath('//*[@id=$id]',id=sid)[0]
  for e in root.xpath('.//p|.//li'):
   if any(a.tag in ('table','figure','li','pre','code') or 'xbox' in (a.get('class') or '').split() for a in e.iterancestors()):continue
   if e.tag=='li' and e.xpath('.//p|.//li'):continue
   t=ws(e.text_content())
   if not t:continue
   for sc in e.iterancestors('section'):
    if sc.get('id'):bysec[sc.get('id')].append(t)
   # Exclude formal axiom strings, inventory, figure/table captions, article boilerplate.
   if len(t.split())<8 or re.match(r"^[•\s]*(?:[‘'\u2019]?(?:has |is executed in|is encoded in)|software and |directly preceded by|directly followed by)",t,re.I) and re.search(r"\b(?:some|value|only)\b",t,re.I):continue
   if re.search(r"^[•\s]*(?:Figure \d+|Table \d+|The ontology was authored in the Web Ontology Language|The number of classes or individuals|For describing the ontology we use the following font conventions)",t):continue
   if re.search(r"\b(?:rdfs:label|Manchester OWL|DL query|OWL axiomatisation)\b",t,re.I):continue
   sec=next((a.get('id') for a in e.iterancestors('section') if a.get('id')),sid)
   blocks.append((t,URL+"#"+sec))
 # licensing paragraphs and README overview, no tables, headings, links, or code.
 for t in (inp/"LicenceHierarchy.txt").read_text().split("\n\n"):
  t=ws(t)
  if not t or t.startswith(("#","![")):continue
  if t.startswith(("1.","2.")):
   # numbered list is natural prose, preserve original wording, drop markup only.
   pass
  t=re.sub(r"\*\*([^*]+)\*\*",r"\1",t)
  if re.search(r"\]\(",t):
   # Don't rewrite source words. Avoid link-heavy paragraphs rather than replacing.
   bysec["licence"].append(t);continue
  bysec["licence"].append(t);blocks.append((t,LIC))
 # README is used only as a provenance/reference file: its overview duplicates
 # the paper's domain scope and contains Markdown links.
 return blocks,bysec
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
 ap=argparse.ArgumentParser();ap.add_argument("--input-dir",type=Path,required=True);ap.add_argument("--output-dir",type=Path,required=True);ap.add_argument("--retriever",choices=["lsa","sentence-transformer"],default="lsa")
 a=ap.parse_args();inp=a.input_dir;out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
 g=Graph().parse(inp/FILES[0],format="xml");base=Graph().parse(inp/FILES[1],format="xml")
 assert any("2023-03-05" in str(v) for v in g.objects(None,OWL.versionIRI))
 assert any("2023-03-05" in str(v) for v in base.objects(None,OWL.versionIRI))
 def label(x):
  if isinstance(x,Literal):return str(x)
  labels=sorted((str(l) for l in g.objects(x,RDFS.label) if not l.language or l.language.startswith("en")),key=lambda x:(len(x),x))
  return labels[0] if labels else ""
 labels={x:label(x) for x in set(g.subjects(RDFS.label,None))}
 def lbl(x):return labels.get(x,"")
 dep=set(g.subjects(OWL.deprecated,Literal(True)))|{x for x,l in labels.items() if l.lower().startswith("obsolete")}
 # ObsoleteClass hierarchy and lifecycled identifiers are excluded.
 dep|={s for s,o in g.subject_objects(RDFS.subClassOf) if isinstance(o,URIRef) and str(o).endswith("#ObsoleteClass")}
 classes={s for s in g.subjects(RDF.type,OWL.Class) if native(s) and s not in dep and lbl(s)}
 props={s for s in set(g.subjects(RDF.type,OWL.ObjectProperty))|set(g.subjects(RDF.type,OWL.DatatypeProperty)) if native(s) and s not in dep and lbl(s)}
 def term(x,lower=False):
  if x in (RDF.type, RDFS.subClassOf,RDFS.domain,RDFS.range):return {RDF.type:"type",RDFS.subClassOf:"subClassOf",RDFS.domain:"domain",RDFS.range:"range"}[x]
  if x==OWL.Class:return "Class"
  if str(x).startswith("http://www.w3.org/2001/XMLSchema#"):return "xsd:"+str(x).split("#")[-1]
  return camel(lbl(x),lower) if lbl(x) else str(x)
 def evidence(x):
  preds=[URIRef("http://purl.obolibrary.org/obo/IAO_0000115"),RDFS.comment,URIRef("http://www.w3.org/2004/02/skos/core#definition")]
  for p in preds:
   vals=sorted(ws(str(y)) for y in g.objects(x,p) if isinstance(y,Literal) and ws(str(y)))
   if vals:return vals[0]
  return ""
 # Blank node structural signatures are independent of parser-generated IDs;
 # equal structures may share a signature, raw multiplicity is preserved.
 def struct(x,seen=frozenset()):
  if not isinstance(x,BNode):return x.n3()
  if x in seen:return "[cycle]"
  return "["+"; ".join(sorted(f"{p.n3()} {struct(o,seen|{x})}" for p,o in g.predicate_objects(x)))+"]"
 @lru_cache(None)
 def ref(x):return "_:"+hashlib.sha256(struct(x).encode()).hexdigest()[:20] if isinstance(x,BNode) else x.n3()
 def ax(s,p,o):return f"{s.n3()} {p.n3()} {struct(o)}"
 def usable(x):return isinstance(x,URIRef) and x not in dep and bool(lbl(x) or str(x).startswith("http://www.w3.org/2001/XMLSchema#"))
 rows={};raw=[];ex=[];restr=[];members=[]
 def add(s,p,o,t,m,prov,ev,url,uri):
  k=(s,p,o)
  if k in rows:
   r=rows[k]
   for f,v in [("extraction_method",m),("axiom_provenance",prov),("provenance_text",ev),("provenance_url",url),("ontology_uri",uri)]:
    if v and v not in r[f].split(" | "):r[f]+=(" | " if r[f] else "")+v
   return
  rows[k]={"subject":s,"predicate":p,"object":o,"triple_type":t,"extraction_method":m,"axiom_provenance":prov,"provenance_text":ev,"provenance_url":url,"ontology_uri":uri,"review_status":"candidate_positive"}
 def reject(s,p,o,why):ex.append({"subject":ref(s),"predicate":ref(p),"object":ref(o),"reason":why})
 def pairs(x):
  # Only named operands in a union expression; do not expand intersection domains.
  if isinstance(x,URIRef):return [x]
  h=g.value(x,OWL.unionOf)
  return list(g.items(h)) if h else []
 for s,p,o in sorted(g,key=lambda t:tuple(ref(x) for x in t)):
  reason="annotation_or_structural_metadata"
  if s in dep or p in dep or o in dep:reason="deprecated_term"
  elif isinstance(s,BNode):reason="blank_node_structure"
  elif not native(s):reason="external_subject"
  elif p==RDF.type and o==OWL.Class and s in classes:
   add(term(s),"type","Class","type","asserted_class_declaration",ax(s,p,o),evidence(s),str(s),str(s));reason="candidate"
  elif p==RDFS.subClassOf and s in classes and usable(o):
   add(term(s),"subClassOf",term(o),"subclass","asserted_subclass",ax(s,p,o),evidence(s),str(s),str(s));reason="candidate"
  elif p in (RDFS.subClassOf,OWL.equivalentClass) and s in classes and isinstance(o,BNode):reason="owl_expression_source"
  elif p in (RDFS.domain,RDFS.range) and s in props and pairs(o) and all(usable(x) for x in pairs(o)):
   obj=term(o) if isinstance(o,URIRef) else "unionOf("+", ".join(sorted(term(x) for x in pairs(o)))+")"
   add(term(s,True),term(p),obj,"domain_range","asserted_schema_axiom",ax(s,p,o),evidence(s),str(s),str(s));reason="candidate"
  elif p==RDF.type and o!=OWL.NamedIndividual and usable(o):
   reason="controlled_vocabulary_membership_not_pilot_target";members.append({"subject":term(s),"predicate":"type","object":term(o),"provenance":ax(s,p,o)})
  elif p==RDFS.subPropertyOf:reason="property_taxonomy_not_pilot_target"
  raw.append({"subject":ref(s),"predicate":ref(p),"object":ref(o),"disposition":reason})
 # Retain separate raw domain/range rows; conceptual typing projections only for
 # one domain/range expression with named union branches.
 for p in sorted(props,key=str):
  ds=list(g.objects(p,RDFS.domain));rs=list(g.objects(p,RDFS.range))
  if len(ds)!=1 or len(rs)!=1 or not pairs(ds[0]) or not pairs(rs[0]):
   reject(p,RDFS.domain,ds[0] if ds else p,"missing_multiple_or_complex_domain_range");continue
  for d in pairs(ds[0]):
   for r in pairs(rs[0]):
    if not usable(d) or not usable(r):reject(d,p,r,"deprecated_or_unlabelled_endpoint");continue
    add(term(d),term(p,True),term(r),"domain_relation","domain_range_projection",ax(p,RDFS.domain,ds[0])+"; "+ax(p,RDFS.range,rs[0]),evidence(p),str(p),str(p))
 # Parse local class restriction, including conjunction operands of equivalentClass
 # or subclass. Never split union/complement, nested disjunction or negation.
 def conjuncts(r):
  if g.value(r,OWL.onProperty):return [r]
  h=g.value(r,OWL.intersectionOf)
  if h:return [t for x in g.items(h) if isinstance(x,BNode) for t in conjuncts(x)]
  return []
 exprs=sorted([(s,p,o) for p in [RDFS.subClassOf,OWL.equivalentClass] for s,o in g.subject_objects(p) if s in classes and isinstance(o,BNode)],key=lambda t:(str(t[0]),str(t[1]),struct(t[2])))
 for s,apred,expr in exprs:
  rr=conjuncts(expr)
  if not rr:reject(s,apred,expr,"unsupported_class_expression");continue
  full=ax(s,apred,expr)
  for r in sorted(rr,key=struct):
   p=g.value(r,OWL.onProperty)
   status="unsupported_qualifier_or_filler";qual="";v=None
   for q in (OWL.someValuesFrom,OWL.allValuesFrom,OWL.hasValue,OWL.minCardinality,OWL.maxCardinality,OWL.cardinality,OWL.minQualifiedCardinality,OWL.maxQualifiedCardinality,OWL.qualifiedCardinality):
    if g.value(r,q) is not None:qual=str(q).split("#")[-1];v=g.value(r,q);break
   if p in dep or not usable(p):status="deprecated_or_unlabelled_property"
   elif qual in ("someValuesFrom","allValuesFrom","hasValue") and usable(v):
    if s!=v and term(s)==term(v):
     status="ambiguous_normalized_label_collision"
    else:
     status="projected_named_filler"
     add(term(s),term(p,True),term(v),"domain_relation","owl_restriction_"+qual,full,evidence(s) or evidence(p),str(s),str(s))
   elif qual in ("someValuesFrom","allValuesFrom") and isinstance(v,BNode) and g.value(v,OWL.intersectionOf):
    vals=list(g.items(g.value(v,OWL.intersectionOf)))
    named=[x for x in vals if usable(x) and not (s!=x and term(s)==term(x))]
    for x in named:
     add(term(s),term(p,True),term(x),"domain_relation","owl_restriction_intersection_named_filler_"+qual,full,evidence(s) or evidence(p),str(s),str(s))
    status="projected_named_conjunct" if named else "no_named_conjunct"
    # Specific data-format capability via the explicit nested format restriction.
    # For existential some only, no universal or arbitrary nested expression.
    if qual=="someValuesFrom" and lbl(p) in ("has specified data input","has specified data output"):
     for inner in vals:
      ip=g.value(inner,OWL.onProperty);iv=g.value(inner,OWL.someValuesFrom)
      if lbl(ip)=="has format specification" and usable(iv):
       cp="acceptsInputFormat" if lbl(p)=="has specified data input" else "producesOutputFormat"
       add(term(s),cp,term(iv),"domain_relation","owl_nested_format_projection",full,evidence(s) or evidence(p),str(s),str(s));status+="; projected_nested_format"
   elif isinstance(v,Literal):status="literal_or_cardinality_review_only"
   elif v in dep:status="deprecated_filler"
   if not status.startswith("projected"):reject(s,p or apred,v if v is not None else r,status)
   restr.append({"subject":term(s),"property":term(p,True) if p else "","qualifier":qual,"filler":ref(v) if v is not None else "",
    "axiom_provenance":full,"projection_status":status,"ontology_uri":str(s)})
 blocks,bysec=get_blocks(inp)
 for s,p,o,sid,anchor in CURATED:
  hit=next((v for v in bysec.get(sid,[]) if anchor.casefold() in v.casefold()),None)
  if not hit:ex.append({"subject":s,"predicate":p,"object":o,"reason":"curated_anchor_not_found:"+sid});continue
  add(s,p,o,"domain_relation","curated_model_prose","conceptual mapping from prose; not asserted RDF",hit,LIC if sid=="licence" else URL+"#"+sid,"")
 # Pilot: prefer general prose relations and diversify predicate families. Select
 # a fixed cap of 52 non-curated relational rows, at most 4 per predicate and
 # 3 per subject, with readable named targets and software-related predicates.
 # No score-based inclusion rule. All other candidates retained for review.
 allrows=[rows[k] for k in sorted(rows)]
 curated=[r for r in allrows if "curated_model_prose" in r["extraction_method"]]
 chosen={tuple(r[x] for x in ("subject","predicate","object")) for r in curated}
 key=lambda r:tuple(r[x] for x in ("subject","predicate","object"))
 priority=["hasSpecifiedDataInput","hasSpecifiedDataOutput","acceptsInputFormat","producesOutputFormat","implements","isExecutedIn","isEncodedIn","hasLicense","hasClause","hasInterface","hasVersion","usesPlatform","isPublishedBy","isDevelopedBy","hasFormatSpecification","isCompatibleLicenseOf","hasDeclaredStatus","usesSoftware","isAlternativeFormatOf","directlyFollowedBy","directlyPrecededBy","hasPart","isSoftwareFor","hasLegalStatus"]
 groups=defaultdict(list)
 common=["Software","Data","DataItem","Licence","License","Algorithm","SoftwareInterface","ProgrammingLanguage","OperatingSystem","VersionName","MicrosoftExcel","BLAST"]
 def sortrel(r):
  s,o=r["subject"],r["object"]
  # Prefer general schema projections and recognizable core classes / named tools,
  # then deterministic alphabetical tie-breaks. This is not semantic adjudication.
  return (not any(s.lower().startswith(x.lower()) for x in common),not ("domain_range_projection" in r["extraction_method"]),len(s)+len(o),key(r))
 for r in allrows:
  if r["triple_type"]=="domain_relation" and key(r) not in chosen and r["predicate"] in priority and not (r["predicate"]=="implements" and r["subject"]==r["object"]) and len(r["object"])<100 and not r["object"].startswith(("http","xsd:")) and len(r["subject"])<100:
   groups[r["predicate"]].append(r)
 for p in groups:groups[p].sort(key=sortrel)
 counts=Counter(r["subject"] for r in curated);selected_formal=0;pc=Counter()
 while selected_formal<52:
  changed=False
  for p in priority:
   if pc[p]>=4:continue
   candidates=groups[p]
   while candidates:
    r=candidates.pop(0)
    if counts[r["subject"]]>=3:continue
    chosen.add(key(r));counts[r["subject"]]+=1;pc[p]+=1;selected_formal+=1;changed=True;break
   if selected_formal>=52:break
  if not changed:break
 # Explicit general-concept taxonomy targets; fall back deterministically to
 # native classes with definitions if fewer than 10/12. Domain/range 6 pairs.
 type_priority=["Software","SoftwareInterface","SoftwareSuite","Licence","OperatingSystem","GraphicalUserInterface","CommandLineInterface","SoftwarePublishingProcess","DataFormatSpecification","SoftwareLicense","Algorithm","ProgrammingLanguage","VersionName","DataItem","WebUserInterface","DevelopmentStatus","Clause","DataTransformation"]
 types=[r for r in allrows if r["triple_type"]=="type"]
 types.sort(key=lambda r:(type_priority.index(r["subject"]) if r["subject"] in type_priority else len(type_priority),not bool(r["provenance_text"]),r["subject"]))
 chosen.update(key(r) for r in types[:10])
 tax=[r for r in allrows if r["triple_type"]=="subclass"]
 tax.sort(key=lambda r:(type_priority.index(r["subject"]) if r["subject"] in type_priority else len(type_priority),not bool(r["provenance_text"]),len(r["subject"])+len(r["object"]),key(r)))
 seen=set()
 for r in tax:
  if r["subject"] in seen:continue
  chosen.add(key(r));seen.add(r["subject"])
  if len(seen)==12:break
 dr=defaultdict(list)
 for r in allrows:
  if r["triple_type"]=="domain_range":dr[r["subject"]].append(r)
 for p in [p for p in priority if len(dr[p])==2 and {r["predicate"] for r in dr[p]}=={"domain","range"}][:6]:
  chosen.update(key(r) for r in dr[p])
 chunks=chunk_blocks(blocks);write_csv(out/"SWO_context_chunks.csv",chunks)
 corpus="\n\n".join(t for t,u in blocks);(out/"SWO_natural_language_domain.txt").write_text(corpus,encoding="utf-8")
 # All pool candidates receive context; identical retrieval for all labels later.
 for r,(idx,scores) in zip(allrows,retrieve(chunks,[key(r) for r in allrows],a.retriever)):
  k=key(r);r.update(record_id="SWO-"+hashlib.sha256("\x1f".join(k).encode()).hexdigest()[:12],source="SWO 2023-03-05",label=1,triple="("+", ".join(k)+")",
   source_passage="\n\n".join(chunks[i]["text"] for i in idx),passage_ids=" | ".join(chunks[i]["chunk_id"] for i in idx),
   source_urls=" | ".join(dict.fromkeys(u for i in idx for u in chunks[i]["source_urls"].split(" | "))),
   retrieval_method="full_description" if len(chunks)==1 else "tfidf+"+a.retriever+" cosine, single-stage top3",retrieval_scores=json.dumps(scores),context_available=1,
   pilot_selected=int(k in chosen),selection_reason="relation-focused pilot" if k in chosen else "held out to limit repetitive predicates, taxonomy and tool-specific patterns")
 # Sort concatenated provenance segments for deterministic output despite graph iteration.
 for r in allrows:
  for f in ("extraction_method","axiom_provenance","provenance_text","provenance_url","ontology_uri"):
   r[f]=" | ".join(sorted(set(r[f].split(" | ")))) if r[f] else ""
 fields=["record_id","source","subject","predicate","object","triple","source_passage","label","triple_type","extraction_method","passage_ids","source_urls","retrieval_method","retrieval_scores","context_available","axiom_provenance","provenance_text","provenance_url","ontology_uri","review_status","pilot_selected","selection_reason"]
 pilot=[r for r in allrows if r["pilot_selected"]]
 write_csv(out/"SWO_positive_training_dataset.csv",pilot,fields);write_csv(out/"SWO_model_inputs.csv",pilot,["record_id","subject","predicate","object","triple","source_passage","label"])
 write_csv(out/"SWO_full_candidate_pool.csv",allrows,fields)
 for name,rs in [("raw_axiom_audit",raw),("projection_exclusions",ex),("owl_restrictions",restr),("controlled_vocabulary_review",members)]:
  rs.sort(key=lambda r:tuple(r.values()));write_csv(out/("SWO_"+name+".csv"),rs)
 stats={"input_sha256":{f:hashlib.sha256((inp/f).read_bytes()).hexdigest() for f in FILES},"rdf_statements":len(g),"base_rdf_statements":len(base),
 "native_active_labelled_classes":len(classes),"native_active_labelled_properties":len(props),"deprecated_or_obsolete_entities":len(dep),
 "graph_restriction_nodes":len(set(g.subjects(RDF.type,OWL.Restriction))),"native_restriction_occurrences_audited":len(restr),
 "restriction_projection_status":dict(Counter(r["projection_status"] for r in restr)),
 "raw_disposition":dict(Counter(r["disposition"] for r in raw)),"projection_or_curated_exclusions":dict(Counter(r["reason"] for r in ex)),
 "full_pool":len(allrows),"full_pool_types":dict(Counter(r["triple_type"] for r in allrows)),"pilot_count":len(pilot),"pilot_types":dict(Counter(r["triple_type"] for r in pilot)),
 "held_out_count":len(allrows)-len(pilot),"missing_context":sum(not r["source_passage"] for r in allrows),"excluded_for_missing_context":0,"chunks":len(chunks),"words":len(corpus.split()),"retriever":a.retriever,"curated_prose_mappings":len(CURATED),"curated_anchor_matches":len(CURATED)-sum(r["reason"].startswith("curated_anchor_not_found") for r in ex),"pilot_formal_relations_selected":selected_formal,"unique_pilot_contexts":len({r["source_passage"] for r in pilot})}
 (out/"SWO_extraction_statistics.json").write_text(json.dumps(stats,indent=2,sort_keys=True),encoding="utf-8")
 assert len({key(r) for r in allrows})==len(allrows)
 assert all(r["source_passage"] and r["label"]==1 for r in allrows)
 # Each chunk belongs to one source document; blocks are concatenated in source order.
 assert all(c["text"] in ws(corpus) for c in chunks)
 assert all(r["source_passage"]=="\n\n".join(next(c["text"] for c in chunks if c["chunk_id"]==i) for i in r["passage_ids"].split(" | ")) for r in allrows)
 assert sum(stats["raw_disposition"].values())==len(g)
 print(json.dumps(stats,indent=2))
if __name__=="__main__":main()
