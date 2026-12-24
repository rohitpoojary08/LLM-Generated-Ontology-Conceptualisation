#!/usr/bin/env python3
"""SAREF4WATR v2.1.1 candidate positives, relation-focused pilot, provenance & audit.
Uses the exact prior ODRL retrieval strategy; only triple + source_passage are inputs.
pip install -r requirements.txt
python build_saref4watr_scoping_dataset.py --input-dir saref_inputs --output-dir regenerated
"""
import argparse,csv,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from lxml import html
from rdflib import Graph,Namespace,URIRef,BNode,Literal,RDF,RDFS,OWL
from rdflib.namespace import XSD
from rdflib.compare import to_canonical_graph
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
N=Namespace("https://saref.etsi.org/saref4watr/")
URL="https://saref.etsi.org/saref4watr/v2.1.1/"
FILES=["saref4watr.ttl","SAREF4WATR_ an extension of SAREF for the water domain.html"]
PREFIXES=[(N,""),(RDF,"rdf:"),(RDFS,"rdfs:"),(OWL,"owl:"),(XSD,"xsd:"),
 (Namespace("https://saref.etsi.org/core/"),"saref:"),(Namespace("https://saref.etsi.org/saref4syst/"),"s4syst:"),
 (Namespace("https://saref.etsi.org/saref4city/"),"s4city:"),(Namespace("http://www.w3.org/2006/time#"),"time:"),
 (Namespace("http://www.opengis.net/ont/geosparql#"),"geo:"),(Namespace("http://www.opengis.net/ont/sf#"),"sf:")]
# Explicit, reviewed conceptual mappings from natural language. Require a literal
# substring in the named source block; do not manufacture RDF assertions.
# Each row: subject, predicate, object, HTML anchor, verification substring.
CURATED=[
 ("WaterMeter","measures","WaterFlow","clause-4-2-4","Water meters are mainly intended to measure water flows"),
 ("WaterMeter","measures","FlowVolume","s4watr-WaterMeter","measure continuously, memorize, and display the volume"),
 ("WaterMeter","displays","FlowVolume","s4watr-WaterMeter","display the volume of water"),
 ("WaterMeter","records","FlowVolume","s4watr-WaterMeter","memorize, and display the volume"),
 ("WaterMeter","hasProperty","MeterOnTime","clause-4-2-3","on time (s4watr:MeterOnTime)"),
 ("WaterMeter","hasProperty","MeterOperatingTime","clause-4-2-3","operating time (s4watr:MeterOperatingTime)"),
 ("WaterMeter","hasProperty","BatteryRemainingTime","clause-4-2-3","battery remaining time"),
 ("WaterMeter","hasProperty","BatteryOperatingTime","clause-4-2-3","battery operating time"),
 ("WaterMeter","hasProperty","BatteryLastChange","clause-4-2-3","battery last change"),
 ("WaterMeter","operatesAtRadioFrequency","RadioFrequency","clause-4-2-3","radio frequency in which it operates"),
 ("WaterMeter","requiresPower","Power","clause-4-2-3","its required power"),
 ("WaterMeter","hasFabricationNumber","FabricationNumber","clause-4-2-3","its fabrication number"),
 ("WaterMeter","hasFirmwareVersion","FirmwareVersion","clause-4-2-3","its firmware version"),
 ("WaterMeter","hasHardwareVersion","HardwareVersion","clause-4-2-3","its hardware version"),
 ("WaterMeter","hasManufacturer","Manufacturer","clause-4-2-3","saref:hasManufacturer"),
 ("WaterMeter","hasModel","Model","clause-4-2-3","saref:hasModel"),
 ("WaterFlow","hasProperty","FlowPressure","clause-4-2-4","pressure (s4watr:FlowPressure)"),
 ("WaterFlow","hasProperty","FlowRate","clause-4-2-4","rate (s4watr:FlowRate)"),
 ("WaterFlow","hasProperty","FlowTemperature","clause-4-2-4","temperature (s4watr:FlowTemperature)"),
 ("WaterFlow","hasProperty","FlowVolume","clause-4-2-4","volume (s4watr:FlowVolume)"),
 ("EnvironmentalProperty","affects","Water","clause-4-2-4","environmental factors that are relevant since they affect water"),
 ("EnvironmentalProperty","affects","WaterInfrastructure","clause-4-2-4","infrastructures using it"),
 ("Tariff","appliesTo","WaterMeter","clause-4-2-5","a tariff can be related to a water meter"),
 ("ThresholdBasedTariff","forVolumeFlow","VolumeFlow","clause-4-2-5","their volume flow can be defined"),
 ("ConsumptionBasedTariff","forVolumeConsumption","VolumeConsumption","clause-4-2-5","volume and financial consumption"),
 ("ConsumptionBasedTariff","forFinancialConsumption","FinancialConsumption","clause-4-2-5","volume and financial consumption"),
 ("WaterInfrastructure","isDesignedFor","WaterKind","clause-4-2-8","may be designed for one of the water kinds"),
 ("WaterInfrastructure","isIntendedFor","WaterUse","clause-4-2-8","may have an intended use"),
 ("WaterInfrastructure","hasSubSystem","WaterAsset","clause-4-2-8","each of its subsystems may be defined"),
 ("WaterInfrastructure","hasGeometry","geo:Geometry","clause-4-3","spatial extent of the infrastructure is described by its geometry"),
 ("WaterMeter","hasGeometry","geo:Geometry","clause-4-3","spatial extent of the meter is described by its geometry"),
 ("DistributionSystem","hasSubSystem","WaterMeter","clause-4-3","has different subsystems: a water meter"),
 ("DistributionSystem","hasSubSystem","Tank","clause-4-3","a tank"),
 ("DistributionSystem","hasSubSystem","Pump","clause-4-3","a pump"),
 ("DistributionSystem","isDesignedFor","DrinkingWater","clause-4-3","distribution system for drinking water"),
 ("DistributionSystem","isIntendedFor","Domestic","clause-4-3","intended for domestic use"),
 ("WaterInfrastructure","hasIndicator","KeyPerformanceIndicator","clause-4-2-9","KPIs are intended to be defined for water infrastructures"),
 ("KeyPerformanceIndicator","hasAssessment","KeyPerformanceIndicatorAssessment","clause-4-3","an assessment is made for the KPI"),
 ("KeyPerformanceIndicatorAssessment","derivedFrom","Observation","clause-4-3","derived from existing observations"),
 ("Observation","hasResultTime","Timestamp","clause-4-2-2","defining the timestamp for it"),
 ("Observation","hasPhenomenonTime","TemporalInterval","clause-4-2-2","temporal interval to which an observation applies"),
 ("Device","actsUpon","FeatureOfInterest","clause-4-2-2","relate saref:Device and saref:FeatureOfInterest"),
 ("FeatureOfInterest","isActedUponBy","Device","clause-4-2-2","saref:isActedUponBy"),
 ("Water","hasProperty","ChemicalProperty","clause-4-3","one chemical property (s4watr:Cadmium)"),
 ("Water","hasProperty","BacterialProperty","clause-4-3","one bacterial property (s4watr:EscherichiaColi)"),
 ("WaterFlowObservation","observes","FlowVolume","clause-4-3","a water flow property (s4watr:FlowVolume)"),
 ("WaterFlowObservation","observes","ExternalTemperature","clause-4-3","environmental one (s4watr:ExternalTemperature)"),
 ("Pump","moves","Water","s4watr-Pump","moving water by mechanical action"),
 ("Reservoir","stores","Water","s4watr-Reservoir","to store water"),
 ("Tank","stores","Water","s4watr-Tank","storing water"),
 ("StorageAsset","stores","Water","s4watr-StorageAsset","used to store water"),
 ("Aquifer","contains","Water","s4watr-Aquifer","water-bearing permeable rock"),
 ("Pipe","transports","Water","s4watr-Pipe","water flowing in a closed conduit"),
 ("Channel","transports","Water","s4watr-Channel","water flowing in an open conduit"),
 ("Main","conveys","Water","s4watr-Main","passage of water to flow through"),
 ("HydroelectricPowerPlant","generates","Electricity","s4watr-HydroelectricPowerPlant","generate electricity"),
 ("HydroelectricPowerPlant","uses","Water","s4watr-HydroelectricPowerPlant","energy of running water"),
 ("Valve","controls","WaterFlow","s4watr-Valve","control water flow, pressure or volume"),
 ("Valve","controls","FlowPressure","s4watr-Valve","control water flow, pressure or volume"),
 ("Valve","controls","FlowVolume","s4watr-Valve","control water flow, pressure or volume"),
 ("GaugingStation","monitors","Water","s4watr-GaugingStation","monitor and test terrestrial bodies of water"),
 ("GaugingStation","tests","Water","s4watr-GaugingStation","monitor and test terrestrial bodies of water"),
 ("MonitoringInfrastructure","monitors","Water","s4watr-MonitoringInfrastructure","monitor water"),
 ("TreatmentPlant","improves","WaterQuality","s4watr-TreatmentPlant","improve the quality of water"),
 ("Intake","obtains","Water","s4watr-Intake","obtaining water from a source of supply"),
 ("DistributionSystem","distributes","DrinkingWater","s4watr-DistributionSystem","carry potable water"),
 ("DistributionSystem","supplies","WaterConsumers","s4watr-DistributionSystem","to water consumers"),
 ("DistributionSystem","receivesWaterFrom","TreatmentPlant","s4watr-DistributionSystem","from a centralized treatment plant or wells"),
 ("TransportAsset","transports","Water","s4watr-TransportAsset","transport and distribution of water"),
 ("StorageInfrastructure","stores","Water","s4watr-StorageInfrastructure","both potable water for consumption"),
 ("Pit","drains","Water","s4watr-Pit","procure, store or drain water"),
 ("FireHydrant","connectsTo","Main","s4watr-FireHydrant","attached to a water main"),
 ("Vent","admits","Air","s4watr-Vent","allows air to enter a plumbing system"),
 ("Vent","maintains","AirPressure","s4watr-Vent","maintain proper air pressure"),
 ("Vent","releases","SewerGas","s4watr-Vent","sewer gases to escape"),
 ("WaterAsset","transports","Water","s4watr-WaterAsset","transporting, treating, storing and distributing water"),
 ("WaterAsset","treats","Water","s4watr-WaterAsset","transporting, treating, storing and distributing water"),
 ("WaterAsset","stores","Water","s4watr-WaterAsset","transporting, treating, storing and distributing water"),
 ("WaterAsset","distributes","Water","s4watr-WaterAsset","transporting, treating, storing and distributing water"),
 ("River","flowsInto","Sea","s4watr-River","towards an ocean, sea, lake or another river"),
 ("Lake","contains","Water","s4watr-Lake","area filled with water"),
 ("Estuary","receivesWaterFrom","River","s4watr-Estuary","one or more rivers or streams flowing into it"),
 ("Water","hasProperty","AcceptabilityProperty","s4watr-AcceptabilityProperty","property of water"),
 ("Water","hasProperty","MicrobialProperty","s4watr-MicrobialProperty","property of water that is related to microbes"),
]
def ws(s):return " ".join(s.split())
def local(x):
 s=str(x)
 for ns,prefix in PREFIXES:
  if s.startswith(str(ns)):return prefix+s[len(str(ns)):]
 return s
def native(x):return isinstance(x,URIRef) and str(x).startswith(str(N)) and bool(local(x))
def write_csv(path,rows,fields=None):
 fields=fields or list(rows[0])
 with path.open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)

def get_blocks(doc):
 # HTML technical standard is source of truth. Preserve prose, omit formal
 # ontology reference blocks and section describing diagram notation.
 root=doc.xpath('//*[@id="clause-4"]')[0].getparent()
 section=None; bysec=defaultdict(list); narrative=[]
 for e in root:
  if e.tag in ('h1','h2','h3'):
   section=e.get('id')
   if not section or section=='clause-6':break
   continue
  if not section or section=='clause-4-2-1':continue
  if e.tag=='p': texts=[ws(e.text_content())]
  elif e.tag in ('ul','ol'):texts=[ws(x.text_content()) for x in e.xpath('./li')]
  else:continue
  for t in texts:
   if not t:continue
   bysec[section].append(t)
   # Keep natural language of use cases, domain scope and example descriptions;
   # remove procedural, namespace and ontology inventory paragraphs.
   if re.match(r'^(Table \d+ summarizes|The prefixes and namespaces|SAREF4WATR is an OWL-DL ontology that extends SAREF and reuses|SAREF4WATR V2\.1\.1 is a major revision|In the following paragraphs|This clause shows different examples|GeoSPARQL standard .*reference is provided)',t):continue
   narrative.append((t,URL+'#'+section))
 # Class definitions ONLY, without entity headings, identifiers or axiom cards.
 # These are supplementary prose to cover physical assets underrepresented in
 # the overview; all are available in the same corpus for every candidate.
 definitions=[]
 for e in doc.xpath('//*[@id="classes"]/following-sibling::div[starts-with(@id,"s4watr-") and h4//a[contains(@href,"#classes")]]'):
  sid=e.get('id')
  p=e.xpath('./div[contains(concat(" ",normalize-space(@class)," ")," card-body ")]/p')
  for x in p:
   t=ws(x.text_content())
   if t:bysec[sid].append(t);definitions.append((t,URL+'#'+sid))
 return narrative,definitions,bysec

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
 ap=argparse.ArgumentParser();ap.add_argument("--input-dir",type=Path,required=True);ap.add_argument("--output-dir",type=Path,required=True)
 ap.add_argument("--retriever",choices=["lsa","sentence-transformer"],default="lsa")
 a=ap.parse_args();inp=a.input_dir;out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
 g=to_canonical_graph(Graph().parse(inp/FILES[0],format="turtle"))
 doc=html.parse(str(inp/FILES[1]))
 assert (N[""],OWL.versionIRI,URIRef(URL)) in g,"Unexpected ontology version"
 dep=set(g.subjects(OWL.deprecated,Literal(True)))
 classes={x for x in g.subjects(RDF.type,OWL.Class) if native(x) and x not in dep}
 props={x for x in set(g.subjects(RDF.type,OWL.ObjectProperty))|set(g.subjects(RDF.type,OWL.DatatypeProperty)) if native(x) and x not in dep}
 def fmt(x):
  if isinstance(x,BNode):return "_:"+str(x)
  return local(x)
 def ax(s,p,o):return f"({fmt(s)}, {fmt(p)}, {fmt(o)})"
 def definition(x):return ws(str(g.value(x,RDFS.comment) or ""))
 def link(x):return URL+"#s4watr-"+local(x) if native(x) else URL
 rows={};exclusions=[];restrictions=[];raw=[];members=[]
 def add(s,p,o,typ,method,prov,evidence,url,uri=""):
  k=(s,p,o)
  if k in rows:
   r=rows[k]
   for field,value in [("extraction_method",method),("axiom_provenance",prov),("provenance_text",evidence),("provenance_url",url)]:
    if value and value not in r[field].split(" | "):r[field]+=" | "+value
   return
  rows[k]={"subject":s,"predicate":p,"object":o,"triple_type":typ,"extraction_method":method,
           "axiom_provenance":prov,"provenance_text":evidence,"provenance_url":url,"ontology_uri":uri,
           "review_status":"candidate_positive"}
 def exclude(s,p,o,reason):
  exclusions.append({"subject":fmt(s),"predicate":fmt(p),"object":fmt(o),"reason":reason})
 # Retain native class declarations and native-subject taxonomy including reused
 # superclasses. No import closure: external-only statements remain in audit.
 for s,p,o in sorted(g,key=lambda t:tuple(map(str,t))):
  reason="annotation_or_structural_metadata"
  if s in dep or p in dep or o in dep:reason="deprecated_term"
  elif isinstance(s,BNode):reason="blank_node_restriction_or_structure"
  elif not native(s):reason="external_subject"
  elif p==RDF.type and o==OWL.Class and s in classes:
   add(local(s),"type","Class","type","asserted_class_declaration",ax(s,p,o),definition(s),link(s),str(s));reason="candidate"
  elif p==RDFS.subClassOf and s in classes and isinstance(o,URIRef):
   add(local(s),"subClassOf",local(o),"subclass","asserted_subclass",ax(s,p,o),definition(s),link(s),str(s));reason="candidate"
  elif p==RDFS.subClassOf and s in classes and isinstance(o,BNode):
   reason="restriction_source"
  elif p in (RDFS.domain,RDFS.range) and s in props and isinstance(o,URIRef):
   add(local(s),"domain" if p==RDFS.domain else "range",local(o),"domain_range","asserted_schema_axiom",ax(s,p,o),definition(s),link(s),str(s));reason="candidate"
  elif p==RDF.type and native(o):
   reason="controlled_vocabulary_membership_not_pilot_target"
   members.append({"subject":local(s),"predicate":"type","object":local(o),"provenance_text":definition(s),"provenance_url":link(s)})
  elif p==RDFS.subPropertyOf:reason="property_taxonomy_not_pilot_target"
  elif native(p) and isinstance(o,URIRef):
   add(local(s),local(p),local(o),"domain_relation","asserted_individual_relation",ax(s,p,o),definition(s),link(s),str(s));reason="candidate"
  raw.append({"subject":fmt(s),"predicate":fmt(p),"object":fmt(o),"disposition":reason})
 # Typed domain/range projections; named external temporal classes are legitimate
 # domain targets. Datatype projections describe possible value types, not facts.
 for prop in sorted(props,key=str):
  ds=list(g.objects(prop,RDFS.domain));rs=list(g.objects(prop,RDFS.range))
  if len(ds)!=1 or len(rs)!=1:
   exclude(prop,RDFS.domain,ds[0] if ds else prop,"missing_or_multiple_explicit_domain_range");continue
  d,r=ds[0],rs[0]
  if d not in classes or not isinstance(r,URIRef):
   exclude(d,prop,r,"unsupported_or_external_domain");continue
  method="datatype_domain_range_projection" if (prop,RDF.type,OWL.DatatypeProperty) in g else "object_domain_range_projection"
  add(local(d),local(prop),local(r),"domain_relation",method,ax(prop,RDFS.domain,d)+"; "+ax(prop,RDFS.range,r),definition(prop),link(prop),str(prop))
 # Explicit OWL restrictions. Preserve qualifier in provenance. Universal
 # restriction is only a possible property typing, not an existential assertion.
 for s,r in sorted(g.subject_objects(RDFS.subClassOf),key=lambda t:tuple(map(str,t))):
  if s not in classes or not isinstance(r,BNode):continue
  p=g.value(r,OWL.onProperty)
  if not isinstance(p,URIRef):
   exclude(s,RDFS.subClassOf,r,"unrecognized_restriction");continue
  found=False
  for q in (OWL.someValuesFrom,OWL.allValuesFrom,OWL.hasValue,OWL.maxCardinality,OWL.minCardinality,OWL.cardinality):
   val=g.value(r,q)
   if val is None:continue
   found=True
   prov=f"{local(s)} subClassOf ({local(p)} {local(q)} {fmt(val)})"
   rr={"subject":local(s),"property":local(p),"qualifier":local(q),"filler_or_cardinality":fmt(val),"axiom_provenance":prov,"provenance_url":link(s),"projection_status":""}
   if q in (OWL.someValuesFrom,OWL.allValuesFrom,OWL.hasValue) and isinstance(val,URIRef):
    add(local(s),local(p).split(":")[-1],local(val),"domain_relation","owl_restriction_"+local(q).split(":")[-1],prov,definition(s),link(s),str(s));rr["projection_status"]="conceptual_projection"
   elif q in (OWL.maxCardinality,OWL.minCardinality,OWL.cardinality):
    ranges=list(g.objects(p,RDFS.range))
    if len(ranges)==1 and isinstance(ranges[0],URIRef):
     # A max cardinality is not a requirement that the property exists.
     # A possible typed relation can be scoped, with explicit global range.
     add(local(s),local(p),local(ranges[0]),"domain_relation","owl_cardinality_plus_explicit_range",prov+"; "+ax(p,RDFS.range,ranges[0]),definition(s)+" "+definition(p),link(s)+" | "+link(p),str(s))
     rr["projection_status"]="typed_possible_relation_not_existence"
    else:rr["projection_status"]="audit_only_no_explicit_filler";exclude(s,p,val,"cardinality_without_named_range")
   else:rr["projection_status"]="audit_only";exclude(s,p,val,"unsupported_restriction_filler")
   restrictions.append(rr)
  if not found:exclude(s,p,r,"unsupported_restriction_qualifier")
 narrative,definitions,bysec=get_blocks(doc)
 assert narrative and definitions,"HTML prose parsing failed"
 for s,p,o,sid,anchor in CURATED:
  hit=next((t for t in bysec.get(sid,[]) if anchor.lower() in t.lower()),None)
  if not hit:
   exclusions.append({"subject":s,"predicate":p,"object":o,"reason":"curated_anchor_not_found:"+sid});continue
  add(s,p,o,"domain_relation","curated_model_prose","conceptual mapping; not an asserted RDF triple",hit,URL+"#"+sid)
 # Corpus-wide retrieval independent of provenance and label. Supplementary
 # natural-language class definitions are in one shared corpus, not subject lookup.
 blocks=narrative+definitions
 chunks=chunk_blocks(blocks);write_csv(out/"SAREF4WATR_context_chunks.csv",chunks)
 corpus="\n\n".join(t for t,u in blocks)
 (out/"SAREF4WATR_natural_language_domain.txt").write_text(corpus,encoding="utf-8")
 keys=sorted(rows); allrows=[]
 for key,(idx,scores) in zip(keys,retrieve(chunks,keys,a.retriever)):
  r=rows[key];r.update(record_id="SAREF4WATR-"+hashlib.sha256("\x1f".join(key).encode()).hexdigest()[:12],
   source="SAREF4WATR 2.1.1",label=1,triple="("+", ".join(key)+")",
   source_passage="\n\n".join(chunks[i]["text"] for i in idx),
   passage_ids=" | ".join(chunks[i]["chunk_id"] for i in idx),
   source_urls=" | ".join(dict.fromkeys(u for i in idx for u in chunks[i]["source_urls"].split(" | "))),
   retrieval_method="full_description" if len(chunks)==1 else "tfidf+"+a.retriever+" cosine, single-stage top3",
   retrieval_scores=json.dumps(scores),context_available=1)
  allrows.append(r)
 # Same relation-first design as ODRL. Explicit deterministic pilot sample.
 selected_types={"Water","WaterMeter","WaterInfrastructure","Tariff","WaterProperty","WaterAsset","WaterKind","Pump","Valve","DistributionSystem"}
 selected_subclasses={"Aquifer","Pump","WaterMeter","DistributionSystem","WaterDevice","Tank","Pipe","TreatmentPlant","WaterInfrastructure","HydroelectricPowerPlant","ChemicalProperty","TimeBasedTariff"}
 selected_schema={"appliesTo","hasBillingDate","hasBillingPeriod","hasStartTimestamp","forWeekDay","forDayInMonth"}
 # Keep only native parent on selected taxonomy if present; otherwise a reused
 # relevant parent. Avoid multi-parent oversampling.
 subclass_rows=[r for r in allrows if r["triple_type"]=="subclass" and r["subject"] in selected_subclasses]
 best={}
 for r in subclass_rows:
  s=r["subject"]
  if s not in best or (":" in best[s]["object"] and ":" not in r["object"]):best[s]=r
 # Prefer one representation for similar data-type relations; preserve other
 # variants in full candidate pool. Curated forms with conceptual names are
 # favored over duplicating same subject/predicate with a literal datatype.
 semantic_properties={"hasFabricationNumber","hasFirmwareVersion","hasHardwareVersion"}
 for r in allrows:
  t=r["triple_type"];s=r["subject"];p=r["predicate"];o=r["object"]
  keep=(t=="domain_relation" or t=="type" and s in selected_types or t=="subclass" and best.get(s)==r or t=="domain_range" and s in selected_schema)
  if t=="domain_relation" and p in semantic_properties and o=="rdfs:Literal":keep=False
  if (s,p,o)==("ThresholdBasedTariff","forVolumeFlow","VolumeFlow"):keep=False
  r["pilot_selected"]=int(keep);r["selection_reason"]="relation-focused pilot" if keep else "held out to limit repetitive schema/taxonomy or overlapping representations"
 fields=["record_id","source","subject","predicate","object","triple","source_passage","label","triple_type","extraction_method",
 "passage_ids","source_urls","retrieval_method","retrieval_scores","context_available","axiom_provenance","provenance_text",
 "provenance_url","ontology_uri","review_status","pilot_selected","selection_reason"]
 pilot=[r for r in allrows if r["pilot_selected"]]
 write_csv(out/"SAREF4WATR_positive_training_dataset.csv",pilot,fields)
 write_csv(out/"SAREF4WATR_model_inputs.csv",pilot,["record_id","subject","predicate","object","triple","source_passage","label"])
 write_csv(out/"SAREF4WATR_full_candidate_pool.csv",allrows,fields)
 write_csv(out/"SAREF4WATR_raw_axiom_audit.csv",raw)
 write_csv(out/"SAREF4WATR_projection_exclusions.csv",exclusions,["subject","predicate","object","reason"])
 write_csv(out/"SAREF4WATR_owl_restrictions.csv",restrictions)
 write_csv(out/"SAREF4WATR_controlled_vocabulary_review.csv",members)
 stats={"input_sha256":{f:hashlib.sha256((inp/f).read_bytes()).hexdigest() for f in FILES},
 "rdf_statements":len(g),"native_classes":len(classes),"native_properties":len(props),"deprecated_entities":len(dep),
 "owl_restrictions":len(restrictions),"restriction_projection_status":dict(Counter(r["projection_status"] for r in restrictions)),
 "raw_disposition":dict(Counter(r["disposition"] for r in raw)),"projection_or_curated_exclusions":dict(Counter(r["reason"] for r in exclusions)),
 "full_pool":len(allrows),"full_pool_types":dict(Counter(r["triple_type"] for r in allrows)),
 "pilot_count":len(pilot),"pilot_types":dict(Counter(r["triple_type"] for r in pilot)),"held_out_count":len(allrows)-len(pilot),
 "missing_context":sum(not r["source_passage"] for r in allrows),"excluded_for_missing_context":0,"chunks":len(chunks),
 "words":len(corpus.split()),"narrative_words":sum(len(t.split()) for t,u in narrative),"definition_words":sum(len(t.split()) for t,u in definitions),
 "retriever":a.retriever,"curated_prose_mappings":len(CURATED),"curated_anchor_matches":len(CURATED)-sum(r["reason"].startswith("curated_anchor_not_found") for r in exclusions),
 "unique_pilot_contexts":len({r["source_passage"] for r in pilot})}
 (out/"SAREF4WATR_extraction_statistics.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
 assert len({r["triple"] for r in allrows})==len(allrows)
 assert all(r["source_passage"] and r["label"]==1 for r in allrows)
 assert all(c["text"] in ws(corpus) for c in chunks)
 assert all(r["source_passage"]=="\n\n".join(next(c["text"] for c in chunks if c["chunk_id"]==i) for i in r["passage_ids"].split(" | ")) for r in allrows)
 assert sum(stats["raw_disposition"].values())==len(g)
 print(json.dumps(stats,indent=2))
if __name__=="__main__":main()
