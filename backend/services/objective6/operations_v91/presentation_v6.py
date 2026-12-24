"""Local, dependency-free presentation of the existing Copilot evidence.
Does not modify the answer generation, model or retrieval engine.
"""
import math
import re
from decimal import Decimal
from urllib.parse import urlsplit

CITATION = re.compile(r"\[\s*(C:[A-Za-z0-9_.:-]+|T\d+)\s*\]")
# Explicit delimiters; never treat ordinary parentheses or money as equations.
MATH = re.compile(r"\\\[(.*?)\\\]|\\\((.*?)\\\)|(?<!\$)\$\$(.*?)\$\$", re.S)
OPS = {"times":"×","cdot":"·","div":"÷","pm":"±","mp":"∓","le":"≤","leq":"≤","ge":"≥","geq":"≥","approx":"≈","neq":"≠","%":"%","&":"&","_":"_","{":"{","}":"}"," ":" ",",":" ",";":" ","!":"","quad":" ","qquad":"  ","left":"","right":""}
SUB = str.maketrans("0123456789+-=()","₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
SUP = str.maketrans("0123456789+-=()","⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")

def linear_math(source):
    """Convert a supported fraction/operator/text subset without evaluating math.
    Unsupported formula commands cause the whole formula to be retained verbatim
    in technical details rather than silently mangled.
    """
    if len(source)>6000:
        raise ValueError("Formula too long")
    i=0
    def group(depth):
        nonlocal i
        if depth>30: raise ValueError("Formula nesting")
        while i<len(source) and source[i].isspace(): i+=1
        if i>=len(source): raise ValueError("Missing argument")
        if source[i]=="{":
            i+=1
            return sequence(True,depth+1)
        ch=source[i]; i+=1
        if ch=="\\": raise ValueError("Unsupported unbraced command")
        return ch
    def sequence(closed=False,depth=0):
        nonlocal i
        if depth>30: raise ValueError("Formula nesting")
        items=[]
        while i<len(source):
            ch=source[i]; i+=1
            if ch=="}":
                if not closed: raise ValueError("Unexpected brace")
                return "".join(items)
            if ch=="{":
                items.append(sequence(True,depth+1))
            elif ch=="\\":
                m=re.match(r"[A-Za-z]+|.",source[i:],re.S)
                if not m: raise ValueError("Missing command")
                cmd=m.group(); i+=len(cmd)
                if cmd in OPS: items.append(OPS[cmd])
                elif cmd in ("text","mathrm","mathbf","mathit","operatorname","textbf"): items.append(group(depth))
                elif cmd in ("frac","dfrac","tfrac"):
                    n,d=group(depth),group(depth)
                    items.append(f"({n}/{d})")
                elif cmd=="sqrt": items.append("√("+group(depth)+")")
                else: raise ValueError("Unsupported command")
            elif ch in "_^":
                value=group(depth)
                if re.fullmatch(r"[0-9+\-=()]+",value):
                    items.append(value.translate(SUB if ch=="_" else SUP))
                else: items.append(ch+"("+value+")")
            else: items.append(ch)
        if closed: raise ValueError("Unclosed group")
        return "".join(items)
    return re.sub(r"[\t\n\r ]+"," ",sequence()).strip()

def safe_url(*candidates):
    for candidate in candidates:
        if not isinstance(candidate,str): continue
        try:
            p=urlsplit(candidate.strip())
            if p.scheme in ("https","http") and p.hostname and not p.username and not p.password and not any(c.isspace() for c in candidate.strip()):
                return candidate.strip()
        except ValueError: pass
    return ""

def format_number(n):
    value=format(Decimal(str(n)),",f")
    if "." in value: value=value.rstrip("0").rstrip(".")
    return value.replace(","," ").replace(".",",")

def make_presentation(raw_answer, references, trace=()):
    answer=str(raw_answer or "")
    doc_groups={}
    tools=[]
    refs_by_id={}
    for x in references or []:
        if isinstance(x,dict) and x.get("citation_id"):
            refs_by_id.setdefault(str(x["citation_id"]),x)
    traces={}
    for t in trace or []:
        if isinstance(t,dict) and t.get("evidence_id"): traces[str(t["evidence_id"])]=t
    missing=[]
    # Number only documents actually cited in the answer; group sibling chunks.
    def citation(m):
        cid=m.group(1)
        ref=refs_by_id.get(cid)
        if ref is None:
            if cid not in missing: missing.append(cid)
            return "[Référence non vérifiée]"
        if ref.get("type")=="document":
            group=re.sub(r"_CH\d+$","",cid)
            if group not in doc_groups:
                title=str(ref.get("title") or "Document sans titre fourni")
                doc_groups[group]={"label":str(len(doc_groups)+1),"title":title,"url":safe_url(ref.get("url"),ref.get("source_locator"),ref.get("source_file")),"chunks":[],"pages":[]}
            d=doc_groups[group]
            if cid not in d["chunks"]: d["chunks"].append(cid)
            if ref.get("page_number") not in (None,"") and str(ref["page_number"]) not in d["pages"]: d["pages"].append(str(ref["page_number"]))
            return "["+d["label"]+"]"
        if ref.get("type")=="scientific_tool":
            return "[Outil "+cid[1:]+"]"
        if cid not in missing: missing.append(cid)
        return "[Référence non vérifiée]"
    answer=CITATION.sub(citation,answer)
    unsupported=[]
    def math_replace(m):
        raw=next(x for x in m.groups() if x is not None)
        try: return linear_math(raw)
        except ValueError:
            unsupported.append(m.group())
            return "[Formule technique "+str(len(unsupported))+" — voir détails]"
    answer=MATH.sub(math_replace,answer).replace("**","")
    # Use the actual returned traces, not the LLM's prose, to show executed tools.
    calculations=[]
    cited_ids=set(CITATION.findall(str(raw_answer or "")))
    for cid,t in traces.items():
        name=t.get("tool")
        if name not in ("calculate_jet_co2","search_scientific_knowledge"): continue
        response=t.get("response") or {}
        label="Outil "+cid[1:] if re.fullmatch(r"T\d+",cid) else cid
        success=t.get("success") is True
        ref=refs_by_id.get(cid,{})
        tool={"label":label,"name":"Calcul du CO₂ de combustion (Jet A-1)" if name=="calculate_jet_co2" else "Recherche documentaire scientifique","success":success,"source":str(ref.get("source") or response.get("source") or ""),"id":cid,"cited":cid in cited_ids}
        tools.append(tool)
        if success and name=="calculate_jet_co2":
            r=response.get("result")
            if isinstance(r,dict):
                vals=[r.get(k) for k in ("fuel_kg","emission_factor_kg_co2_per_kg_fuel","combustion_co2_kg")]
                if all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in vals):
                    f,e,c=vals
                    calculations.append({"label":label,"formula":f"{format_number(f)} kg × {format_number(e)} kg CO₂/kg = {format_number(c)} kg CO₂","value":format_number(c)+" kg de CO₂","detail":format_number(Decimal(str(c))/1000)+" t de CO₂ de combustion"})
    # Recorded example or a legacy response may have tool evidence without live traces.
    for cid,ref in refs_by_id.items():
        if ref.get("type")=="scientific_tool" and cid in cited_ids and cid not in traces:
            tools.append({"label":"Outil "+cid[1:],"name":str(ref.get("tool") or "Outil scientifique"),"success":None,"source":str(ref.get("source") or ""),"id":cid,"cited":True})
    documents=list(doc_groups.values())
    retrieved_unused=[cid for cid,ref in refs_by_id.items() if ref.get("type")=="document" and cid not in cited_ids]
    notes=[]
    if not documents: notes.append("Aucune source documentaire citée dans cette réponse. Les calculs peuvent reposer uniquement sur un outil.")
    if missing: notes.append("Certaines références ne correspondent pas aux preuves renvoyées par le moteur.")
    if unsupported: notes.append("Certaines formules utilisent une notation non prise en charge ; la notation originale reste accessible.")
    return {"answer":answer,"documents":documents,"tools":tools,"calculations":calculations,"notes":notes,"retrieved_unused":len(retrieved_unused),"missing":missing,"unsupported":unsupported}
