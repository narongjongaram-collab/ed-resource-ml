"""Rules that turn free-text exam names and drug names into ESI resource types.

ESI resource definition (ESI Implementation Handbook): one resource each for
  laboratory tests, ECG, imaging by type (plain X-ray, CT, MRI, ultrasound, angiography/fluoroscopy),
  IV fluids for hydration, IV/IM/nebulized medication (all together = one), specialty consultation,
  simple procedure (1) or complex procedure (2).
NOT resources: history and physical, point-of-care tests, saline/heparin lock, oral medication,
  tetanus immunization, prescription refills, simple wound care, crutches/splints/slings.

Not observable in MIMIC-IV-ED + MIMIC-IV-Note: ECG, specialty consultation, most procedures,
IV fluids given from ward stock. Those are reported as limitations.

Medication route is not recorded in pyxis, so three nested definitions are produced:
    strict   : route explicit in the dispensed product name (VIAL, SYR, BAG, AMP, Neb, ... or "IV")
    primary  : strict + drugs that are in practice parenteral (e.g. vancomycin, ceftriaxone, morphine)
    liberal  : primary + drugs with mixed oral/parenteral use (e.g. ondansetron, acetaminophen)
               + local-anesthetic/jelly products as a proxy for a simple procedure (laceration, Foley)
"""
from __future__ import annotations

import re

# ----------------------------------------------------------------------------- imaging

MODALITIES = ["XR", "CT", "MRI", "US", "NUC", "FLUORO"]   # each counts as one resource if present

_MODIFIER = re.compile(
    r"^-\s?\d{2}\b|^-\s?[A-Z]{2}\b|OUTSIDE FILMS|FEE ADJUSTED|SECOND OPINION|3D RENDERING|"
    r"MOD SEDATION|ADD'?L|^EA\b|^___|^F/U TRANS|FOLLOW-UP|^REPEAT|^NON-TUNNELED$|^TUNNELED|^GROIN|"
    r"^INITAL|^SEL CATH|^LIMITED|^SKULL AP&LAT/C-SP")
_INOR = re.compile(r"\bIN O\.?R\.?\b|IN OR\b|NAILING|WITHOUT RADIOLOGIST")
_IR = re.compile(
    r"A-GRAM|ANGIO|EMBO|THROMB|\bCATH\b|\bTUBE\b|STENT|DRAIN|PICC|NEPHROSTOMY|\bPTA\b|PLACE|PLMT|"
    r"INTRO |EXCH|PARACENTESIS|LUMBAR PUNCTURE|BIOPSY|GUID|INJ/ASP|REPLACE|CHANGE|REM/|"
    r"\bAVF\b|CENTRAL LINE|PERC |PERQ|\bPSA\b|VERTEBRAL|CAROTID/INOM|SELECTIVE|ART M-")
_MRI = re.compile(r"^(MR|MRI|MRA|MRV|MRCP)\b")
_CT = re.compile(r"^(CT|CTA|CTU)\b|^CT-|^ED CODE STROKE ONLY CT|^ED STROKE CTA|^STROKE PROTOCOL")
_US = re.compile(
    r"\bU\.?S\.?\b|ULTRASOUND|DUPLEX|\bDUP\b|DOPP|VEINS|VASCULAR US|\bOB\b|TRANSVAG|NON-OBSTETRIC|"
    r"^PELVIS LIMITED|^PANCREAS|SPLEEN|THYROID|^AORTA AND BRANCHES|CAROTID SERIES|FULL FETAL|"
    r"RETROPERITONEAL LIMITED|^CT-?\s?GUID")
_NUC = re.compile(r"\bNUC|\bV/?Q\b|HIDA|\bPET\b|SPECT|SCINTI|BONE SCAN")
_FLUORO = re.compile(
    r"FLUORO|\bUGI\b|BARIUM|SWALLOW|^ESOPHAGUS|UROGRAPHY|\bSBFT\b|BAS/UGI|ENTEROGRAPHY")
_XR = re.compile(
    r"CHEST|ABD|PELVIS|KNEE|ANKLE|FOOT|SHOULDER|WRIST|HAND|FINGER|THUMB|TOE|SPINE|TIB/FIB|FEMUR|"
    r"ELBOW|FOREARM|HUMERUS|HIP|\bRIB|CLAVICLE|SCAPULA|STERNUM|SACRUM|COCCYX|HEEL|PATELLA|SKULL|"
    r"MANDIBLE|NASAL|ORBIT|TEETH|SINUS|FACIAL|NECK SOFT|TRAUMA #|SHUNT|ACUTE ABD|C-SPINE|T-SPINE|"
    r"L-SPINE|\bAP\b|\bLAT\b|TUBE CHECK")


def classify_exam(name: str | None) -> str:
    """Return one of XR, CT, MRI, US, NUC, FLUORO, PROCEDURE, MODIFIER, OTHER."""
    if name is None:
        return "OTHER"
    n = str(name).upper().strip()
    if not n:
        return "OTHER"
    if "3D RENDERING" not in n:
        if _MRI.search(n):
            return "MRI"
        if _CT.search(n):
            return "CT"
    if _MODIFIER.search(n):
        return "MODIFIER"
    if n.startswith("CHEST") or "TUBE CHECK" in n:
        return "XR"
    if _INOR.search(n):
        return "PROCEDURE"
    if _US.search(n):
        return "PROCEDURE" if "GUID" in n else "US"
    if _NUC.search(n):
        return "NUC"
    if _IR.search(n):
        return "PROCEDURE"
    if _FLUORO.search(n):
        return "FLUORO"
    if _XR.search(n):
        return "XR"
    return "OTHER"


# ----------------------------------------------------------------------------- medications

_PROXY_JELLY = re.compile(r"jelly|urojet|glydo|\buj?et\b|\bujet\b")
_EXCLUDE = re.compile(
    r"flush|sterile water|barium|readi-cat|gastroview|diatrizoate|tetanus|rabies|vaccine|nicotine|"
    r"multivit|\bpatch\b|\bptch\b|oxymetazoline|simethicone|aluminum-magnesium|aluminum-mag|donnatol|"
    r"lidocaine viscous|^lidocaine 5%|insulin|^lidocaine\b.*(patch|ptch)")
_ORAL = re.compile(
    r"\b(tab|tabs|cap|odt|pkt|udcup|elixir|liquid|oral|supp|sl|inhaler|inh|powder|chewable|po|spbl|"
    r"rectal|susp|syrup|sr|xl|er|dr|ec)\b|\(po\)|disintegrati|delayed release|extended")
_PARENTERAL_FORM = re.compile(
    r"\b(vial|syr|bag|amp|mbp|premix|piggyback|inj|injection|iv|mini bag|pen|auto injector|neb)\b|"
    r"\d\s*(mg|mcg|g|gm|unit|units|meq)\s*/\s*\d*\.?\d*\s*ml")
_NATURE = re.compile(
    r"^(pantoprazole sodium|clindamycin phosphate|penicillin g|vancomyc|cefepim|cefTRIAXone|ceftriaxon|cefazolin|cefazol|piperacillin|ampicillin-sulbactam|"
    r"heparin sodium|norepinephrin|propofol|midazolam|fentanyl|ketamine|morphine|hydromorphone|"
    r"ketorolac|dextrose 50|magnesium sulf|calcium gluc|hydrocortisone na|methylprednisolone so|"
    r"dexamethasone sod|nicardipine|enoxaparin|naloxone|octreotide|etomidate|succinylcholine|"
    r"rocuronium|vecuronium|adenosine|atropine|epinephrin|sodium bicarb|mannitol|vasopressin|"
    r"phenylephrine|dopamine|dobutamine|nitroprusside|esmolol|tranexamic|ceftazidim|meropenem|"
    r"imipenem|ertapenem|gentamicin|tobramycin|aztreonam|daptomycin|linezolid|"
    r"phenytoin|fosphenytoin|lacosamide|valproate|argatroban|bivalirudin|alteplase|tenecteplase)",
    re.I)
_MIXED = re.compile(
    r"^(ondansetron|acetaminophen|lorazepam|diazepam|diphenhydramine|famotidine|metoclopramide|"
    r"prochlorperazine|promethazine|haloperidol|olanzapine|labetalol|metoprolol tartrate|diltiazem|"
    r"azithromycin|metronidazole|ciprofloxacin|levofloxacin|levetiracetam|dexamethasone|furosemide|"
    r"pantoprazole|phytonadione|thiamine|hydralazine|clindamycin|acyclovir|potassium chloride|"
    r"nitroglycerin|amiodarone|ampicillin|hydroxyzine|chlorpromazine|ziprasidone|"
    r"droperidol|methylprednisolone|solu|ranitidine|valproic|lacosamide|fluconazole)", re.I)
_FLUID_NAME = re.compile(r"sodium chloride|lactated|ringer|normal saline|\bd5\b|dextrose 5%|\bnacl\b")


def classify_drug(name: str | None) -> str:
    """Return one of: parenteral_explicit, parenteral_nature, mixed, fluid, proc_proxy,
    not_resource, unclassified, none."""
    if name is None or not str(name).strip():
        return "none"
    n = re.sub(r"\s+", " ", str(name).lower().strip())

    if re.search(r"ophth|ointment|topical|otic|drops|acetaminophen[- ]|acetaminophen w/|penicillin v|"
                 r"immediate rel", n):
        return "not_resource"
    if re.search(r"for dilution|\(in ns\)|\(ns\)", n) and not re.search(r"tab|cap", n):
        return "parenteral_explicit"
    if n.startswith("lidocaine") and "viscous" not in n and not re.search(r"patch|ptch|5%", n):
        return "proc_proxy"                       # injectable local anesthetic or jelly
    if _EXCLUDE.search(n):
        return "not_resource"
    if _FLUID_NAME.search(n):
        if "3%" in n:
            return "parenteral_explicit"          # hypertonic saline = IV medication
        if "mini bag" in n:
            return "not_resource"                 # carrier for IV antibiotics
        m = re.search(r"(\d[\d,]*)\s*ml", n)
        vol = int(m.group(1).replace(",", "")) if m else 0
        return "fluid" if vol >= 250 else "not_resource"
    if re.search(r"\bneb\b|auto injector|\bpen\b", n):
        return "parenteral_explicit"              # nebulized or IM auto-injector
    if _ORAL.search(n):
        return "not_resource"
    if _PARENTERAL_FORM.search(n):
        return "parenteral_explicit"
    if _NATURE.search(n):
        return "parenteral_nature"
    if _MIXED.search(n):
        return "mixed"
    return "unclassified"
