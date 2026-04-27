"""
Radiology Prior Study Relevance Prediction API
Predicts whether a prior radiology study is relevant for a radiologist
reading the current study.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import re
import logging

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Body region keywords ────────────────────────────────────────────────────

BODY_KEYWORDS = {
    'BRAIN':            ['BRAIN', 'INTRACRANIAL', 'CEREBR', 'ENCEPHAL'],
    'HEAD':             ['HEAD', 'SKULL', 'FACIAL', 'ORBIT', 'SINUS', 'EAR',
                         'TEMPORAL', 'MASTOID', 'PITUITARY', 'SELLAR'],
    'NECK':             ['NECK', 'THYROID', 'CAROTID', 'SOFT TISSUE NECK', 'LARYN'],
    'CHEST':            ['CHEST', 'LUNG', 'PULMONARY', 'THORAX', 'MEDIASTIN',
                         'PLEURA', 'TRACHEA', 'BRONCH'],
    'BREAST':           ['BREAST', 'MAM', 'MAMMOG'],
    'CARDIAC':          ['CARDIAC', 'HEART', 'CORONARY', 'MYO', 'MYOCARD',
                         'ECHO', 'CARDIO', 'AORTA', 'AORTIC', 'PERICARDI',
                         'VENTRIC', 'ATRIAL', 'ANGIOCARD', 'PERFUSION'],
    'ABDOMEN':          ['ABD', 'ABDOMEN', 'LIVER', 'GALLBLAD', 'PANCREA',
                         'SPLEEN', 'STOMACH', 'RENAL', 'KIDNEY', 'ADRENAL',
                         'HEPAT', 'BILE', 'BILIARY', 'RETROPERITON'],
    'PELVIS':           ['PELV', 'BLADDER', 'PROSTATE', 'UTERUS', 'OVARI',
                         'CERVIX', 'COLON', 'RECTUM', 'BOWEL', 'SIGMOID',
                         'ENDOMETRI', 'VAGINA'],
    'SPINE_CERVICAL':   ['CERVICAL SPINE', 'C-SPINE', 'C SPINE', 'CERVICAL SP'],
    'SPINE_THORACIC':   ['THORACIC SPINE', 'T-SPINE', 'T SPINE', 'THORACIC SP'],
    'SPINE_LUMBAR':     ['LUMBAR', 'L-SPINE', 'LUMBOSACRAL', 'SACRAL', 'SACRUM',
                         'COCCYX', 'LSSP'],
    'SHOULDER':         ['SHOULDER', 'ROTATOR', 'CLAVICLE', 'ACROMI', 'SCAPULA'],
    'ELBOW':            ['ELBOW'],
    'FOREARM':          ['FOREARM', 'RADIUS', 'ULNA'],
    'WRIST':            ['WRIST', 'CARPAL'],
    'HAND':             ['HAND', 'FINGER', 'THUMB', 'METACARP', 'PHALANX'],
    'HIP':              ['HIP', 'FEMUR', 'FEMORAL', 'ACETABUL', 'SACROILIAC'],
    'KNEE':             ['KNEE', 'PATELLA', 'MENISCUS', 'TIBIAL PLATEAU'],
    'LEG':              ['TIBIA', 'FIBULA', 'LEG '],
    'ANKLE':            ['ANKLE', 'CALCANEUS', 'METATARS', 'ACHILLES'],
    'FOOT':             ['FOOT', 'TOE ', 'TOES', 'PLANTAR'],
    'WHOLE_BODY':       ['WHOLE BODY', 'TOTAL BODY', 'SKULL TO THIGH',
                         'SKULL TO TOE', 'SKULL-THIGH'],
    'VASCULAR':         ['AORTAILIAC', 'ILIAC', 'FEMORAL ART', 'PERIPHERAL VASC',
                         'VENOUS', 'VEIN', 'DVT', 'RUNOFF'],
}

MODALITY_GROUPS = {
    'CT':     ['CT ', 'CT,', 'CTA', 'COMPUTED TOM', 'CT/'],
    'MRI':    ['MRI', 'MR ', 'MR,', 'MAGNETIC RES', 'MRA'],
    'XR':     ['XR ', 'XR,', 'X-RAY', 'RADIOGRAPH', 'PLAIN FILM', ' PA/', ' AP/',
               'PLAIN ', '2V ', '3V ', '1V '],
    'US':     ['US ', 'US,', 'ULTRA', 'SONO', 'DOPPLER', 'ECHO '],
    'NM':     ['NM ', 'NUCLEAR', 'SPECT', 'SCINTIG', 'BONE SCAN', 'THYROID SCAN',
               'HEPATOBIL', 'GALLIUM', 'INDIUM'],
    'PET':    ['PET', 'F18', 'FDG', 'PIFLU', 'DOTATATE', 'PSMA'],
    'MAM':    ['MAM', 'MAMMOG', 'TOMO'],
    'FLUORO': ['FLUORO', 'BARIUM', 'SWALLOW', 'ENEMA', 'FISTULO', 'CYSTOG',
               'RETROGRADE PYELO', 'ARTHROGRAM'],
    'DXA':    ['DEXA', 'DXA', 'BONE DENSITY', 'DENSITOMETRY'],
    'IR':     ['BIOPSY', 'ASPIRATION', 'DRAINAGE', 'ABLATION', 'EMBOLIZ',
               'ANGIOPLASTY', 'STENT'],
}


def get_body_regions(description: str) -> set:
    desc = description.upper()
    regions = set()
    for region, keywords in BODY_KEYWORDS.items():
        for kw in keywords:
            if kw in desc:
                regions.add(region)
    return regions


def get_modality(description: str) -> str:
    desc = description.upper()
    for mod, keywords in MODALITY_GROUPS.items():
        for kw in keywords:
            if kw in desc:
                return mod
    return 'OTHER'


def predict_relevance(current_desc: str, prior_desc: str) -> bool:
    """
    Rule-based relevance prediction:
    - If the prior study covers the same body region(s) as the current study,
      it is relevant.
    - Special cases:
        * Whole-body studies are relevant to almost any current study.
        * Cardiac/chest overlap is treated carefully.
        * BREAST is its own isolated domain.
    """
    curr_regions = get_body_regions(current_desc)
    prior_regions = get_body_regions(prior_desc)

    # Whole-body priors: relevant unless current is very specific non-overlapping
    if 'WHOLE_BODY' in prior_regions:
        return True
    if 'WHOLE_BODY' in curr_regions:
        return True

    # Breast is its own world
    curr_has_breast = 'BREAST' in curr_regions
    prior_has_breast = 'BREAST' in prior_regions
    if curr_has_breast or prior_has_breast:
        return curr_has_breast and prior_has_breast

    # General rule: overlapping regions → relevant
    overlap = curr_regions & prior_regions
    if overlap:
        return True

    # Chest ↔ Cardiac adjacency
    chest_cardiac = {'CHEST', 'CARDIAC'}
    if curr_regions & chest_cardiac and prior_regions & chest_cardiac:
        return True

    # Abdomen ↔ Pelvis adjacency (often scanned together)
    abd_pelv = {'ABDOMEN', 'PELVIS'}
    if curr_regions & abd_pelv and prior_regions & abd_pelv:
        return True

    # Brain ↔ Head adjacency
    brain_head = {'BRAIN', 'HEAD'}
    if curr_regions & brain_head and prior_regions & brain_head:
        return True

    return False


# ─── Request / Response counters for debugging ───────────────────────────────

_stats = {"requests": 0, "cases": 0, "priors": 0}


@app.route("/predict", methods=["POST"])
def predict():
    global _stats

    try:
        body = request.get_json(force=True)
    except Exception as e:
        return jsonify({"error": f"Invalid JSON: {e}"}), 400

    if not body or "cases" not in body:
        return jsonify({"error": "Missing 'cases' field"}), 400

    _stats["requests"] += 1
    predictions = []

    for case in body["cases"]:
        case_id = case.get("case_id", "")
        current_study = case.get("current_study", {})
        prior_studies = case.get("prior_studies", [])

        current_desc = current_study.get("study_description", "")

        _stats["cases"] += 1
        _stats["priors"] += len(prior_studies)

        for prior in prior_studies:
            study_id = prior.get("study_id", "")
            prior_desc = prior.get("study_description", "")

            is_relevant = predict_relevance(current_desc, prior_desc)

            predictions.append({
                "case_id": case_id,
                "study_id": study_id,
                "predicted_is_relevant": is_relevant,
            })

    logger.info(
        f"Request #{_stats['requests']}: "
        f"{len(body['cases'])} cases, {len(predictions)} predictions | "
        f"Totals: req={_stats['requests']}, cases={_stats['cases']}, priors={_stats['priors']}"
    )

    return jsonify({"predictions": predictions})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "stats": _stats})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
