import streamlit as st
import time
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

from src.paths import CHROMA_DIR
from src.recommenders.method_a.baseline import retrieve as retrieve_method_a
from src.recommenders.method_b.hybrid import retrieve as retrieve_method_b

st.set_page_config(page_title="HeartMatch Recommender", page_icon="🫀", layout="wide")

# --- 1. CACHING & DB CONNECTION ---
@st.cache_resource
def load_pretrained():
    return SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')


@st.cache_resource
def load_finetuned(path: str):
    return SentenceTransformer(path)

@st.cache_resource
def init_db(collection_name: str = "heartmatch_trials"):
    # Connect to the persistent database on disk, do NOT load into RAM
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(name=collection_name)

# --- 2. SIDEBAR CONTROLS ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3004/3004451.png", width=100)
st.sidebar.title("System Controls")
patient_age = st.sidebar.number_input("Patient Age (Years)", min_value=0.0, max_value=120.0, value=55.0, step=1.0)
patient_sex = st.sidebar.selectbox("Biological Sex", ["MALE", "FEMALE", "ALL"])
patient_condition = st.sidebar.text_input("Primary Condition", value="Heart Failure")
top_k = st.sidebar.slider("Max Results to Show (Top-K)", min_value=1, max_value=10, value=5)
method = st.sidebar.radio("Recommendation Method", ["Method A - Baseline Semantic", "Method B - Hybrid Reranking"], index=1)
compare_methods = st.sidebar.checkbox("Compare Methods A vs B", value=False)
model_choice = st.sidebar.radio(
    "Model to Use",
    ["Pretrained: pritamdeka/S-PubMedBert-MS-MARCO", "Fine-tuned: models/finetuned_cardio_model"],
    index=1,
)
finetuned_path = st.sidebar.text_input("Fine-tuned model path", value="models/finetuned_cardio_model")
cross_encoder_path = st.sidebar.text_input("Cross-encoder model path", value="cross-encoder/stsb-roberta-large")
use_cross_encoder = st.sidebar.checkbox("Use Cross-Encoder reranking", value=False)

st.title("🫀 HeartMatch: Clinical Trial Recommender")
st.caption("Use the condition field for explicit matching and the medical profile for semantic similarity.")
patient_query = st.text_area(
    "Patient Medical Profile / Symptoms:",
    value="The patient has fatigue, shortness of breath, and a history of hypertension. They are looking for a trial focused on treatment options and monitoring.",
    height=120,
)

# Load model and DB after user has selected model options
with st.spinner("Waking up AI and connecting to Vector DB..."):
    model_label = ""
    collection_name = "heartmatch_trials"
    try:
        if model_choice.startswith("Fine-tuned"):
            model = load_finetuned(finetuned_path)
            model_label = f"Fine-tuned ({finetuned_path})"
            collection_name = "heartmatch_trials_finetuned"
        else:
            model = load_pretrained()
            model_label = "Pretrained (pritamdeka/S-PubMedBert-MS-MARCO)"
            collection_name = "heartmatch_trials"
    except Exception as e:
        st.warning(f"Could not load fine-tuned model at {finetuned_path}: {e}. Falling back to pretrained baseline.")
        model = load_pretrained()
        model_label = "Pretrained (pritamdeka/S-PubMedBert-MS-MARCO)"
        collection_name = "heartmatch_trials"

    selected_collection = init_db(collection_name=collection_name)
    method_b_cross_encoder = None
    if use_cross_encoder:
        try:
            method_b_cross_encoder = CrossEncoder(cross_encoder_path)
        except Exception as e:
            st.warning(f"Could not load cross-encoder {cross_encoder_path}: {e}. Continuing without reranking.")

# Show chosen model in sidebar
st.sidebar.markdown("**Model In Use:**")
st.sidebar.write(model_label)

# --- 3. SEARCH ENGINE LOGIC ---
def _primary_raw_score(item: dict) -> float:
    # prefer rerank_score (cross-encoder), then final_score, then hybrid, then semantic
    try:
        if item.get("rerank_score") is not None:
            return float(item.get("rerank_score"))
        if item.get("final_score") is not None:
            return float(item.get("final_score"))
        if item.get("hybrid_score") is not None:
            return float(item.get("hybrid_score"))
        return float(item.get("semantic_score", 0.0))
    except Exception:
        return 0.0


def _badge_and_label(norm_score: float, tightened: bool = False) -> tuple[str, str]:
    # tightened thresholds for cross-encoder
    high = 0.75 if tightened else 0.80
    mid = 0.60
    if norm_score >= high:
        return ("🟢 High", "green")
    if norm_score >= mid:
        return ("🟡 Medium", "orange")
    return ("🔴 Low", "red")


def _normalize_and_annotate(results_list: list) -> list:
    # attach `display_score` (0-1) and badge text/color to each result
    if not results_list:
        return results_list
    try:
        raw_scores = [_primary_raw_score(r) for r in results_list]
        mn = min(raw_scores)
        mx = max(raw_scores)
        span = mx - mn if mx > mn else 1.0
        annotated = []
        for r, raw in zip(results_list, raw_scores):
            normalized = (raw - mn) / span
            tightened = True if r.get("rerank_score") is not None else False
            badge_text, badge_color = _badge_and_label(normalized, tightened)
            r["display_score"] = normalized
            r["display_badge"] = badge_text
            r["display_badge_color"] = badge_color
            annotated.append(r)
        return annotated
    except Exception:
        return results_list
if st.button("🔍 Run Recommender Engine", type="primary"):
    start_time = time.time()

    structured_query = (
        f"A {int(patient_age)}-year-old {patient_sex.lower()} patient recently diagnosed with {patient_condition}. "
        f"{patient_query}"
    ).strip()

    # If compare checkbox is selected, run both methods and show side-by-side
    if compare_methods:
        results_a = retrieve_method_a(
            collection=selected_collection,
            model=model,
            patient_query=structured_query,
            patient_age=patient_age,
            patient_sex=patient_sex,
            top_k=top_k,
        )
        results_b = retrieve_method_b(
            collection=selected_collection,
            model=model,
            patient_query=structured_query,
            patient_age=patient_age,
            patient_sex=patient_sex,
            top_k=top_k,
            cross_encoder=method_b_cross_encoder,
        )
        results_a = _normalize_and_annotate(results_a)
        results_b = _normalize_and_annotate(results_b)
    else:
        if method.startswith("Method A"):
            filtered_results = retrieve_method_a(
                collection=selected_collection,
                model=model,
                patient_query=structured_query,
                patient_age=patient_age,
                patient_sex=patient_sex,
                top_k=top_k,
            )
        else:
            filtered_results = retrieve_method_b(
                collection=selected_collection,
                model=model,
                patient_query=structured_query,
                patient_age=patient_age,
                patient_sex=patient_sex,
                top_k=top_k,
                cross_encoder=method_b_cross_encoder,
            )
        filtered_results = _normalize_and_annotate(filtered_results)
    
    execution_time = time.time() - start_time
    
    # --- helper: choose which raw score to use as primary for display (raw, un-normalized)
    def _primary_raw_score(item: dict) -> float:
        # prefer rerank_score (cross-encoder), then final_score, then hybrid, then semantic
        if item.get("rerank_score") is not None:
            return float(item.get("rerank_score"))
        if item.get("final_score") is not None:
            return float(item.get("final_score"))
        if item.get("hybrid_score") is not None:
            return float(item.get("hybrid_score"))
        return float(item.get("semantic_score", 0.0))

    def _badge_and_label(norm_score: float, tightened: bool = False) -> tuple[str, str]:
        # tightened thresholds for cross-encoder
        high = 0.75 if tightened else 0.80
        mid = 0.60
        if norm_score >= high:
            return ("🟢 High", "green")
        if norm_score >= mid:
            return ("🟡 Medium", "orange")
        return ("🔴 Low", "red")

    def _normalize_and_annotate(results_list: list) -> list:
        # attach `display_score` (0-1) and badge text/color to each result
        if not results_list:
            return results_list
        raw_scores = [_primary_raw_score(r) for r in results_list]
        mn = min(raw_scores)
        mx = max(raw_scores)
        span = mx - mn if mx > mn else 1.0
        annotated = []
        for r, raw in zip(results_list, raw_scores):
            normalized = (raw - mn) / span
            tightened = True if r.get("rerank_score") is not None else False
            badge_text, badge_color = _badge_and_label(normalized, tightened)
            r["display_score"] = normalized
            r["display_badge"] = badge_text
            r["display_badge_color"] = badge_color
            annotated.append(r)
        return annotated

    # --- 4. DISPLAY RESULTS ---
    if compare_methods:
        if not results_a and not results_b:
            st.warning("⚠️ Neither method returned any trials for the given query.")
        else:
            st.success(f"⚡ Search completed in {execution_time:.4f} seconds. Showing comparison of Method A vs Method B using {model_label}.")
            # Show side-by-side comparison: iterate up to top_k and show each rank from both methods
            max_rows = max(len(results_a or []), len(results_b or []))
            for i in range(max_rows):
                left = results_a[i] if results_a and i < len(results_a) else None
                right = results_b[i] if results_b and i < len(results_b) else None
                row_col_a, row_col_b = st.columns([1, 1])
                with row_col_a:
                    if left:
                        la_meta = left["metadata"]
                        st.markdown(f"**A — Rank {i+1}:** {la_meta['Title']}")
                        st.write(f"NCT: `{left['nct_id']}` | Phase: `{la_meta.get('Phase')}`")
                        # Score display intentionally hidden
                        st.link_button("View on ClinicalTrials.gov", f"https://clinicaltrials.gov/study/{left['nct_id']}")
                    else:
                        st.write("(no result)")
                with row_col_b:
                    if right:
                        rb_meta = right["metadata"]
                        st.markdown(f"**B — Rank {i+1}:** {rb_meta['Title']}")
                        st.write(f"NCT: `{right['nct_id']}` | Phase: `{rb_meta.get('Phase')}`")
                        # Score display intentionally hidden
                        st.link_button("View on ClinicalTrials.gov", f"https://clinicaltrials.gov/study/{right['nct_id']}")
                    else:
                        st.write("(no result)")
                st.divider()
    else:
        if not filtered_results:
            st.warning("⚠️ No trials matched the demographic filters among the retrieved candidates.")
        else:
            st.success(f"⚡ Search completed in {execution_time:.4f} seconds using {method} with {model_label}. Found {len(filtered_results)} trials.")
            
            # Loop through the filtered ChromaDB response
            for idx, result in enumerate(filtered_results):
                nct_id = result["nct_id"]
                meta = result["metadata"]
                distance = result.get("distance", 0.0)
                semantic_score = result.get("semantic_score", 0.0)
                hybrid_score = result.get("hybrid_score", semantic_score)
                final_score = result.get("final_score", hybrid_score)
                
                with st.container():
                    st.markdown(f"### 🎯 Similarity Rank {idx + 1}: {meta['Title']}")
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.write(f"**NCT ID:** `{nct_id}` | **Phase:** `{meta.get('Phase')}`")
                        st.write(f"**Intervention:** {meta.get('Intervention')}")
                        # Score and scoring details intentionally hidden in UI
                    with col2:
                        st.write(f"**Location:** {str(meta.get('Locations'))[:100]}...")
                        st.link_button("View on ClinicalTrials.gov", f"https://clinicaltrials.gov/study/{nct_id}")
                    st.divider()
    
    