import re
import json
import numpy as np
import streamlit as st
from PIL import Image
import tf_keras

st.set_page_config(page_title="Plant Health Assistant", page_icon="🌱")

MODEL_PATH = "plant_model.h5"
CLASSES_PATH = "class_names.json"
MIN_CONFIDENCE = 70.0
MIN_MARGIN = 20.0
MIN_LEAF_RATIO = 0.20


def sol(cause, *treatment):
    return {"cause": cause, "treatment": list(treatment)}


SOLUTIONS = {
    "apple|scab": sol("Fungus (Venturia inaequalis), spreads in wet weather.",
        "Remove and destroy fallen infected leaves.", "Spray a fungicide (sulfur or captan) as per label.", "Prune trees for better air flow."),
    "apple|black_rot": sol("Fungus (Botryosphaeria obtusa).",
        "Prune out dead or cankered branches.", "Remove mummified fruits.", "Apply a fungicide as per label."),
    "apple|cedar": sol("Fungus (Gymnosporangium juniperi-virginianae) that needs nearby juniper/cedar.",
        "Remove nearby cedar or juniper if possible.", "Apply a fungicide in spring.", "Plant resistant varieties."),
    "cherry|powdery": sol("Fungus (Podosphaera clandestina).",
        "Prune for airflow.", "Apply sulfur-based fungicide.", "Avoid excess nitrogen fertilizer."),
    "corn|cercospora": sol("Fungus (Cercospora zeae-maydis), favoured by humid weather.",
        "Rotate crops.", "Plant resistant hybrids.", "Apply a fungicide if severe."),
    "corn|common_rust": sol("Fungus (Puccinia sorghi).",
        "Plant resistant hybrids.", "Apply a fungicide early if infection is heavy."),
    "corn|northern": sol("Fungus (Exserohilum turcicum).",
        "Rotate crops and plough under residue.", "Use resistant hybrids.", "Apply a fungicide if needed."),
    "grape|black_rot": sol("Fungus (Guignardia bidwellii).",
        "Remove infected leaves and mummified berries.", "Improve airflow by pruning.", "Apply a protective fungicide."),
    "grape|esca": sol("Fungal complex that infects through pruning wounds.",
        "Prune in dry weather and protect wounds.", "Remove and burn badly infected vines.", "No complete cure; manage by prevention."),
    "grape|leaf_blight": sol("Fungus (Isariopsis leaf spot).",
        "Remove infected leaves.", "Improve airflow.", "Apply a copper-based fungicide."),
    "orange|haunglongbing": sol("Bacteria spread by the Asian citrus psyllid insect.",
        "Remove and destroy infected trees.", "Control psyllids with recommended insecticides.", "Use certified disease-free plants."),
    "peach|bacterial": sol("Bacteria (Xanthomonas arboricola).",
        "Use resistant varieties.", "Apply copper sprays in early season.", "Avoid overhead irrigation."),
    "pepper|bacterial": sol("Bacteria (Xanthomonas species).",
        "Use disease-free seeds.", "Apply copper sprays.", "Rotate crops and avoid working in wet fields."),
    "potato|early_blight": sol("Fungus (Alternaria solani).",
        "Remove infected leaves.", "Apply a copper-based fungicide.", "Rotate crops every season."),
    "potato|late_blight": sol("Water mold (Phytophthora infestans), spreads in cool, wet weather.",
        "Remove and destroy infected plants immediately.", "Apply a suitable fungicide.", "Avoid overhead watering."),
    "squash|powdery": sol("Fungus (Podosphaera xanthii).",
        "Improve spacing and airflow.", "Spray sulfur or neem oil.", "Remove badly infected leaves."),
    "strawberry|leaf_scorch": sol("Fungus (Diplocarpon earlianum).",
        "Remove infected leaves.", "Avoid overhead watering.", "Use resistant varieties; renew old beds."),
    "tomato|bacterial": sol("Bacteria (Xanthomonas species).",
        "Remove infected leaves.", "Use copper sprays.", "Use disease-free seeds."),
    "tomato|early_blight": sol("Fungus (Alternaria solani).",
        "Remove affected lower leaves.", "Use a copper-based fungicide.", "Water at the base, not on leaves; rotate crops."),
    "tomato|late_blight": sol("Water mold (Phytophthora infestans).",
        "Remove infected plants.", "Apply a recommended fungicide.", "Improve spacing and airflow."),
    "tomato|leaf_mold": sol("Fungus (Passalora fulva), favoured by high humidity.",
        "Improve ventilation and reduce humidity.", "Remove infected leaves.", "Apply a suitable fungicide."),
    "tomato|septoria": sol("Fungus (Septoria lycopersici).",
        "Remove infected lower leaves.", "Mulch and water at the base.", "Apply a copper or chlorothalonil fungicide; rotate crops."),
    "tomato|spider": sol("Two-spotted spider mites, common in hot, dry conditions.",
        "Spray leaves with water to dislodge mites.", "Use insecticidal soap or neem oil.", "Keep plants well watered."),
    "tomato|target": sol("Fungus (Corynespora cassiicola).",
        "Remove infected leaves.", "Improve airflow.", "Apply a suitable fungicide."),
    "tomato|yellow_leaf": sol("Virus spread by whiteflies.",
        "Remove and destroy infected plants.", "Control whiteflies (yellow sticky traps, neem oil).", "Use resistant varieties."),
    "tomato|mosaic": sol("Virus spread by contact, tools and infected seed.",
        "Remove and destroy infected plants.", "Disinfect tools and wash hands.", "Use resistant varieties and clean seed."),
}

DEFAULT_SOLUTION = sol("Details not added yet for this disease.",
    "Consult a local agriculture officer or expert for treatment.")


def norm(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def find_solution(label):
    plant, _, condition = label.partition("___")
    p, c = norm(plant), norm(condition)
    for key, value in SOLUTIONS.items():
        k_plant, k_word = key.split("|")
        if p.startswith(k_plant) and k_word in c:
            return value
    return DEFAULT_SOLUTION


def leaf_check(image):
    small = image.resize((128, 128))
    hsv = np.array(small.convert("HSV")).astype(np.int32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    leaf = (h >= 28) & (h <= 110) & (s >= 50) & (v >= 40)
    skin = (h <= 20) & (s >= 40) & (s <= 170) & (v >= 80)
    leaf_ratio, skin_ratio = float(leaf.mean()), float(skin.mean())
    return (leaf_ratio >= MIN_LEAF_RATIO and skin_ratio < leaf_ratio), leaf_ratio, skin_ratio


@st.cache_resource
def load_assets():
    model = tf_keras.models.load_model(MODEL_PATH, compile=False)
    with open(CLASSES_PATH) as f:
        class_names = json.load(f)
    return model, class_names


st.title("🌱 Plant Health Assistant Using AI")
st.write("Welcome! Upload a plant leaf image to check its health.")

try:
    model, CLASS_NAMES = load_assets()
except Exception as e:
    st.error(f"Could not load '{MODEL_PATH}' or '{CLASSES_PATH}'. Train the model in Colab and put both files next to this app.")
    st.caption(str(e))
    st.stop()

input_h, input_w = model.input_shape[1], model.input_shape[2]
num_classes = model.output_shape[-1]

with st.sidebar:
    st.header("Model Info")
    st.write("Input size:", f"{input_h} x {input_w}")
    st.write("Output classes:", num_classes)
    st.header("Tips")
    st.write("- Use a clear, close-up photo of one leaf")
    st.write("- Good lighting, plain background")

if num_classes != len(CLASS_NAMES):
    st.error(f"Model has {num_classes} classes but class_names.json has {len(CLASS_NAMES)}. "
             "Use the two files that were saved together in Colab.")
    st.stop()

uploaded_file = st.file_uploader("Choose a plant leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    is_leaf, leaf_ratio, skin_ratio = leaf_check(image)
    if not is_leaf:
        st.error("❌ This does not look like a plant leaf. Please upload a clear photo of a leaf.")
        st.caption(f"Leaf-colour: {leaf_ratio*100:.0f}% | Skin-colour: {skin_ratio*100:.0f}%")
        st.stop()

    arr = np.expand_dims(np.array(image.resize((input_w, input_h)), dtype="float32"), axis=0)
    with st.spinner("Analyzing leaf..."):
        prediction = model.predict(arr, verbose=0)[0]

    order = np.argsort(prediction)[::-1]
    top1, top2 = int(order[0]), int(order[1])
    confidence = float(prediction[top1]) * 100
    margin = (float(prediction[top1]) - float(prediction[top2])) * 100

    st.subheader("🌿 AI Diagnosis")

    if confidence < MIN_CONFIDENCE or margin < MIN_MARGIN:
        st.warning("⚠️ The model is not sure about this image, so no diagnosis is shown. "
                   "Upload a clearer, close-up photo of a single leaf.")
    else:
        label = CLASS_NAMES[top1]
        plant, _, condition = label.partition("___")
        plant = plant.replace("_", " ")
        condition = condition.replace("_", " ")

        st.write(f"**Plant:** {plant}")
        st.write(f"**Condition:** {condition}")
        st.write(f"**Confidence:** {confidence:.2f}%")
        st.progress(min(int(confidence), 100))

        if "healthy" in condition.lower():
            st.success("Your plant looks healthy! 🎉")
        else:
            info = find_solution(label)
            st.error(f"Disease detected: {condition}")
            st.write("**Cause:**", info["cause"])
            st.write("**Recommended treatment:**")
            for step in info["treatment"]:
                st.markdown(f"- {step}")

    with st.expander("Top 3 predictions (for debugging)"):
        for i in order[:3]:
            st.write(f"{CLASS_NAMES[int(i)]}: {prediction[i] * 100:.1f}%")

st.caption("Note: AI results are a guide. Confirm with an agriculture expert for serious cases.")
