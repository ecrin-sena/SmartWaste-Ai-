import json
import torch
import torch.nn as nn
import streamlit as st
from PIL import Image
from torchvision import models, transforms

st.set_page_config(page_title="SmartWaste AI", page_icon="♻️", layout="centered")

GUIDE = {
    "cardboard": ("Karton", "🔵 Mavi Kutu (Kağıt/Karton)", "Kartonları katlayıp düzleştirerek geri dönüşüm kutusuna atın. Yağlı veya ıslak kısımları ayırın."),
    "glass": ("Cam", "🟢 Yeşil Kutu (Cam)", "Cam şişe ve kavanozları durulayıp kapaklarını çıkararak cam kumbarasına atın."),
    "metal": ("Metal", "🟡 Sarı / Gri Kutu (Metal)", "İçecek kutularını ve konserveleri boşaltıp ezerek metal geri dönüşümüne atın."),
    "paper": ("Kağıt", "🔵 Mavi Kutu (Kağıt)", "Temiz ve kuru kağıtları geri dönüşüm kutusuna atın. Peçete ve ıslak kağıtları genel çöpe ayırın."),
    "plastic": ("Plastik", "🟡 Sarı Kutu (Plastik)", "Şişeleri boşaltıp ezerek hacmini küçültün ve plastik geri dönüşüm kutusuna atın."),
    "trash": ("Genel Atık", "⚫ Siyah / Gri Kutu (Evsel Atık)", "Geri dönüştürülemeyen atıktır. Evsel atık (genel çöp) kutusuna atın.")
}

@st.cache_resource
def load_model():
    with open("classes.json", "r") as f:
        classes = json.load(f)
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(torch.load("smartwaste_model.pth", map_location="cpu", weights_only=True))
    model.eval()
    return model, classes

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

st.title("♻️ SmartWaste AI")
st.write("Atığın fotoğrafını yükle veya kameranla çek, türünü ve doğru ayrıştırma önerisini hemen öğren.")

# Kullanıcıya seçim sun (Dosya Yükleme veya Kamera)
girdi_turu = st.radio(
    "Giriş yöntemi seçin:",
    ["Fotoğraf Yükle", "Kamera Kullan"],
    horizontal=True
)

uploaded = None

if girdi_turu == "Fotoğraf Yükle":
    uploaded = st.file_uploader("Bir fotoğraf dosyası seçin", type=["jpg", "jpeg", "png", "webp"], key="file_upload_input")
else:
    uploaded = st.camera_input("Atığın fotoğrafını çekin", key="camera_capture_input")

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Analiz Edilen Görüntü", use_container_width=True)

    model, classes = load_model()
    with torch.no_grad():
        logits = model(tf(image).unsqueeze(0))
        probs = torch.softmax(logits, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)

    pred_class = classes[idx.item()]
    confidence = conf.item() * 100
    tr_name, bin_info, advice = GUIDE.get(pred_class, (pred_class, "Genel Kutu", "Uygun atık kutusuna atın."))

    if confidence < 60:
        st.warning(f"Emin olunamadı (En yakın tahmin: **{tr_name}** - %{confidence:.1f}). Daha aydınlık ve yakın bir fotoğraf deneyin.")
    else:
        st.success(f"**Tespit Edilen Atık:** {tr_name} (Güven: %{confidence:.1f})")
        st.info(f"**Önerilen Kutu:** {bin_info}\n\n**Nasıl Ayrıştırılmalı?** {advice}")
