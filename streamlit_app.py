import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np

# Sayfa Ayarları
st.set_page_config(
    page_title="Obesity Risk Predictor",
    page_icon="🏃",
    layout="wide"
)


# ── KagglePro: Competition Banner
st.html(
    """<div style="background:linear-gradient(90deg,#0f3460,#16213e);border-left:4px solid #4fc3f7;color:#e0e0e0;padding:0.4rem 1rem;border-radius:4px;margin-bottom:0.6rem;font-size:0.85rem;">
    🏆 <a href="https://www.kaggle.com/competitions/playground-series-s4e2" target="_blank" style="color:#4fc3f7;text-decoration:none;">Multi-Class Prediction of Obesity Risk</a>
    &nbsp;|&nbsp; 📊 Multi-Class Classification
    &nbsp;|&nbsp; Metric: <b>Accuracy</b>
    </div>"""
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# --- Yardımcı Fonksiyonlar ---
def resolve_model_path(filename):
    """
    Model dosyasını yerel veya HF ortamında bulur.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Arama sırası: ../models/ (yerel), ./models/ (HF root), current, root
    search_paths = [
        os.path.join(current_dir, '..', 'models', filename),
        os.path.join(os.getcwd(), 'models', filename),
        os.path.join(current_dir, filename),
        os.path.join(os.getcwd(), filename),
        os.path.join(MODEL_DIR, filename)
    ]
    
    for path in search_paths:
        if os.path.exists(path):
            return path
    return None

@st.cache_resource
def load_model_artifact():
    path = resolve_model_path('best_model.pkl')
    if path:
        return joblib.load(path)
    return None

# --- Model Yükleme ---
artifact = load_model_artifact()

if artifact:
    pipeline = artifact['pipeline']
    le = artifact['label_encoder']
    model_status = "✅ Model Hazır"
else:
    model_status = "🚨 Model Bulunamadı"

# --- Arayüz ---
st.title("🏃 Obesity Risk Prediction")
# ── KagglePro: About Expander
with st.expander("ℹ️ About this Competition"):
    st.markdown(
        """
        **Competition:** [Multi-Class Prediction of Obesity Risk](https://www.kaggle.com/competitions/playground-series-s4e2)  \n
        **Type:** Multi-Class Classification &nbsp;|&nbsp; **Metric:** Accuracy  \n

        Beslenme alışkanlıkları ve yaşam tarzına göre obezite riskini çok sınıflı olarak tahmin ediyoruz.

        > *Submission bu uygulama üzerinden değil; `outputs/` klasöründeki CSV dosyasıyla yapılmaktadır.*
        """
    )

st.markdown("""
Bu uygulama, fiziksel özelliklerinize ve beslenme alışkanlıklarınıza göre obezite risk seviyenizi tahmin eder.
**(Kaggle Playground Series S4E2)**
""")
st.write(f"Durum: {model_status}")

if artifact:
    tab1, tab2 = st.tabs(["Tekli Tahmin", "Toplu Tahmin (CSV)"])
    
    # --- Tab 1: Tekli Tahmin ---
    with tab1:
        st.header("Kişisel Bilgiler")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Cinsiyet", ["Male", "Female"])
            age = st.number_input("Yaş", 10, 100, 25)
            height = st.number_input("Boy (Metre)", 1.0, 2.5, 1.70)
            weight = st.number_input("Kilo (kg)", 30.0, 200.0, 70.0)
            family_history = st.selectbox("Ailede Obezite Öyküsü", ["yes", "no"])
        
        with col2:
            favc = st.selectbox("Yüksek Kalorili Yiyecek Tüketimi (FAVC)", ["yes", "no"])
            fcvc = st.slider("Sebze Tüketim Sıklığı (FCVC)", 1.0, 3.0, 2.0)
            ncp = st.slider("Ana Öğün Sayısı (NCP)", 1.0, 4.0, 3.0)
            caec = st.selectbox("Öğün Arası Atıştırma (CAEC)", ["no", "Sometimes", "Frequently", "Always"])
            smoke = st.selectbox("Sigara Kullanımı", ["yes", "no"])

        with col3:
            ch2o = st.slider("Günlük Su Tüketimi (Litre)", 1.0, 3.0, 2.0)
            scc = st.selectbox("Kalori Takibi Yapıyor mu? (SCC)", ["yes", "no"])
            faf = st.slider("Fiziksel Aktivite Sıklığı (FAF)", 0.0, 3.0, 1.0)
            tue = st.slider("Teknoloji Kullanım Süresi (TUE)", 0.0, 2.0, 1.0)
            calc = st.selectbox("Alkol Tüketimi (CALC)", ["no", "Sometimes", "Frequently", "Always"])
            mtrans = st.selectbox("Ulaşım Yöntemi", ["Public_Transportation", "Walking", "Automobile", "Motorbike", "Bike"])

        if st.button("Tahmin Et"):
            # DataFrame oluştur
            input_data = pd.DataFrame({
                'Gender': [gender], 'Age': [age], 'Height': [height], 'Weight': [weight],
                'family_history_with_overweight': [family_history], 'FAVC': [favc], 'FCVC': [fcvc],
                'NCP': [ncp], 'CAEC': [caec], 'SMOKE': [smoke], 'CH2O': [ch2o],
                'SCC': [scc], 'FAF': [faf], 'TUE': [tue], 'CALC': [calc], 'MTRANS': [mtrans]
            })
            
            try:
                # Tahmin
                prediction_idx = pipeline.predict(input_data)[0]
                prediction_label = le.inverse_transform([prediction_idx])[0]
                
                # Olasılıklar
                probs = pipeline.predict_proba(input_data)[0]
                prob_df = pd.DataFrame(probs, index=le.classes_, columns=['Olasılık'])
                
                st.success(f"Tahmin Edilen Durum: **{prediction_label}**")
                
                # Grafik
                st.bar_chart(prob_df)
                
            except Exception as e:
                st.error(f"Hata oluştu: {e}")

    # --- Tab 2: Toplu Tahmin ---
    with tab2:
        st.header("Dosya Yükleme")
        uploaded_file = st.file_uploader("Test verisi (CSV) yükleyin", type=["csv"])
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.write("Yüklenen Veri (İlk 5 satır):")
            st.dataframe(df.head())
            
            if st.button("Tümünü Tahmin Et"):
                try:
                    # id kolonunu sakla ve çıkar
                    ids = df['id'] if 'id' in df.columns else df.index
                    X_batch = df.drop(columns=['id'], errors='ignore')
                    
                    # Tahmin
                    preds_idx = pipeline.predict(X_batch)
                    preds_labels = le.inverse_transform(preds_idx)
                    
                    # Sonuç DataFrame
                    results = pd.DataFrame({'id': ids, 'NObeyesdad': preds_labels})
                    
                    st.write("Sonuçlar:")
                    st.dataframe(results.head())
                    
                    # İndirme Butonu
                    csv = results.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Submission Dosyasını İndir",
                        data=csv,
                        file_name="submission.csv",
                        mime="text/csv"
                    )
                    
                except Exception as e:
                    st.error(f"Hata: Veri formatı modele uygun değil. {e}")

# ── KagglePro: Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.75rem;padding:0.3rem;'>"
    "📁 <code>17_ObesityRisk_CLS</code> &nbsp;|&nbsp; "
    "<a href='https://www.kaggle.com/competitions/playground-series-s4e2' target='_blank' style='color:#4fc3f7;'>"
    "Kaggle Competition</a> &nbsp;|&nbsp; "
    "Metric: Accuracy"
    "</div>",
    unsafe_allow_html=True,
)
