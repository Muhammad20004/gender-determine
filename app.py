import streamlit as st
import joblib 
import numpy as np

# 1. Model va kerakli komponentlarni yuklash
# Fayl yo'lini o'zingizniki bilan almashtiring
try:
    bundle = joblib.load("knn_oqitildi.pkl")
    model = bundle['model']
    best_cols = bundle['ustunlar']
    label_map = bundle['label_map']
    scaler = bundle['scaler']
except FileNotFoundError:
    st.error("Model fayli topilmadi! Iltimos, pkl fayl yo'lini tekshiring.")

st.title("Inson vazni holatini aniqlash (KNN Model)")
st.write("Ushbu ilova bo'y, vazn va jinsga qarab insonning tana indeksi holatini bashorat qiladi.")

# 2. Foydalanuvchi kiritishi kerak bo'lgan maydonlar
inputs = []

# Bizning modelda ustunlar: ['Gender', 'Height', 'Weight']
for col in best_cols:
    if col == 'Gender':
        qiymat = st.selectbox(
            "Jinsingizni tanlang:",
            options=[0, 1],
            format_func=lambda x: 'Erkak' if x == 1 else 'Ayol'
        )
    elif col == 'Height':
        qiymat = st.number_input(
            "Bo'yingizni kiriting (sm):",
            min_value=50, max_value=250, value=170, step=1
        )
    elif col == 'Weight':
        qiymat = st.number_input(
            "Vazningizni kiriting (kg):",
            min_value=10, max_value=300, value=70, step=1
        )
    inputs.append(qiymat)

# 3. Prediction (Bashorat) tugmasi
if st.button("Natijani hisoblash"):
    # Kiritilgan ma'lumotlarni massivga o'tkazamiz
    X_raw = np.array([inputs], dtype=float)
    
    # MUHIM: Modelni o'qitishda StandardScaler ishlatilgan, 
    # shuning uchun yangi ma'lumotni ham Scaler'dan o'tkazamiz
    X_scaled = scaler.transform(X_raw)

    # Bashorat qilish
    pred_code = model.predict(X_scaled)[0]
    
    # Ehtimollikni olish (Multi-class bo'lgani uchun har bir class ehtimoli chiqadi)
    proba_list = model.predict_proba(X_scaled)[0]
    max_proba = np.max(proba_list) # Eng yuqori ehtimollik

    st.divider()
    
    # Natijani ko'rsatish
    result_text = label_map.get(pred_code, "Noma'lum")
    
    st.subheader(f"Natija: {result_text}")
    st.write(f"Bashorat aniqligi (Ehtimollik): {max_proba:.2f}")

    # Indeks darajasiga qarab rangli xabarlar
    if pred_code in [2]: # Normal
        st.success("Sizning vazningiz me'yorda!")
    elif pred_code in [0, 1]: # Weak
        st.warning("Sizda vazn yetishmasligi kuzatilmoqda.")
    else: # Overweight yoki Obese
        st.error("Sizda ortiqcha vazn mavjud.")

    # Ma'lumot uchun kiritilgan massivni chiqarish
    with st.expander("Texnik ma'lumotlarni ko'rish"):
        st.write('Kiritilgan qiymatlar (Raw):', X_raw)
        st.write('Standartlangan qiymatlar (Scaled):', X_scaled)
        st.write('Model kodi:', pred_code)