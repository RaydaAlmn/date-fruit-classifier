# CS 435 - Machine Learning Project
# Date Fruit Classification - web app
# Rayda Almanie - 441203198
# Danah Alsudais - 441203626
# Hala Alanazi - 442201241
#
# run with: streamlit run app.py

import os
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from features import extract_features, resize_img, get_mask

MODEL_FILE = 'date_model.pkl'
DATA_FILE = 'date_features.csv'     # training data from the notebook
FEEDBACK_FILE = 'feedback.csv'      # what the users taught the model

ARABIC = {'Ajwa': 'عجوة', 'Galaxy': 'جالكسي', 'Medjool': 'مجدول', 'Meneifi': 'منيفي',
          'Nabtat Ali': 'نبتة علي', 'Rutab': 'رطب', 'Shaishe': 'شيشي', 'Sokari': 'سكري',
          'Sugaey': 'صقعي'}

st.set_page_config(page_title='Date Classifier | مصنّف التمور', page_icon='🌴', layout='centered')

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;600;700&display=swap');
html, body, [class*="css"], .stApp, button, input, label, p, div {
    font-family: 'IBM Plex Sans Arabic', sans-serif !important;
}
.stApp { background: #FBF7F1; }
h1 { color: #6B4226; text-align: center; font-weight: 700; }
.sub { text-align: center; color: #9A7B5F; margin-top: -10px; margin-bottom: 25px; }
.card {
    background: white; border-radius: 18px; padding: 22px; text-align: center;
    box-shadow: 0 4px 14px rgba(107, 66, 38, 0.08); margin: 15px 0;
}
.card .ar { font-size: 36px; font-weight: 700; color: #6B4226; }
.card .en { font-size: 20px; color: #9A7B5F; }
.card .conf { font-size: 16px; color: #3E8E5E; margin-top: 8px; }
.small { text-align: center; color: #B39A82; font-size: 13px; margin-top: 30px; }
.stButton button { width: 100%; border-radius: 12px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """load the saved model with its imputer, scaler and label encoder"""
    return joblib.load(MODEL_FILE)


def html(s):
    """show html in the page without the indentation, otherwise markdown shows it as code"""
    st.markdown(''.join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def name(label):
    """show the type name in arabic and english"""
    return f'{ARABIC.get(label, label)} - {label}'


def retrain(saved):
    """train the model again on the original data plus all the feedback and save it"""
    data = pd.read_csv(DATA_FILE)
    fb = pd.read_csv(FEEDBACK_FILE)
    cols = saved['features']
    all_data = pd.concat([data[cols + ['label']], fb[cols + ['label']]])

    X = all_data[cols].values
    y = saved['encoder'].transform(all_data['label'])
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    X = scaler.fit_transform(imputer.fit_transform(X))
    model = clone(saved['model']).fit(X, y)

    saved.update({'model': model, 'imputer': imputer, 'scaler': scaler})
    joblib.dump(saved, MODEL_FILE)
    st.cache_resource.clear()


def save_feedback(f, label, predicted, saved):
    """save the user answer in feedback.csv, then retrain the model if the training data is there"""
    row = pd.DataFrame([f])
    row['label'] = label
    row['predicted'] = predicted
    row.to_csv(FEEDBACK_FILE, mode='a', header=not os.path.exists(FEEDBACK_FILE), index=False)
    if os.path.exists(DATA_FILE):
        retrain(saved)


saved = load_model()

st.markdown('<h1>🌴 مصنّف التمور<br>Date Fruit Classifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub">ارفع صورة تمرة وحدة على خلفية فاتحة<br>'
            'Upload a photo of one date on a light background</p>', unsafe_allow_html=True)

file = st.file_uploader('اختر صورة | Choose an image', type=['jpg', 'jpeg', 'png'])

if file is not None:
    img = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    f = extract_features(img)

    col1, col2 = st.columns(2)
    col1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption='الصورة | Your image')

    if f is None:
        st.error('ما قدرنا نلقى التمرة في الصورة، جرب صورة ثانية | Could not find the date, try another image')
    else:
        mask, _ = get_mask(resize_img(img))
        col2.image(mask, caption='التمرة المكتشفة | Detected date')

        x = pd.DataFrame([f])[saved['features']].values
        x = saved['scaler'].transform(saved['imputer'].transform(x))
        probs = saved['model'].predict_proba(x)[0]
        pred = saved['encoder'].inverse_transform([probs.argmax()])[0]

        html(f"""
        <div class="card">
            <div class="ar">{ARABIC.get(pred, pred)}</div>
            <div class="en">{pred}</div>
            <div class="conf">نسبة الثقة | Confidence: {probs.max() * 100:.1f}%</div>
        </div>""")

        # feedback (one answer per image)
        key = file.name + str(file.size)
        if st.session_state.get('answered') == key:
            st.success('شكراً! الموديل تعلم من إجابتك | Thanks! The model learned from your answer')
        else:
            st.markdown('<p style="text-align:center">هل التوقع صحيح؟ | Is this correct?</p>',
                        unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            if b1.button('✅ صح | Correct'):
                save_feedback(f, pred, pred, saved)
                st.session_state['answered'] = key
                st.rerun()
            if b2.button('❌ خطأ | Wrong'):
                st.session_state['wrong'] = key

            if st.session_state.get('wrong') == key:
                classes = list(saved['encoder'].classes_)
                correct = st.selectbox('وش النوع الصحيح؟ | What is the correct type?',
                                       classes, format_func=name)
                if st.button('📚 علّم الموديل | Teach the model'):
                    save_feedback(f, correct, pred, saved)
                    st.session_state['answered'] = key
                    st.rerun()

if os.path.exists(FEEDBACK_FILE):
    fb = pd.read_csv(FEEDBACK_FILE)
    right = (fb['label'] == fb['predicted']).mean() * 100
    st.markdown(f'<p class="small">تعلم الموديل من {len(fb)} إجابة، وكان صح في {right:.0f}% منها<br>'
                f'The model learned from {len(fb)} answers and was right in {right:.0f}% of them</p>',
                unsafe_allow_html=True)
