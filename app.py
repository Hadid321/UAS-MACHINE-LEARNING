"""HeartCare ML — UAS Machine Learning, Streamlit Community Cloud."""
import io
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from ml import URL, LOCAL, FEATURES, NUM, CAT, LABELS, DESCRIPTIONS, CATEGORIES, load_data, prepare, train_models

st.set_page_config(page_title='HeartCare ML | UAS Machine Learning',page_icon='❤️',layout='wide')
st.markdown('''<style>
.block-container {max-width:1250px;padding-top:2.1rem;padding-bottom:2rem;}
.hero {background:linear-gradient(115deg,#102f43,#18586a);padding:2rem 2.2rem;border-radius:18px;color:white;margin:0 0 1.4rem;}
.hero h1 {color:white;font-size:2.5rem;margin:0 0 .5rem;padding:0;line-height:1.1;}
.hero p {color:#dcecf1;margin:0;line-height:1.6;}
.eyebrow {font-size:.75rem;font-weight:700;letter-spacing:.16em;color:#9adfdc;margin-bottom:.7rem;}
[data-testid="stMetric"] {background:rgba(127,150,160,.08);border:1px solid rgba(127,150,160,.25);padding:14px;border-radius:12px;}
</style>''',unsafe_allow_html=True)
COLORS=['#168a89','#d25c63']
TEAM=[('Aditya Darmawan','241011400824'),('Hadid Riansyah','241011400908'),('Imron Hafidz','241011400814')]
PAGES=['Beranda','Dataset','EDA','Preprocessing','Modeling & Evaluasi','Prediksi','Tentang']

@st.cache_data(show_spinner=False)
def get_data(upload=None):
    return load_data(io.BytesIO(upload) if upload is not None else None)

@st.cache_resource(show_spinner='Melatih dan mengevaluasi 4 model...')
def get_models(df):
    return train_models(df)

with st.sidebar:
    st.title('❤️ HeartCare ML')
    st.caption('UAS MACHINE LEARNING · UCI CLEVELAND')
    page=st.radio('Navigasi',PAGES,label_visibility='collapsed')
    st.divider()
    st.markdown('**Sumber data**')
    st.markdown('[UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)')
    with st.expander('Opsi dataset lokal'):
        st.caption('Jika server UCI tidak tersedia, unggah file processed.cleveland.data asli.')
        upload=st.file_uploader('Dataset Cleveland',type=['data','csv','txt'])
    st.caption('Project akademik • bukan alat diagnosis medis')

try:
    raw=get_data(upload.getvalue() if upload is not None else None)
except Exception as e:
    st.error(f'Dataset gagal dimuat: {e}')
    st.markdown(f'Unduh [file resmi Cleveland]({URL}), lalu unggah melalui sidebar.')
    st.stop()
df=prepare(raw)
missing=int(raw.isna().sum().sum())
plotdf=df.assign(Kelas=df['target'].map(dict(enumerate(LABELS))))

def hero(title,desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">HEARTCARE ML / PROJECT UAS</div><h1>{title}</h1><p>{desc}</p></div>',unsafe_allow_html=True)

def show(fig):
    fig.update_layout(margin=dict(l=20,r=20,t=45,b=20),legend_title_text='Kelas',font=dict(size=13))
    st.plotly_chart(fig,use_container_width=True)

def distribution():
    counts=plotdf['Kelas'].value_counts().reindex(LABELS,fill_value=0).rename_axis('Kelas').reset_index(name='Jumlah')
    return px.bar(counts,x='Kelas',y='Jumlah',color='Kelas',color_discrete_sequence=COLORS,text_auto=True,title='Distribusi kelas target',category_orders={'Kelas':LABELS})

if page=='Beranda':
    hero('Klasifikasi Penyakit Jantung','Eksplorasi data klinis dan perbandingan algoritma machine learning pada UCI Cleveland Heart Disease.')
    a,b,c,d=st.columns(4)
    a.metric('Observasi',len(raw)); b.metric('Fitur input',len(FEATURES)); c.metric('Kelas target',2); d.metric('Model klasifikasi',4)
    left,right=st.columns([1,1])
    with left:
        st.subheader('Latar belakang')
        st.write('Project ini mempelajari pola pada 13 atribut pemeriksaan klinis untuk mengklasifikasikan label penyakit jantung pada dataset historis. Model Gaussian Naïve Bayes mengikuti Bab 7 buku Abu Tholib (2023), dibandingkan dengan SVM, Decision Tree dan Random Forest.')
        st.subheader('Alur project')
        st.markdown('**Dataset → EDA → Preprocessing → Training → Evaluasi → Simulasi prediksi → Deployment**')
        st.info('Aplikasi ini hanya untuk pembelajaran. Hasil model bukan diagnosis, bukan penilaian risiko klinis, dan tidak boleh dipakai menentukan pengobatan.')
    with right: show(distribution())
    st.subheader('Anggota kelompok')
    for name,nim in TEAM: st.write(f'**{name}** — {nim}')

elif page=='Dataset':
    hero('Dataset Cleveland','Kenali struktur data, definisi fitur dan statistik sebelum pemodelan.')
    a,b,c=st.columns(3); a.metric('Baris',len(raw)); b.metric('Kolom asli',raw.shape[1]); c.metric('Missing value',missing)
    st.caption('File asli tanpa header; nama kolom ditambahkan mengikuti dokumentasi UCI.')
    st.dataframe(raw,use_container_width=True)
    st.download_button('Unduh data dengan header (CSV)',raw.to_csv(index=False).encode(),'cleveland_raw.csv','text/csv')
    st.subheader('Kamus atribut')
    st.dataframe(pd.DataFrame({'Atribut':list(DESCRIPTIONS),'Keterangan':list(DESCRIPTIONS.values())}),hide_index=True,use_container_width=True)
    st.subheader('Statistik deskriptif data asli'); st.dataframe(raw.describe().T.round(2),use_container_width=True)
    st.subheader('Tipe data dan kualitas'); st.dataframe(pd.DataFrame({'Tipe data':raw.dtypes.astype(str),'Non-null':raw.notna().sum(),'Missing':raw.isna().sum(),'Unik':raw.nunique()}),use_container_width=True)

elif page=='EDA':
    hero('Exploratory Data Analysis','Visualisasi distribusi, hubungan antar fitur, dan pola pada target biner.')
    st.caption('EDA menggunakan data setelah penghapusan duplikat, sebelum imputasi. Nilai kosong diabaikan pada grafik yang relevan.')
    l,r=st.columns(2)
    with l: show(distribution())
    with r:
        count=raw['num'].value_counts().sort_index().rename_axis('num').reset_index(name='Jumlah')
        show(px.bar(count,x='num',y='Jumlah',text_auto=True,title='Distribusi target asli 0–4'))
    feature=st.selectbox('Pilih fitur numerik',NUM)
    l,r=st.columns(2)
    with l: show(px.histogram(plotdf,x=feature,color='Kelas',barmode='overlay',opacity=.65,color_discrete_sequence=COLORS,category_orders={'Kelas':LABELS},title=f'Histogram {feature}'))
    with r: show(px.box(plotdf,x='Kelas',y=feature,color='Kelas',color_discrete_sequence=COLORS,category_orders={'Kelas':LABELS},title=f'Boxplot {feature}'))
    category=st.selectbox('Pilih fitur kategorikal',CAT)
    category_df=plotdf.assign(Kategori=plotdf[category].map(CATEGORIES[category]).fillna('Missing'))
    ct=category_df.groupby(['Kategori','Kelas']).size().reset_index(name='Jumlah')
    show(px.bar(ct,x='Kategori',y='Jumlah',color='Kelas',barmode='group',color_discrete_sequence=COLORS,category_orders={'Kelas':LABELS},title=f'Distribusi {category} menurut target'))
    st.subheader('Korelasi Pearson')
    corr=df[NUM+['target']].corr()
    show(px.imshow(corr,text_auto='.2f',color_continuous_scale='RdBu_r',zmin=-1,zmax=1,aspect='auto'))
    st.caption('Korelasi ditampilkan hanya untuk fitur numerik dan target biner; korelasi tidak membuktikan sebab-akibat.')
    x=st.selectbox('Sumbu X',NUM,index=0); y=st.selectbox('Sumbu Y',NUM,index=3)
    show(px.scatter(plotdf,x=x,y=y,color='Kelas',color_discrete_sequence=COLORS,category_orders={'Kelas':LABELS},opacity=.75,title='Scatter plot'))

elif page=='Preprocessing':
    hero('Data Preprocessing','Menyiapkan fitur dan target tanpa kebocoran data dari test set.')
    a,b,c=st.columns(3); a.metric('Missing value asli',missing); b.metric('Duplikat dihapus',len(raw)-len(df)); c.metric('Data untuk model',len(df))
    st.subheader('1. Pemeriksaan nilai kosong')
    st.dataframe(pd.DataFrame({'Missing sebelum imputasi':raw.isna().sum(),'Persentase (%)':(raw.isna().mean()*100).round(2)}),use_container_width=True)
    st.subheader('2. Transformasi target')
    st.write('Target asli num = 0 dipetakan menjadi 0; num = 1, 2, 3, 4 dipetakan menjadi 1. Kolom num tidak pernah dimasukkan sebagai fitur.')
    st.dataframe(df[FEATURES+['target']].head(15),use_container_width=True)
    st.subheader('3. Pembagian data dan pipeline')
    bundle=get_models(df)
    a,b=st.columns(2); a.metric('Training (80%)',bundle['train_size']); b.metric('Testing (20%)',bundle['test_size'])
    counts=pd.DataFrame({'Training':bundle['train_counts'],'Testing':bundle['test_counts']}); counts.index=LABELS
    st.dataframe(counts,use_container_width=True)
    st.markdown('''- Split stratified, random_state = 42.
- Numerik: imputasi median, kemudian StandardScaler.
- Kategorikal: imputasi modus, kemudian OneHotEncoder.
- Semua transformasi berada di dalam pipeline dan dipelajari hanya dari data training pada setiap fold.
- Missing value tidak dihapus: pipeline mengisinya secara otomatis.''')
    st.code("train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)",language='python')
    st.caption('Nilai kosong masih terlihat pada tabel sebelum imputasi; data untuk estimator telah ditransformasi.')

elif page=='Modeling & Evaluasi':
    hero('Modeling & Evaluasi','Perbandingan empat algoritma klasifikasi pada split yang sama.')
    bundle=get_models(df); metrics=bundle['metrics']; best=bundle['best']
    st.success(f'Model rekomendasi berdasarkan rerata F1 cross-validation pada training set: {best}')
    st.caption('Pemilihan model menggunakan stratified 5-fold CV pada training set, bukan berdasarkan test set. Semua metrik selain CV dihitung pada held-out test set.')
    st.dataframe(metrics.style.format('{:.4f}'),use_container_width=True)
    long=metrics.reset_index().melt(id_vars='Model',value_vars=['Accuracy','Precision','Recall','F1-score','ROC-AUC'],var_name='Metrik',value_name='Skor')
    show(px.bar(long,x='Model',y='Skor',color='Metrik',barmode='group',range_y=[0,1.05],title='Perbandingan metrik test'))
    choice=st.selectbox('Detail model',list(metrics.index)); row=metrics.loc[choice]; result=bundle['results'][choice]
    for c,key in zip(st.columns(5),['Accuracy','Precision','Recall','F1-score','ROC-AUC']): c.metric(key,f'{row[key]:.1%}' if key!='ROC-AUC' else f'{row[key]:.3f}')
    l,r=st.columns(2)
    with l:
        show(px.imshow(result['matrix'],x=['Prediksi 0','Prediksi 1'],y=['Aktual 0','Aktual 1'],text_auto=True,color_continuous_scale='Teal',title='Confusion matrix',aspect='auto'))
        tn,fp,fn,tp=result['matrix'].ravel(); st.caption(f'TN={tn} • FP={fp} • FN={fn} • TP={tp}')
    with r:
        fig=go.Figure()
        for name,res in bundle['results'].items(): fig.add_trace(go.Scatter(x=res['fpr'],y=res['tpr'],mode='lines',name=f'{name} ({metrics.loc[name,"ROC-AUC"]:.3f})'))
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',line=dict(dash='dash',color='gray'),name='Acak'))
        fig.update_layout(title='ROC Curve',xaxis_title='False Positive Rate',yaxis_title='True Positive Rate',legend=dict(orientation='h',y=-.25))
        show(fig)
    st.subheader('Classification report'); st.dataframe(result['report'].round(3),use_container_width=True)
    st.markdown('**Interpretasi:** accuracy = proporsi benar; precision = ketepatan prediksi positif; recall = proporsi positif aktual terdeteksi; F1 = rata-rata harmonik precision dan recall; ROC-AUC = kemampuan membedakan kelas.')
    st.caption('Jumlah data kecil; skor dapat berubah pada split lain dan bukan bukti validasi klinis.')
    st.download_button('Unduh metrik CSV',metrics.to_csv().encode(),'metrics.csv','text/csv')
    model_bytes=io.BytesIO(); joblib.dump(bundle['models'][choice],model_bytes)
    st.download_button('Unduh pipeline model (.joblib)',model_bytes.getvalue(),'heart_model.joblib','application/octet-stream')
    st.caption('Model tersimpan mencakup preprocessing. Gunakan versi library yang sama dan jangan memuat joblib dari sumber tidak tepercaya.')

elif page=='Prediksi':
    hero('Simulasi Prediksi','Coba klasifikasi contoh sintetis dengan 13 atribut Cleveland.')
    st.warning('Untuk demonstrasi akademik menggunakan data contoh, bukan data pribadi pasien. Jangan gunakan hasil ini untuk diagnosis atau keputusan kesehatan.')
    bundle=get_models(df)
    choice=st.selectbox('Pilih algoritma',list(bundle['metrics'].index))
    defaults={'age':54,'trestbps':130,'chol':240,'thalach':150,'oldpeak':1.0}
    with st.form('prediction'):
        vals={}; cols=st.columns(2)
        for i,feature in enumerate(FEATURES):
            with cols[i%2]:
                if feature in CAT:
                    opts=CATEGORIES[feature]; vals[feature]=st.selectbox(feature,list(opts),format_func=lambda v,o=opts:f'{v} — {o[v]}',help=DESCRIPTIONS[feature])
                else:
                    lo,hi=df[feature].min(),df[feature].max()
                    if feature=='oldpeak': vals[feature]=st.number_input(f'{feature} — {DESCRIPTIONS[feature]}',float(lo),float(hi),float(defaults[feature]),step=.1)
                    else: vals[feature]=st.number_input(f'{feature} — {DESCRIPTIONS[feature]}',int(lo),int(hi),int(defaults[feature]),step=1)
        submitted=st.form_submit_button('Jalankan simulasi',type='primary',use_container_width=True)
    if submitted:
        model=bundle['models'][choice]; X=pd.DataFrame([vals],columns=FEATURES); pred=int(model.predict(X)[0]); prob=model.predict_proba(X)[0]
        st.subheader('Hasil simulasi')
        st.metric('Kelas keluaran model',LABELS[pred]); st.write(f'Algoritma: **{choice}**')
        probabilities=pd.DataFrame({'Kelas':LABELS,'Skor model':prob})
        show(px.bar(probabilities,x='Kelas',y='Skor model',color='Kelas',color_discrete_sequence=COLORS,range_y=[0,1],text_auto='.2f'))
        st.caption('Skor keluaran model belum divalidasi sebagai probabilitas risiko klinis; pada SVM, argmax probabilitas dapat berbeda dari predict().')
        with st.expander('Data contoh yang digunakan'): st.dataframe(X,use_container_width=True)

else:
    hero('Tentang Project','UAS Machine Learning · implementasi web Streamlit')
    st.subheader('Anggota kelompok')
    st.table(pd.DataFrame(TEAM,columns=['Nama','NIM']))
    st.subheader('Referensi dan metode')
    st.markdown('''- Abu Tholib, M.Kom. (2023). *Implementasi Algoritma Machine Learning Berbasis Web dengan Framework Streamlit*. Pustaka Nurja. Bab 3 (SVM), Bab 4 (Decision Tree), Bab 5 (Random Forest), Bab 7 (Naïve Bayes). Bab 6 adalah clustering, tidak digunakan sebagai classifier.
- [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) — Janosi, Steinbrunn, Pfisterer, Detrano (1989), DOI: 10.24432/C52P4X.
- [Referensi WDBC Classification](https://wdbc-classification.streamlit.app/)
- [Referensi Telco Churn](https://telco-churn-web.streamlit.app/)
- [Dokumentasi Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud)
- [Scikit-learn](https://scikit-learn.org/)''')
    st.subheader('Batasan')
    st.write('Dataset historis dari satu lokasi, ukuran terbatas, tidak mewakili seluruh populasi, dan tidak memiliki validasi eksternal. Project tidak ditujukan untuk layanan kesehatan.')
