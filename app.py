import streamlit as st
import pandas as pd
import pickle
import numpy as np

# === 1. Carregar modelo ===
with open("modelo_turnover.pkl", "rb") as f:
    model = pickle.load(f)

st.title("📊 People Analytics - Turnover Prediction")
st.write("Preveja a probabilidade de desligamento de um colaborador com base em seus dados demográficos e contratuais.")

# === 2. Entradas do usuário ===
col1, col2 = st.columns(2)
with col1:
    salario = st.number_input("💰 Salário (R$)", min_value=0.0, step=100.0)
    nivel = st.selectbox("🧾 Nível", ["Júnior", "Pleno", "Sênior", "Líder", "Coordenador"])
    tempo_casa = st.slider("⏳ Tempo de casa (anos)", 0, 20, 1)
with col2:
    formacao = st.selectbox("🎓 Formação", ["Ensino Médio", "Graduação", "Pós-graduação", "Mestrado", "Doutorado"])
    formato = st.selectbox("🏢 Formato de trabalho", ["CLT", "PJ", "Estágio", "Aprendiz"])
    area = st.selectbox("🧩 Área", ["Tecnologia", "Saúde", "Financeiro", "RH", "Comercial", "Operações"])

# === 3. Montar DataFrame com MESMAS colunas do treino ===
dados = pd.DataFrame({
    "Salario": [salario],
    "Tempo_de_Casa": [tempo_casa],
    "formacao": [formacao],
    "formato": [formato],
    "Área": [area],
    "Nível": [nivel],
    "CEP": ["00000-000"],  # placeholders só pra manter estrutura
    "Sexo": ["Feminino"],
    "Etnia": ["Não declarada"],
    "Estado Civil": ["Solteiro(a)"],
    "Vinculo Empregadicio": ["CLT"],
    "Cargo - Nome": ["Analista"]
})

# === 4. Garantir que colunas categóricas tenham o mesmo formato ===
dados_encoded = pd.get_dummies(dados, drop_first=True).reindex(columns=model.get_booster().feature_names, fill_value=0)

# === 5. Fazer previsão ===
try:
    prob = model.predict_proba(dados_encoded)[0][1]
    st.subheader("📈 Probabilidade de desligamento")
    st.metric(label="Turnover Probability", value=f"{prob*100:.1f}%")

    if prob > 0.7:
        st.error("🚨 Alto risco de desligamento!")
    elif prob > 0.4:
        st.warning("⚠️ Risco moderado de desligamento.")
    else:
        st.success("✅ Baixo risco de desligamento.")

except Exception as e:
    st.warning(f"O modelo pode precisar de ajustes: {e}")

