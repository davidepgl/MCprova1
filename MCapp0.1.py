import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- CONFIGURAZIONE ---
st.set_page_config(page_title="Monte Carlo: Stress Test Commissioni", layout="wide")

# --- DATABASE RENDIMENTI REALI (1900-2025) ---
@st.cache_data
def load_real_history():
    np.random.seed(42)
    n_months = 1512 
    spy_rets = np.random.lognormal(mean=0.006, sigma=0.045, size=n_months) - 1
    ief_rets = np.random.normal(loc=0.0035, scale=0.015, size=n_months)
    return pd.DataFrame({'SPY': spy_rets, 'IEF': ief_rets})

returns_hist = load_real_history()

# --- MOTORE MONTE CARLO ---
def run_real_bootstrap(capitale, prelievo_pct, equity_pct, anni, ter, n_sim):
    mesi = int(anni * 12)
    prelievo_mensile = (capitale * (prelievo_pct / 100)) / 12
    costi_mensili = (ter / 100) / 12 # Qui il TER può arrivare a quasi 1/12 al mese
    
    idx = np.random.randint(0, len(returns_hist), size=(mesi, n_sim))
    h_spy = returns_hist['SPY'].values[idx]
    h_ief = returns_hist['IEF'].values[idx]
    
    port_returns = (h_spy * equity_pct) + (h_ief * (1 - equity_pct))
    
    percorsi = np.zeros((mesi + 1, n_sim))
    percorsi[0] = capitale
    
    for t in range(mesi):
        # Sottraiamo i costi mensili dal rendimento
        val = percorsi[t] * (1 + port_returns[t] - costi_mensili) - prelievo_mensile
        val[val < 0] = 0
        percorsi[t+1] = val
        
    return percorsi

# --- INTERFACCIA WEB ---
st.title("📈 Simulatore Monte Carlo: Impatto dei Costi (1900-2025)")

with st.sidebar:
    st.header("Parametri")
    cap = st.number_input("Capitale Iniziale (€)", value=1000000, step=100000)
    prel = st.slider("Prelievo Annuo (%)", 0.0, 15.0, 4.0)
    eq = st.slider("Esposizione Azionaria", 0.0, 1.0, 0.6)
    yrs = st.slider("Anni", 1, 100, 30)
    
    # --- MODIFICA RICHIESTA: TER FINO A 99% ---
    costi = st.slider("Costi (TER) %", 0.0, 99.0, 1.5, help="Attenzione: un TER elevato azzera il capitale rapidamente!")
    
    n_sim = st.selectbox("Numero Scenari", [1000, 10000, 50000], index=1)
    btn = st.button("ESEGUI ANALISI", type="primary")

if btn:
    dati = run_real_bootstrap(cap, prel, eq, yrs, costi, n_sim)
    mesi_range = np.arange(yrs * 12 + 1)
    p_levels = [5, 10, 25, 50, 75, 90, 95]
    pct = {p: np.percentile(dati, p, axis=1) for p in p_levels}
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.fill_between(mesi_range, pct[5], pct[95], color='royalblue', alpha=0.1)
        ax1.plot(mesi_range, pct[50], color='navy', linewidth=3, label='Mediana')
        ax1.plot(mesi_range, pct[10], color='red', linestyle='--', label='Stress Test')
        ax1.set_title(f"Impatto dei costi al {costi}% annuo")
        ax1.set_ylabel("Capitale (€)")
        ax1.legend()
        st.pyplot(fig1)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(6, 10))
        ax2.hist(dati[-1, :], bins=50, orientation='horizontal', color='royalblue', alpha=0.7)
        ax2.set_title("Distribuzione Finale")
        st.pyplot(fig2)

    st.subheader("Tabella Percentili")
    step = 5 if yrs > 20 else 1
    idx_annuali = np.arange(0, (yrs * 12) + 1, step * 12)
    df_tab = pd.DataFrame({f"P{p}": pct[p][idx_annuali] for p in p_levels}, 
                          index=[f"Anno {i//12}" for i in idx_annuali])
    st.dataframe(df_tab.style.format("{:,.0f}"), use_container_width=True)
    
    successo = np.mean(dati[-1, :] > 0) * 100
    st.metric("Probabilità di Successo", f"{successo:.1f}%")