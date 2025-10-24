
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

try:
    import yfinance as yf
except Exception:
    yf = None

try:
    from scipy.stats import norm
except Exception:
    norm = None

st.set_page_config(page_title="MXN/USD FX Options — Garman–Kohlhagen", page_icon="💱", layout="wide")
st.title("💱 MXN/USD FX Options — Garman–Kohlhagen (Black–Scholes for FX)")

with st.expander("About / Conventions"):
    st.markdown(
        """
        **Model:** Garman–Kohlhagen (Black–Scholes for FX).  
        **Spot conventions:** We default to **USDMXN=X** (MXN per 1 USD). Toggle to **MXN/USD** by inversion.  
        
        **Rates:**  
        - Domestic rate = rate of the **numeraire currency** (currency of the quote). For **USDMXN**, domestic is **MXN**.  
        - Foreign rate = rate of the **base currency** (per unit quoted). For **USDMXN**, foreign is **USD**.
        """
    )

def gk_d1_d2(S, K, r_d, r_f, sigma, T):
    if S <= 0 or K <= 0 or sigma <= 0 or T <= 0: return float("nan"), float("nan")
    vol_rt = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r_d - r_f + 0.5 * sigma * sigma) * T) / vol_rt
    d2 = d1 - vol_rt
    return d1, d2

def gk_call(S, K, r_d, r_f, sigma, T):
    if norm is None: return float("nan")
    d1, d2 = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    return math.exp(-r_f * T) * S * norm.cdf(d1) - math.exp(-r_d * T) * K * norm.cdf(d2)

def gk_put(S, K, r_d, r_f, sigma, T):
    if norm is None: return float("nan")
    d1, d2 = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    return math.exp(-r_d * T) * K * norm.cdf(-d2) - math.exp(-r_f * T) * S * norm.cdf(-d1)

def gk_delta_call(S, K, r_d, r_f, sigma, T):
    if norm is None: return float("nan")
    d1, _ = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    return math.exp(-r_f * T) * norm.cdf(d1)

def gk_delta_put(S, K, r_d, r_f, sigma, T):
    if norm is None: return float("nan")
    d1, _ = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    return -math.exp(-r_f * T) * norm.cdf(-d1)

def gk_gamma(S, K, r_d, r_f, sigma, T):
    if norm is None or S <= 0 or sigma <= 0 or T <= 0: return float("nan")
    d1, _ = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    return math.exp(-r_f * T) * norm.pdf(d1) / (S * sigma * math.sqrt(T))

def gk_vega(S, K, r_d, r_f, sigma, T):
    if norm is None: return float("nan")
    d1, _ = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    return math.exp(-r_f * T) * S * norm.pdf(d1) * math.sqrt(T)

def gk_theta_call(S, K, r_d, r_f, sigma, T):
    if norm is None: return float("nan")
    d1, d2 = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    term1 = -math.exp(-r_f*T) * S * norm.pdf(d1) * sigma / (2*math.sqrt(T))
    term2 = r_f * math.exp(-r_f*T) * S * norm.cdf(d1)
    term3 = -r_d * math.exp(-r_d*T) * K * norm.cdf(d2)
    return term1 + term2 + term3

def gk_theta_put(S, K, r_d, r_f, sigma, T):
    if norm is None: return float("nan")
    d1, d2 = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    term1 = -math.exp(-r_f*T) * S * norm.pdf(d1) * sigma / (2*math.sqrt(T))
    term2 = -r_f * math.exp(-r_f*T) * S * norm.cdf(-d1)
    term3 = r_d * math.exp(-r_d*T) * K * norm.cdf(-d2)
    return term1 + term2 + term3

def gk_rho_domestic_call(S, K, r_d, r_f, sigma, T):
    if norm is None: return float("nan")
    _, d2 = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    return -T * math.exp(-r_d*T) * K * norm.cdf(d2)

def gk_rho_domestic_put(S, K, r_d, r_f, sigma, T):
    if norm is None: return float("nan")
    _, d2 = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    return T * math.exp(-r_d*T) * K * norm.cdf(-d2)

def gk_rho_foreign_call(S, K, r_d, r_f, sigma, T):
    if norm is None: return float("nan")
    d1, _ = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    return T * math.exp(-r_f*T) * S * norm.cdf(d1)

def gk_rho_foreign_put(S, K, r_d, r_f, sigma, T):
    if norm is None: return float("nan")
    d1, _ = gk_d1_d2(S, K, r_d, r_f, sigma, T)
    return -T * math.exp(-r_f*T) * S * norm.cdf(-d1)

colA, colB = st.columns([1.2, 1])

with colA:
    st.subheader("Market & Model Inputs")
    quote_choice = st.radio("Quote convention", ["USDMXN (MXN per USD)", "MXNUSD (USD per MXN)"], index=0)
    ticker = st.text_input("Yahoo Finance ticker for FX spot", value="USDMXN=X")
    years = st.slider("History window (years)", min_value=5, max_value=15, value=10, step=1)
    r_d = st.number_input("Domestic rate r_d (annual, cont. comp.)", value=0.09, step=0.005, min_value=-0.05, max_value=0.30)
    r_f = st.number_input("Foreign rate r_f (annual, cont. comp.)", value=0.05, step=0.005, min_value=-0.05, max_value=0.20)

with colB:
    st.subheader("Option Settings")
    T = st.number_input("Maturity (years)", value=1.0, step=0.25, min_value=0.05, max_value=5.0)
    sigma_used = st.number_input("Pricing volatility σ (annualized)", value=0.15, step=0.01, min_value=0.001, max_value=5.0)

st.divider()

st.header("1) Spot Behavior & Historical Volatility (last N years)")

S0 = None
hist_vol_win = st.selectbox("Rolling window for realized vol (days)", [21, 63, 126, 252], index=3)

if yf is None:
    st.warning("yfinance is not installed. Install it to fetch FX time series (`pip install yfinance`).")
    fx = None
else:
    try:
        period_str = f"{years}y"
        fx = yf.download(ticker, period=period_str, interval="1d", auto_adjust=True, progress=False)
        if fx is None or fx.empty:
            st.warning(f"No data returned for {ticker}. Try another ticker (e.g., USDMXN=X).")
            fx = None
    except Exception as e:
        st.warning(f"Error fetching {ticker}: {e}")
        fx = None

if fx is not None:
    spot = fx["Close"].dropna().copy()
    if quote_choice.startswith("MXNUSD"):
        spot = 1.0 / spot

    S0 = float(spot.iloc[-1])

    rets = np.log(spot).diff().dropna()
    rolling_vol = rets.rolling(window=hist_vol_win).std() * np.sqrt(252)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Spot Level")
        fig = plt.figure()
        plt.plot(spot.index, spot.values)
        plt.xlabel("Date")
        plt.ylabel("Spot")
        plt.title(f"{'MXN/USD' if quote_choice.startswith('MXNUSD') else 'USD/MXN'} — {years}y")
        st.pyplot(fig)

    with col2:
        st.subheader("Rolling Realized Volatility (annualized)")
        fig2 = plt.figure()
        plt.plot(rolling_vol.index, rolling_vol.values)
        plt.xlabel("Date")
        plt.ylabel("Realized Vol")
        plt.title(f"Rolling {hist_vol_win}-day Realized Vol")
        st.pyplot(fig2)

st.divider()

st.header("2) Option Structures — Premiums, Leg Deltas, and Payoffs")

if S0 is None:
    st.warning("No spot available. Enter a manual S0 below to continue.")
    S0 = st.number_input("Manual Spot (S0)", value=18.0, step=0.1, min_value=0.0001)

K_call = st.number_input("Plain Long Call strike (Kc)", value=float(S0), step=0.5, min_value=0.0001)
K_put  = st.number_input("Plain Long Put strike (Kp)",  value=float(S0), step=0.5, min_value=0.0001)
K1_cs  = st.number_input("Call Spread: Long call strike (K1)", value=float(S0*0.95), step=0.5, min_value=0.0001)
K2_cs  = st.number_input("Call Spread: Short call strike (K2)", value=float(S0*1.05), step=0.5, min_value=0.0001)
K1_ps  = st.number_input("Put Spread: Long put strike (K1)", value=float(S0*1.05), step=0.5, min_value=0.0001)
K2_ps  = st.number_input("Put Spread: Short put strike (K2)", value=float(S0*0.95), step=0.5, min_value=0.0001)
K_low  = st.number_input("Strangle: Put strike (K_low)", value=float(S0*0.95), step=0.5, min_value=0.0001)
K_high = st.number_input("Strangle: Call strike (K_high)", value=float(S0*1.05), step=0.5, min_value=0.0001)

C_prem = gk_call(S0, K_call, r_d, r_f, sigma_used, T)
P_prem = gk_put(S0, K_put,  r_d, r_f, sigma_used, T)

C1_prem = gk_call(S0, K1_cs, r_d, r_f, sigma_used, T)
C2_prem = gk_call(S0, K2_cs, r_d, r_f, sigma_used, T)

P1_prem = gk_put(S0, K1_ps, r_d, r_f, sigma_used, T)
P2_prem = gk_put(S0, K2_ps, r_d, r_f, sigma_used, T)

P_low_prem  = gk_put(S0, K_low,  r_d, r_f, sigma_used, T)
C_high_prem = gk_call(S0, K_high, r_d, r_f, sigma_used, T)

Delta_call = gk_delta_call(S0, K_call, r_d, r_f, sigma_used, T)
Delta_put  = gk_delta_put(S0, K_put,  r_d, r_f, sigma_used, T)

Delta_longC1 = gk_delta_call(S0, K1_cs, r_d, r_f, sigma_used, T)
Delta_shortC2 = -gk_delta_call(S0, K2_cs, r_d, r_f, sigma_used, T)
Delta_longP1 = gk_delta_put(S0, K1_ps, r_d, r_f, sigma_used, T)
Delta_shortP2 = -gk_delta_put(S0, K2_ps, r_d, r_f, sigma_used, T)

Delta_strangle_put  = gk_delta_put(S0, K_low,  r_d, r_f, sigma_used, T)
Delta_strangle_call = gk_delta_call(S0, K_high, r_d, r_f, sigma_used, T)

prem_long_call = C_prem
prem_long_put  = P_prem

prem_call_spread = (C1_prem - C2_prem)
prem_put_spread  = (P1_prem - P2_prem)
prem_strangle    = (P_low_prem + C_high_prem)

delta_call_spread = Delta_longC1 + Delta_shortC2
delta_put_spread  = Delta_longP1 + Delta_shortP2
delta_strangle    = Delta_strangle_put + Delta_strangle_call

K_fwd = st.number_input("Forward delivery price K (for parity)", value=float(S0), step=0.5, min_value=0.0001)
C_fwd = gk_call(S0, K_fwd, r_d, r_f, sigma_used, T)
P_fwd = gk_put(S0, K_fwd,  r_d, r_f, sigma_used, T)
prem_forward = C_fwd - P_fwd
delta_forward = gk_delta_call(S0, K_fwd, r_d, r_f, sigma_used, T) - gk_delta_put(S0, K_fwd, r_d, r_f, sigma_used, T)

rows = []
rows += [["Long Call",  "Long Call",  K_call,  C_prem,  Delta_call]]
rows += [["Long Put",   "Long Put",   K_put,   P_prem,  Delta_put]]
rows += [["Call Spread","Long Call",  K1_cs,   C1_prem, Delta_longC1]]
rows += [["Call Spread","Short Call", K2_cs,  -C2_prem, Delta_shortC2]]
rows += [["Put Spread", "Long Put",   K1_ps,   P1_prem, Delta_longP1]]
rows += [["Put Spread", "Short Put",  K2_ps,  -P2_prem, Delta_shortP2]]
rows += [["Strangle",   "Long Put",   K_low,   P_low_prem,  Delta_strangle_put]]
rows += [["Strangle",   "Long Call",  K_high,  C_high_prem, Delta_strangle_call]]
rows += [["Forward",    "Long Call",  K_fwd,   C_fwd,  gk_delta_call(S0, K_fwd, r_d, r_f, sigma_used, T)]]
rows += [["Forward",    "Short Put",  K_fwd,  -P_fwd, -gk_delta_put(S0, K_fwd, r_d, r_f, sigma_used, T)]]

legs_df = pd.DataFrame(rows, columns=["Structure","Leg","Strike","Premium (PV)","Delta"]).round(6)
st.subheader("Leg-by-Leg Premiums and Deltas")
st.dataframe(legs_df, use_container_width=True)

totals_df = pd.DataFrame({
    "Structure": ["Long Call","Long Put","Call Spread","Put Spread","Strangle","Forward (via parity)"],
    "Premium Total (sum of legs)": [
        prem_long_call, prem_long_put, prem_call_spread, prem_put_spread, prem_strangle, prem_forward
    ],
    "Delta Total (sum of legs)": [
        Delta_call, Delta_put, delta_call_spread, delta_put_spread, delta_strangle, delta_forward
    ]
}).round(6)
st.subheader("Structure Totals = Sum of Leg Premiums and Deltas")
st.dataframe(totals_df, use_container_width=True)

lhs = C_fwd - P_fwd
rhs = math.exp(-r_f*T)*S0 - math.exp(-r_d*T)*K_fwd
st.caption(f"Forward parity check at K={K_fwd}:  C − P = {lhs:.6f}  vs  e^(−r_f T)S0 − e^(−r_d T)K = {rhs:.6f}")

st.subheader("Payoff Diagrams at Expiry (P&L)")
S_grid = np.linspace(max(1e-6, S0*0.5), S0*1.5, 300)
def payoff_call(S, K): return np.maximum(S - K, 0.0)
def payoff_put(S, K):  return np.maximum(K - S, 0.0)

fig_pay = plt.figure()
plt.plot(S_grid, payoff_call(S_grid, K_call) - prem_long_call, label="Long Call (P&L)")
plt.plot(S_grid, payoff_put(S_grid, K_put)  - prem_long_put,  label="Long Put (P&L)")
plt.plot(S_grid, payoff_call(S_grid, K1_cs) - payoff_call(S_grid, K2_cs) - prem_call_spread, label="Call Spread (P&L)")
plt.plot(S_grid, payoff_put(S_grid, K1_ps)  - payoff_put(S_grid, K2_ps) - prem_put_spread,   label="Put Spread (P&L)")
plt.plot(S_grid, payoff_put(S_grid, K_low) + payoff_call(S_grid, K_high) - prem_strangle,    label="Strangle (P&L)")
plt.plot(S_grid, (S_grid - K_fwd) - prem_forward, label="Forward (P&L)")
plt.xlabel("Spot at Expiry")
plt.ylabel("Profit / Loss")
plt.title("Strategy P&L at Expiry")
plt.legend()
st.pyplot(fig_pay)

st.divider()

st.header("3) Greeks — Plain Vanilla Call vs Put (ATM display)")
Gamma = gk_gamma(S0, S0, r_d, r_f, sigma_used, T)
Vega  = gk_vega(S0, S0, r_d, r_f, sigma_used, T)
Theta_c = gk_theta_call(S0, S0, r_d, r_f, sigma_used, T)
Theta_p = gk_theta_put(S0, S0, r_d, r_f, sigma_used, T)
Rho_d_c = gk_rho_domestic_call(S0, S0, r_d, r_f, sigma_used, T)
Rho_d_p = gk_rho_domestic_put(S0, S0, r_d, r_f, sigma_used, T)
Rho_f_c = gk_rho_foreign_call(S0, S0, r_d, r_f, sigma_used, T)
Rho_f_p = gk_rho_foreign_put(S0, S0, r_d, r_f, sigma_used, T)

greeks_df = pd.DataFrame({
    "Greek": ["Delta", "Gamma", "Vega", "Theta", "Rho (domestic)", "Rho (foreign)"],
    "Call":  [gk_delta_call(S0, S0, r_d, r_f, sigma_used, T), Gamma, Vega, Theta_c, Rho_d_c, Rho_f_c],
    "Put":   [gk_delta_put(S0, S0, r_d, r_f, sigma_used, T), Gamma, Vega, Theta_p, Rho_d_p, Rho_f_p],
}).round(6)
st.dataframe(greeks_df, use_container_width=True)

st.caption("Greeks via Garman–Kohlhagen. Structure totals above equal the sum of each leg's premiums and deltas.")
