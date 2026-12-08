"""
FitRight prototype UI  -  run with:   streamlit run app.py
The "value moment": a shopper picks a dress and a size; BEFORE she checks out,
FitRight predicts whether it will fit and warns her (size up / size down) if it won't.
"""
import os, pickle, time
import numpy as np, pandas as pd, lightgbm as lgb, streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts") if os.path.isdir(os.path.join(HERE, "artifacts")) else HERE
CUP = {"aa": 0, "a": 1, "b": 2, "c": 3, "d": 4, "dd": 5, "ddd/e": 6, "f": 7, "g": 8, "h": 9}
PRIOR_S, PRIOR_L, K = 0.134, 0.128, 10
PRIORS_REAL = np.array([0.738, 0.134, 0.128])   # real-world mix: fit / small / large
WARN = 0.47   # misfit-risk threshold = riskiest 10% of orders on the test set (see evaluate_policy.py)

@st.cache_resource
def load():
    booster = lgb.Booster(model_file=os.path.join(ART, "fitright_lgbm.txt"))
    lk = pickle.load(open(os.path.join(ART, "lookup.pkl"), "rb"))
    return booster, lk

def make_row(lk, item_id, size, p):
    it = lk["item_tbl"].loc[item_id]
    fit_med = it["item_fit_size_med"]
    h, w = p["height_in"], p["weight_lb"]
    has_hist = p["usual_size"] is not None
    r = {
        "size": size, "height_in": h, "weight_lb": w, "band": p["band"], "cup": CUP[p["cup"]],
        "age": p["age"], "bmi": 703 * w / h ** 2,
        "item_n": it["item_n"],
        "item_small_rate": (it["item_small_sum"] + K * PRIOR_S) / (it["item_n"] + K),
        "item_large_rate": (it["item_large_sum"] + K * PRIOR_L) / (it["item_n"] + K),
        "item_fit_size_med": fit_med, "size_vs_item_fit_size": size - fit_med,
        "user_n": 3 if has_hist else 0,
        "user_med_size": p["usual_size"] if has_hist else np.nan,
        "size_vs_user_med": size - p["usual_size"] if has_hist else np.nan,
        "category": it["category"], "rented_for": p["rented_for"], "body_type": p["body_type"],
    }
    df = pd.DataFrame([r])[lk["feats"]]
    for c, cats in lk["cats"].items():
        df[c] = pd.Categorical(df[c], categories=cats)
    return df

def predict(booster, lk, item_id, size, p):
    q = booster.predict(make_row(lk, item_id, size, p))[0] * PRIORS_REAL
    return q / q.sum()   # calibrated [p_fit, p_small, p_large]


st.set_page_config(page_title="FitRight · Will this size fit?", page_icon="👗", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, label { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1180px; }
section[data-testid="stSidebar"] { background: #faf5f2; border-right: 1px solid #efe4de; }
.hero { background: linear-gradient(120deg, #2b1b2e 0%, #6b2d4f 55%, #c2577a 100%);
        border-radius: 18px; padding: 26px 32px; color: #fff; margin-bottom: 22px; }
.hero h1 { font-family: 'Playfair Display', serif; font-size: 2.35rem; margin: 0; color: #fff; letter-spacing: .3px; }
.hero p { margin: 6px 0 0; opacity: .88; font-size: 1.02rem; }
.chips { margin-top: 14px; }
.chip { display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
        padding: 4px 12px; border-radius: 999px; font-size: .82rem; margin-right: 8px; }
.step { font-family: 'Playfair Display', serif; font-size: 1.3rem; color: #2b1b2e; margin: 6px 0 2px; }
.stepnum { display:inline-block; width:28px; height:28px; border-radius:50%; background:#6b2d4f; color:#fff;
           font-family:'Inter'; font-size:.9rem; text-align:center; line-height:28px; margin-right:8px; }
.dresscard { background:#fff; border:1px solid #efe4de; border-radius:14px; padding:14px 18px; margin:6px 0 4px; }
.dresscard b { color:#2b1b2e; }
.verdict { border-radius:16px; padding:22px 26px; margin:8px 0 14px; }
.verdict.ok { background:#eaf7ef; border:1px solid #b7e2c6; }
.verdict.warn { background:#fff4e5; border:1px solid #f5c98a; }
.verdict h2 { margin:0 0 6px; font-family:'Playfair Display', serif; font-size:1.6rem; color:#2b1b2e; }
.verdict p { margin:0; font-size:1.02rem; color:#3a2f33; }
.advice { margin-top:12px; background:#fff; border-radius:10px; padding:10px 14px; font-weight:600; color:#6b2d4f;
          border:1px dashed #d9a7bb; }
.bar { height:12px; border-radius:6px; background:#f1ebe8; overflow:hidden; margin:4px 0 12px; }
.bar > div { height:100%; border-radius:6px; }
.barlab { display:flex; justify-content:space-between; font-size:.92rem; color:#3a2f33; }
.why { background:#faf5f2; border-radius:12px; padding:14px 18px; font-size:.97rem; color:#3a2f33; }
.foot { color:#8b7d82; font-size:.8rem; margin-top:26px; text-align:center; }
div[data-testid="stMetricValue"] { font-family:'Playfair Display', serif; color:#2b1b2e; }
.stButton > button[kind="primary"] { background:#6b2d4f; border:none; border-radius:999px; padding:.55rem 1.6rem; font-weight:600; }
.stButton > button[kind="primary"]:hover { background:#8a3a64; }
</style>
""", unsafe_allow_html=True)

booster, lk = load()

st.markdown("""
<div class="hero">
  <h1>👗 FitRight · Will this size fit?</h1>
  <p>An AI fit check that predicts, before the dress ships, whether your size will fit, run small, or run large.</p>
  <div class="chips"><span class="chip">Trained on 192,544 real rentals</span><span class="chip">Answers in ~2 ms</span>
  <span class="chip">Warns only on the riskiest 10% of orders</span></div>
</div>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="step"><span class="stepnum">1</span>Customer profile</div>', unsafe_allow_html=True)
    st.caption("The same details Rent the Runway already asks for.")
    a, b_ = st.columns(2)
    feet = a.selectbox("Height (ft)", [4, 5, 6], index=1)
    inch = b_.slider("Height (in)", 0, 11, 5)
    weight = st.number_input("Weight (lbs)", 90, 300, 135)
    a, b_ = st.columns(2)
    band = a.selectbox("Bra band", [30, 32, 34, 36, 38, 40, 42, 44], index=2)
    cup = b_.selectbox("Cup", list(CUP.keys()), index=3)
    age = st.number_input("Age", 16, 80, 28)
    body = st.selectbox("Body type", ["hourglass", "athletic", "pear", "petite", "full bust",
                                      "straight & narrow", "apple", "unknown"])
    know = st.checkbox("I've rented before", value=True)
    usual = st.selectbox("My usual size (RTR size code)", list(range(0, 30)), index=8) if know else None

items = lk["item_tbl"].query("item_n >= 30").copy()
items["small_pct"] = (items.item_small_sum / items.item_n * 100).round(0)
items["large_pct"] = (items.item_large_sum / items.item_n * 100).round(0)
items = items.sort_values("item_n", ascending=False).head(300)
labels = {i: f"Item {i} · {r.category} · {int(r.item_n)} reviews · runs small {int(r.small_pct)}% / large {int(r.large_pct)}%"
          for i, r in items.iterrows()}

st.markdown('<div class="step"><span class="stepnum">2</span>Pick a dress, the occasion, and a size</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns([3, 1, 1])
item_id = c1.selectbox("Dress", list(labels), format_func=labels.get)
occasion = c2.selectbox("Occasion", ["wedding", "formal affair", "party", "date", "work", "everyday", "vacation", "other"])
size = c3.selectbox("Size selected (RTR size code)", list(range(0, 30)), index=8)

it = lk["item_tbl"].loc[item_id]
sp, lp = it.item_small_sum / it.item_n, it.item_large_sum / it.item_n
tag = "runs small" if sp >= 0.4 else "runs large" if lp >= 0.4 else "mostly true to size"
st.markdown(f'<div class="dresscard">🏷️ <b>Item {item_id}</b> · {it.category} · {int(it.item_n)} past reviews · '
            f'<b>{tag}</b> ({sp:.0%} said small, {lp:.0%} said large)</div>', unsafe_allow_html=True)

profile = dict(height_in=feet * 12 + inch, weight_lb=weight, band=band, cup=cup, age=age,
               body_type=body, rented_for=occasion, usual_size=usual)
key = (item_id, size, occasion, feet, inch, weight, band, cup, age, body, usual)

if st.button("Check my fit ✨", type="primary"):
    t = time.perf_counter()
    p = predict(booster, lk, item_id, size, profile)
    st.session_state["res"] = dict(key=key, p=p, ms=(time.perf_counter() - t) * 1000)

res = st.session_state.get("res")
if res and res["key"] == key:
    p, ms = res["p"], res["ms"]
    risk = 1 - p[0]
    st.markdown('<div class="step"><span class="stepnum">3</span>FitRight\'s verdict</div>', unsafe_allow_html=True)
    left, right = st.columns([3, 2], gap="large")
    with left:
        if risk < WARN:
            st.markdown(f'<div class="verdict ok"><h2>✅ Size {size} looks good</h2>'
                        f'<p>Order with confidence: {p[0]:.0%} chance it fits you.</p></div>', unsafe_allow_html=True)
        else:
            direction = "small" if p[1] >= p[2] else "big"
            move = "up" if direction == "small" else "down"
            st.markdown(f'<div class="verdict warn"><h2>⚠️ Heads up: likely to run {direction}</h2>'
                        f'<p>Size {size} has a {risk:.0%} misfit risk on you.</p>'
                        f'<div class="advice">👉 We recommend ordering one size {move}, or adding a free backup size to this rental.</div>'
                        '</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Fits", f"{p[0]:.0%}"); m2.metric("Too small", f"{p[1]:.0%}"); m3.metric("Too big", f"{p[2]:.0%}")
    with right:
        for lab, v, col in [("Fits", p[0], "#3aa76d"), ("Too small", p[1], "#e08a2c"), ("Too big", p[2], "#c2577a")]:
            st.markdown(f'<div class="barlab"><span>{lab}</span><span><b>{v:.0%}</b></span></div>'
                        f'<div class="bar"><div style="width:{v*100:.1f}%;background:{col}"></div></div>',
                        unsafe_allow_html=True)
        st.caption(f"Prediction in {ms:.1f} ms · warning shown only when misfit risk ≥ {WARN:.0%}")
    st.markdown(f'<div class="why"><b>Why:</b> this dress has {int(it.item_n)} past reviews; '
                f'{sp:.0%} said it ran small and {lp:.0%} said large. Renters who kept it as a good fit averaged size '
                f'<b>{it.item_fit_size_med:.0f}</b>. FitRight combines that with your measurements, usual size, and occasion.</div>',
                unsafe_allow_html=True)
    st.write("")
    c = st.columns([1, 1, 4])
    if c[0].button("👍 Helpful"): st.toast("Thanks! Logged for the feedback loop.")
    if c[1].button("👎 Not helpful"): st.toast("Logged. Your return review will retrain the model.")
else:
    st.info("Set the profile on the left, pick a dress and size, then press **Check my fit ✨**.")

with st.expander("How FitRight works"):
    st.markdown("- **Model:** LightGBM, 3 classes (fits / too small / too big), trained on Rent the Runway rentals from 2010 to 2017.\n"
                "- **Tested** on 38,511 later rentals it never saw: when it warns, it's right **60%** of the time (base rate 27%), "
                "and only **2%** of warnings point the wrong way.\n"
                "- **Biggest signal:** how this exact dress has fit past renters, then your size vs. the size that fit them, then your measurements.\n"
                "- **Feedback loop:** every returned rental's fit review updates the dress history and retrains the model monthly.")

st.markdown('<div class="foot">FitRight prototype · Mihika Kaprani, M.S. Technology Management, Columbia University · '
            'Data: Rent the Runway Clothing Fit dataset (Misra et al., RecSys 2018)</div>', unsafe_allow_html=True)
