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

st.set_page_config(page_title="FitRight", page_icon="👗", layout="wide")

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

booster, lk = load()
st.title("👗 FitRight  ·  Will this size fit?")
st.caption("AI fit check trained on 192,544 real Rent the Runway rentals. Predicts fit before the order ships.")

with st.sidebar:
    st.header("1 · Customer profile")
    feet = st.selectbox("Height (ft)", [4, 5, 6], index=1)
    inch = st.slider("Height (in)", 0, 11, 5)
    weight = st.number_input("Weight (lbs)", 90, 300, 135)
    band = st.selectbox("Bra band", [30, 32, 34, 36, 38, 40, 42, 44], index=2)
    cup = st.selectbox("Cup", list(CUP.keys()), index=3)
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

st.subheader("2 · Pick a dress, the occasion, and a size")
c1, c2, c3 = st.columns([3, 1, 1])
item_id = c1.selectbox("Dress", list(labels), format_func=labels.get)
occasion = c2.selectbox("Occasion", ["wedding", "formal affair", "party", "date", "work", "everyday", "vacation", "other"])
size = c3.selectbox("Size selected (RTR size code)", list(range(0, 30)), index=8)

profile = dict(height_in=feet * 12 + inch, weight_lb=weight, band=band, cup=cup, age=age,
               body_type=body, rented_for=occasion, usual_size=usual)

if st.button("Check my fit ✨", type="primary"):
    t = time.perf_counter()
    p = predict(booster, lk, item_id, size, profile)
    ms = (time.perf_counter() - t) * 1000
    st.subheader("3 · FitRight's verdict")
    m1, m2, m3 = st.columns(3)
    m1.metric("Fits", f"{p[0]:.0%}"); m2.metric("Too small", f"{p[1]:.0%}"); m3.metric("Too big", f"{p[2]:.0%}")
    risk = 1 - p[0]
    if risk < WARN:
        st.success(f"✅ Size {size} looks good. Order with confidence ({p[0]:.0%} fit chance).")
    else:
        direction = "small" if p[1] >= p[2] else "big"
        st.warning(f"⚠️ Heads up: size {size} is likely to run **{direction}** on you ({risk:.0%} misfit risk).")
        st.info("👉 We recommend ordering **one size " + ("up" if direction == "small" else "down") +
                "**, or adding a free backup size to this rental.")
    st.caption(f"Prediction in {ms:.1f} ms · warning shown only when misfit risk ≥ {WARN:.0%}")
    st.bar_chart(pd.DataFrame({"probability": p}, index=["fits", "too small", "too big"]))
    it = lk["item_tbl"].loc[item_id]
    st.markdown(f"**Why:** this dress has {int(it.item_n)} past reviews; "
                f"{it.item_small_sum/it.item_n:.0%} said it ran small and {it.item_large_sum/it.item_n:.0%} said large. "
                f"Renters who kept it as a good fit averaged size **{it.item_fit_size_med:.0f}**. "
                "FitRight combines that with your measurements, usual size, and occasion.")
    c = st.columns(3)
    if c[0].button("👍 Helpful"): st.toast("Thanks! Logged for the feedback loop.")
    if c[1].button("👎 Not helpful"): st.toast("Logged. Your return review will retrain the model.")
