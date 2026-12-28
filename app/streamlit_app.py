"""Interface de démonstration.

    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py      # depuis la racine du projet
"""

import re

import altair as alt
import pandas as pd
import streamlit as st

import data

st.set_page_config(page_title="Portefeuilles et agents IA", page_icon=":material/monitoring:", layout="wide")

# Une couleur par entité, identique sur toutes les pages
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY, INK = "#8a8a8a", "#191919"
STRATEGIES = {
    "BL calibré": ("Black-Litterman calibré", BLUE),
    "llm_seul": ("LLM seul", ORANGE),
    "Markowitz": ("Markowitz", AQUA),
    "equal_weight": ("Équipondéré", YELLOW),
    "BL brut": ("Black-Litterman brut", MAGENTA),
    "Risk Parity": ("Risk Parity", GREEN),
    "MASI": ("MASI", GREY),
}
SPARE = [VIOLET, RED]
BLOCKED = "VALIDATION_HUMAINE"  # double veto : aucun ordre passé
AGENTS = {"technical": "Technique", "fundamental": "Fondamental", "sentiment": "Sentiment"}
REGIMES = {"p_bull": ("Haussier", AQUA), "p_bear": ("Baissier", YELLOW), "p_crisis": ("Crise", MAGENTA)}


def pct(x, digits=1, sign=True):
    return f"{x:{'+' if sign else ''}.{digits}%}".replace(".", ",").replace("%", " %")


def strategy_style(names):
    """Libellés et couleurs ; une stratégie nouvelle reçoit une couleur libre."""
    unknown = sorted(set(names) - set(STRATEGIES))
    style = STRATEGIES | {n: (n, SPARE[i % len(SPARE)]) for i, n in enumerate(unknown)}
    return {n: style[n] for n in style if n in set(names)}


def colors(style, **kw):
    return alt.Color(scale=alt.Scale(domain=[v[0] for v in style.values()], range=[v[1] for v in style.values()]),
                     legend=alt.Legend(title=None, orient="top", labelLimit=220), **kw)


def show(chart, height=320):
    st.altair_chart(chart.properties(height=height), width="stretch")


def line_chart(df, style, y_title):
    """Courbes avec repère vertical et infobulle commune au survol."""
    names = [v[0] for v in style.values() if v[0] in set(df["serie"])]
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    short = (df["date"].max() - df["date"].min()).days < 180
    axis = alt.Axis(format="%d/%m" if short else "%m/%Y", grid=False)
    base = alt.Chart(df).encode(x=alt.X("date:T", title=None, axis=axis))
    lines = base.mark_line(strokeWidth=2).encode(
        y=alt.Y("valeur:Q", title=y_title, scale=alt.Scale(zero=False)), color=colors(style, shorthand="serie:N"))
    rule = base.transform_pivot("serie", value="valeur", groupby=["date"]).mark_rule(color=GREY).encode(
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", title="Date", format="%d/%m/%Y")]
        + [alt.Tooltip(f"{n}:Q", format=".1f") for n in names]).add_params(hover)
    points = lines.mark_circle(size=60).encode(opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    return lines + points + rule


# ------------------------------------------------------------------ pages
def page_market():
    st.title("Marché simulé")
    st.caption(f"Scénario {scenario} · données synthétiques")
    prices = data.delivery("prices", scenario)
    regimes = data.delivery("regime_probabilities", scenario).sort_values("date")
    wide = prices.pivot(index="date", columns="asset", values="price").sort_index()
    today = regimes.set_index("date").loc[day]
    top = max(REGIMES, key=lambda k: today[k])
    known = wide.loc[:day]
    with st.container(horizontal=True):
        st.metric(f"Régime estimé au {day:%d/%m/%Y}", REGIMES[top][0], border=True)
        st.metric("Probabilité de ce régime", pct(today[top], 0, False), border=True)
        st.metric("MASI depuis le début", pct(known["MASI"].iloc[-1] / known["MASI"].iloc[0] - 1), border=True)
        st.metric(f"{asset} depuis le début", pct(known[asset].iloc[-1] / known[asset].iloc[0] - 1), border=True)

    with st.container(border=True):
        st.subheader(f"{asset} et MASI, base 100")
        df = (100 * wide[[asset, "MASI"]] / wide[[asset, "MASI"]].iloc[0]).rename_axis(columns="serie")
        chart = line_chart(df.stack().rename("valeur").reset_index().astype({"serie": str}),
                           {"a": (asset, BLUE), "m": ("MASI", GREY)}, "Base 100")
        show(chart + marker(day, "Date choisie") + marker(split_start(prices), "Début validation"))
    with st.container(border=True):
        st.subheader("Probabilités de régime (HMM)")
        df = regimes.melt("date", list(REGIMES), "code", "p")
        df["serie"] = df["code"].map({k: v[0] for k, v in REGIMES.items()})
        df["ordre"] = df["code"].map({k: i for i, k in enumerate(REGIMES)})
        area = alt.Chart(df).mark_area(stroke="white", strokeWidth=0.5).encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%m/%Y", grid=False)),
            y=alt.Y("p:Q", title="Probabilité", stack="zero", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
            color=colors(REGIMES, shorthand="serie:N"), order="ordre:O",
            tooltip=[alt.Tooltip("date:T", title="Date", format="%d/%m/%Y"), alt.Tooltip("serie:N", title="Régime"),
                     alt.Tooltip("p:Q", title="Probabilité", format=".0%")])
        show(area + marker(day), 240)
        st.caption("À chaque date, le HMM n'utilise que les prix déjà connus.")


def split_start(prices):
    return prices.loc[prices["split"] == "validation", "date"].min()


def marker(when, text=None):
    df = pd.DataFrame({"date": [when], "t": [text or ""]})
    rule = alt.Chart(df).mark_rule(color=INK, strokeWidth=1).encode(x="date:T")
    if not text:
        return rule
    start = text.startswith("Début")  # à gauche de son trait, pour ne pas croiser l'autre
    return rule + alt.Chart(df).mark_text(
        align="right" if start else "left", dx=-5 if start else 5, baseline="top", color="#666666", fontSize=12).encode(
        x="date:T", y=alt.value(4 if start else 20), text="t:N")


def page_agents():
    st.title("Avis des agents")
    st.caption(f"Scénario {scenario} · {asset} · décision du {day:%d/%m/%Y} · horizon 5 séances")
    views = data.exchange("views_exchange")
    today = views[(views["scenario_id"] == scenario) & (views["date"] == day)].copy()
    today["Agent"] = today["agent"].astype(str).map(AGENTS)
    mine = today[today["asset"] == asset]
    with st.container(horizontal=True):
        for r in mine.itertuples():
            st.metric(r.Agent, "Indécis" if r.confidence < 0.52 else "Hausse" if r.p_up_cal > 0.5 else "Baisse",
                      f"confiance {pct(r.confidence, 0, False)}", delta_color="off", delta_arrow="off", border=True)

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Rendement attendu et intervalle à 90 %")
        reveal = st.toggle("Afficher le rendement réalisé ensuite", help="Inconnu des agents au moment de la décision.")
        y = alt.Y("Agent:N", title=None, sort=list(AGENTS.values()))
        tips = [alt.Tooltip("Agent:N"), alt.Tooltip("q:Q", title="Attendu", format="+.2%"),
                alt.Tooltip("q_low:Q", title="Borne basse", format="+.1%"),
                alt.Tooltip("q_high:Q", title="Borne haute", format="+.1%")]
        base = alt.Chart(mine).encode(y=y, tooltip=tips)
        chart = (alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#c8c8c8").encode(x="x:Q")
                 + base.mark_bar(height=6, color="#b6d5f8", cornerRadius=3).encode(
                     x=alt.X("q_low:Q", title="Rendement à 5 séances", axis=alt.Axis(format="+.0%")), x2="q_high:Q")
                 + base.mark_circle(size=140, color=BLUE, opacity=1).encode(x="q:Q"))
        if reveal:
            wide = data.delivery("prices", scenario).pivot(index="date", columns="asset", values="price").sort_index()[asset]
            k = wide.index.get_loc(day)
            if k + 5 < len(wide):
                real = wide.iloc[k + 5] / wide.iloc[k] - 1
                chart += alt.Chart(pd.DataFrame({"x": [real]})).mark_rule(color=ORANGE, strokeWidth=2).encode(x="x:Q")
                st.markdown(f"Réalisé (trait orange) : **{pct(real, 2)}**")
            else:
                st.caption("Pas encore 5 séances après cette date.")
        show(chart, 200)
    with right, st.container(border=True):
        st.subheader("Informations du jour")
        f = data.delivery("fundamentals", scenario)
        f = f[(f["asset"] == asset) & (f["available_at"] <= day)].sort_values("available_at").iloc[-1]
        p = data.delivery("prices", scenario)
        price = p.loc[(p["asset"] == asset) & (p["date"] == day), "price"].iloc[0]
        with st.container(horizontal=True):
            st.metric("Prix", f"{price:.1f}".replace(".", ","))
            st.metric("Valeur fondamentale", f"{f['fair_value']:.1f}".replace(".", ","))
            st.metric("ROE", pct(f["roe"], 1, False))
            st.metric("Dette", pct(f["debt_ratio"], 0, False))
        news = data.delivery("news", scenario)
        news = news[(news["asset"] == asset) & (news["available_at"] <= day)].sort_values("available_at", ascending=False)
        st.dataframe(news.head(4)[["available_at", "headline"]], hide_index=True, width="stretch", column_config={
            "available_at": st.column_config.DateColumn("Publié le", format="DD/MM/YYYY", width="small"), "headline": "Titre"})
        st.caption("Certains titres sont volontairement faux ou trompeurs.")

    with st.container(border=True):
        st.subheader("Probabilité de hausse, tous les actifs")
        base = alt.Chart(today.astype({"asset": str})).encode(
            x=alt.X("asset:N", title=None, axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("Agent:N", title=None, sort=list(AGENTS.values())))
        cells = base.mark_rect(stroke="white", strokeWidth=2, cornerRadius=4).encode(
            color=alt.Color("p_up_cal:Q", title=None, legend=None,
                            scale=alt.Scale(domain=[0.2, 0.5, 0.8], range=[RED, "#efefef", BLUE], clamp=True)),
            tooltip=[alt.Tooltip("Agent:N"), alt.Tooltip("asset:N", title="Actif"),
                     alt.Tooltip("p_up_cal:Q", title="Probabilité de hausse", format=".1%"),
                     alt.Tooltip("q:Q", title="Rendement attendu", format="+.2%")])
        show(cells + base.mark_text(color=INK).encode(text=alt.Text("p_up_cal:Q", format=".0%")), 190)
        st.caption("Bleu : hausse probable. Rouge : baisse probable. Gris : indécis.")


def decisions_of(name):
    d = data.exchange(name)
    return d[(d["scenario_id"] == scenario) & (d["date"] == day)]


def page_portfolio():
    st.title("Portefeuille décidé")
    st.caption(f"Scénario {scenario} · décision du {day:%d/%m/%Y}")
    w, d = decisions_of("weights_exchange"), decisions_of("decisions_exchange")
    style = strategy_style(w["strategy"].astype(str))
    name = st.selectbox("Stratégie", list(style), format_func=lambda n: style[n][0])
    row = d[d["strategy"] == name].iloc[0]
    with st.container(horizontal=True):
        st.metric("Rotation", pct(row["turnover"], 0, False), border=True, help="Achats + ventes, en part du portefeuille.")
        st.metric("Coût (10 points de base)", pct(row["turnover"] * 0.001, 2, False), border=True)
        st.metric("Contrôle du risque", "Aucun ordre" if row["justification"].startswith(BLOCKED)
                  else "Repli prudent" if row["veto"] else "Accepté", border=True,
                  help="Repli prudent : portefeuille de variance minimale. Aucun ordre : ce repli est refusé aussi, "
                       "les positions sont conservées.")
    st.markdown(f"**Justification :** {row['justification']}")
    with st.container(border=True):
        st.subheader("Poids par actif")
        base = alt.Chart(w[w["strategy"] == name].astype({"asset": str}).replace({"asset": {"CASH": "Liquidités"}})).encode(
            x=alt.X("asset:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("weight:Q", title="Poids", axis=alt.Axis(format=".0%")),
            tooltip=[alt.Tooltip("asset:N", title="Actif"), alt.Tooltip("weight:Q", title="Poids", format=".1%")])
        ref = alt.Chart(pd.DataFrame({"y": [0.1]})).mark_rule(color=GREY).encode(y="y:Q")
        show(ref + base.mark_bar(size=34, color=style[name][1], cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
             + base.mark_text(dy=-8, color=INK).encode(text=alt.Text("weight:Q", format=".0%")))
        st.caption("Trait gris : 10 %, le poids équipondéré.")


def wealth(strategies=None):
    b = data.exchange("backtest_returns")
    b = b[(b["scenario_id"] == scenario) & (b["split"].astype(str) == "validation")].astype({"strategy": str}).sort_values("date")
    if strategies:
        b = b[b["strategy"].isin(strategies)]
    style = strategy_style(b["strategy"])
    b["valeur"] = 100 * (1 + b["net_return"]).groupby(b["strategy"]).cumprod()
    b["serie"] = b["strategy"].map({k: v[0] for k, v in style.items()})
    return b[["date", "serie", "valeur"]], style


def page_results():
    st.title("Résultats sur la validation")
    views = ["Scénarios du LLM : six stratégies", "Tous les scénarios : sans le LLM"]
    mode = st.segmented_control("Comparaison", views, default=views[0], required=True)
    s = data.summary(mode == views[0]).copy()
    if s.empty:
        st.info("Pas encore de résultats du LLM.", icon=":material/info:")
        return
    style = strategy_style(s.index)
    s = s.loc[list(style)]
    with st.container(border=True):
        st.subheader("Écart moyen avec l'équipondéré")
        df = s.drop(index="equal_weight").reset_index(names="code")
        df["Stratégie"] = [style[c][0] for c in df["code"]]
        base = alt.Chart(df).encode(
            y=alt.Y("Stratégie:N", title=None, sort="-x", axis=alt.Axis(labelLimit=220)),
            x=alt.X("ecart_reference:Q", title="Écart de rendement, après coûts", axis=alt.Axis(format="+.1%")),
            tooltip=[alt.Tooltip("Stratégie:N"), alt.Tooltip("ecart_reference:Q", title="Écart", format="+.2%"),
                     alt.Tooltip("scenarios:Q", title="Scénarios")])
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=GREY).encode(x="x:Q")
        show(base.mark_bar(size=20, cornerRadius=4, color=BLUE) + zero, 200)
        d = data.exchange("decisions_exchange")
        d = d[d["split"].astype(str) == "validation"]
        blocked = d["justification"].str.startswith(BLOCKED).groupby(d["strategy"].astype(str)).mean()
        table = pd.DataFrame({
            "Stratégie": [style[c][0] for c in s.index], "Scénarios": s["scenarios"].astype(int),
            "Rendement": s["rendement"].map(pct), "Écart": s["ecart_reference"].map(lambda x: pct(x, 2)),
            "Volatilité annuelle": s["volatilite_an"].map(lambda x: pct(x, 1, False)),
            "Perte maximale": s["drawdown_max"].map(pct),
            "Décisions sans ordre": [pct(blocked.get(c, 0), 0, False) for c in s.index]})
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Le MASI est un benchmark, pas une des six stratégies. Le LLM seul est limité à quelques scénarios, "
                   "car il est lent, et il ne passe pas par le contrôle du risque.")
    with st.container(border=True):
        st.subheader(f"Valeur du portefeuille, scénario {scenario}")
        df, line_style = wealth([c for c in s.index if c != "BL brut"])
        show(line_chart(df, line_style, "Base 100"), 360)
        st.caption("Black-Litterman brut n'est pas tracé : sa courbe se confond avec la version calibrée.")
    with st.container(border=True):
        st.subheader("Qualité des prévisions")
        f = data.forecasts()
        st.dataframe(pd.DataFrame({
            "Agent": [AGENTS.get(a, a) for a in f.index],
            "AUC (0,5 = hasard)": f["auc"].map(lambda x: f"{x:.3f}".replace(".", ",")),
            "Couverture de l'intervalle (cible 90 %)": f["couverture_90"].map(lambda x: pct(x, 1, False)),
            "Prévisions évaluées": f["n"].map(lambda n: f"{n:,}".replace(",", " "))}),
            hide_index=True, width="stretch")


def page_llm():
    st.title("LLM seul")
    d = data.exchange("decisions_exchange")
    d = d[d["strategy"].astype(str) == "llm_seul"]
    available = sorted(d["scenario_id"].unique())
    if scenario not in available:
        st.info(f"Pas de décision du LLM pour le scénario {scenario}. "
                + (f"Scénarios disponibles : {', '.join(map(str, available))}." if available else
                   "Lancez : `python main.py --llm rabab.ollama:complete --llm-scenarios 5`"), icon=":material/info:")
        return
    st.caption(f"Scénario {scenario} · modèle local (Ollama) · décide seulement sur la validation")
    d = d[d["scenario_id"] == scenario].sort_values("date").copy()
    d["somme"] = [float(m[1]) if (m := re.match(r"\[somme ([\d.]+) normalisée\]", j)) else 1.0 for j in d["justification"]]
    failed = d["justification"].str.startswith("REPLI")
    with st.container(horizontal=True):
        st.metric("Décisions", len(d), border=True)
        st.metric("Réponses inexploitables", int(failed.sum()), border=True)
        st.metric("Sommes de poids corrigées", int((d["somme"] != 1).sum()), border=True,
                  help="Le modèle a donné des poids dont la somme n'était pas 1 ; ils ont été ramenés à 1.")
        st.metric("Rotation moyenne", pct(d["turnover"].mean(), 0, False), border=True)
    with st.container(border=True):
        st.subheader("Face aux autres stratégies")
        df, style = wealth(["llm_seul", "BL calibré", "equal_weight"])
        show(line_chart(df, style, "Base 100"))
    with st.container(border=True):
        st.subheader("Décisions et justifications")
        d["texte"] = d["justification"].str.replace(r"^\[somme [\d.]+ normalisée\] ", "", regex=True)
        st.dataframe(d[["date", "somme", "turnover", "texte"]], hide_index=True, width="stretch", column_config={
            "date": st.column_config.DateColumn("Date", format="DD/MM/YYYY", width="small"),
            "somme": st.column_config.NumberColumn("Somme donnée", format="%.2f", width="small"),
            "turnover": st.column_config.NumberColumn("Rotation", format="percent", width="small"),
            "texte": st.column_config.TextColumn("Justification du modèle", width="large")})


# ------------------------------------------------------------------ cadre commun
missing = data.missing_files()
if missing:
    st.error("Fichiers manquants : " + ", ".join(missing))
    st.markdown("Lancez `python -m djagbare.hmm` puis `python main.py`.")
    st.stop()

page = st.navigation([
    st.Page(page_market, title="Marché", icon=":material/show_chart:", url_path="marche", default=True),
    st.Page(page_agents, title="Agents", icon=":material/groups:", url_path="agents"),
    st.Page(page_portfolio, title="Portefeuille", icon=":material/pie_chart:", url_path="portefeuille"),
    st.Page(page_results, title="Résultats", icon=":material/leaderboard:", url_path="resultats"),
    st.Page(page_llm, title="LLM seul", icon=":material/smart_toy:", url_path="llm"),
])
decisions = data.read(data.EXCHANGE / "decisions_exchange.csv")
with st.sidebar:
    scenario = st.selectbox("Scénario", sorted(decisions["scenario_id"].unique()))
    days = sorted(decisions.loc[decisions["scenario_id"] == scenario, "date"].unique())
    day = pd.Timestamp(st.select_slider("Date de décision", days, value=days[-12],
                                        format_func=lambda d: f"{pd.Timestamp(d):%d/%m/%Y}"))
    asset = st.selectbox("Actif", [f"Actif_{i:02d}" for i in range(1, 11)])
    first_validation = split_start(data.delivery("prices", scenario))
    st.caption("Période : " + ("validation" if day >= first_validation else "calibration"))
page.run()
