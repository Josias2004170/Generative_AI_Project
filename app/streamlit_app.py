"""Interface de démonstration.

    pip install -r requirements.txt -r app/requirements.txt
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
NO_CONTROL = {"equal_weight", "llm_seul"}  # stratégies sans contrôle du risque
FRENCH = {"number": {"decimal": ",", "thousands": "\u202f", "grouping": [3], "currency": ["", " MAD"], "percent": "\u202f%"}}
AGENTS = {"technical": "Technique", "fundamental": "Fondamental", "sentiment": "Sentiment"}
REGIMES = {"p_bull": ("Haussier", AQUA), "p_bear": ("Baissier", YELLOW), "p_crisis": ("Crise", MAGENTA)}


def pct(x, digits=1, sign=True):
    return f"{x:{'+' if sign else ''}.{digits}%}".replace(".", ",").replace("%", " %")


def comma(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",")


def strategy_style(names):
    """Libellés et couleurs ; une stratégie nouvelle reçoit une couleur libre."""
    unknown = sorted(set(names) - set(STRATEGIES))
    style = STRATEGIES | {n: (n, SPARE[i % len(SPARE)]) for i, n in enumerate(unknown)}
    return {n: style[n] for n in style if n in set(names)}


def colors(style, **kw):
    return alt.Color(scale=alt.Scale(domain=[v[0] for v in style.values()], range=[v[1] for v in style.values()]),
                     legend=alt.Legend(title=None, orient="top", labelLimit=220), **kw)


def show(chart, height=320):
    chart = chart.properties(height=height).configure(locale=FRENCH).configure_axis(labelFontSize=12, titleFontSize=12)
    st.altair_chart(chart, width="stretch")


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


def nice(asset_name):
    return str(asset_name).replace("_", " ")


def bars(df, value, title, fmt, height=None):
    """Barres horizontales triées, valeur écrite au bout ; les deux Black-Litterman sont en bleu."""
    df = df.assign(bout=df[value].clip(lower=0), creux=df[value].clip(upper=0))
    span = df["bout"].max() - df["creux"].min()
    scale = alt.Scale(domain=[df["creux"].min() - 0.12 * span * (df["creux"].min() < 0), df["bout"].max() + 0.12 * span])
    base = alt.Chart(df).encode(y=alt.Y("Stratégie:N", title=None, sort=df.sort_values(value, ascending=False)["Stratégie"].tolist(),
                                        axis=alt.Axis(labelLimit=240, ticks=False, domain=False)))
    tips = [alt.Tooltip("Stratégie:N"), alt.Tooltip(f"{value}:Q", title=title, format=fmt)]
    bar = base.mark_bar(size=20, cornerRadius=4).encode(
        x=alt.X(f"{value}:Q", title=None, scale=scale, axis=None), tooltip=tips,
        color=alt.condition(alt.FieldOneOfPredicate("code", ["BL calibré", "BL brut"]), alt.value(BLUE), alt.value("#a9b8c9")))
    text = {"baseline": "middle", "color": INK, "fontSize": 12}
    right = base.transform_filter(alt.datum[value] >= 0).mark_text(align="left", dx=5, **text)
    left = base.transform_filter(alt.datum[value] < 0).mark_text(align="right", dx=-5, **text)
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#8a97a6").encode(x="x:Q")
    label = {"x": f"{value}:Q", "text": alt.Text(f"{value}:Q", format=fmt)}
    show(bar + zero + right.encode(**label) + left.encode(**label), height or 34 * len(df))


def named(summary):
    """Résumé trié par Sharpe, avec les libellés affichés."""
    style = strategy_style(summary.index)
    out = summary.loc[list(style)].sort_values("sharpe", ascending=False).reset_index(names="code")
    out["Stratégie"] = [style[c][0] + (" (benchmark)" if c == "MASI" else "") for c in out["code"]]
    return out


# ------------------------------------------------------------------ pages
MONTHS = "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split()
MOOD = {"p_bull": "plutôt en hausse", "p_bear": "plutôt en baisse", "p_crisis": "en crise"}


def money(x):
    return f"{x:,.0f}".replace(",", " ") + " MAD"


def long_date(d):
    d = pd.Timestamp(d)
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def page_simple():
    """Page grand public : trois choix, puis la réponse, la raison et la suite."""
    global scenario, day  # lus par wealth() et decisions_of()
    with st.container(key="hero"):
        st.title("Où placer votre argent ?", anchor=False)
        st.markdown("Choisissez un montant, un marché et une date. Les agents IA vous proposent un portefeuille.")
    with st.container(border=True):
        a, b, c = st.columns(3)
        st.session_state.setdefault("montant", 100_000)
        amount = a.number_input(":material/payments: Montant à placer (MAD)", min_value=1000, max_value=100_000_000, step=10_000,
                                key="montant")
        ids = sorted(decisions["scenario_id"].unique().tolist())
        st.session_state.setdefault("scenario", ids[0])
        scenario = b.selectbox(":material/candlestick_chart: Marché simulé", ids, key="scenario", format_func=lambda i: f"Marché {i}")
        mine = decisions[decisions["scenario_id"] == scenario]
        days = sorted(mine.loc[mine["split"].astype(str) == "validation", "date"].unique())
        if st.session_state.get("day") not in days:
            bl = mine[(mine["strategy"].astype(str) == "BL calibré") & mine["date"].isin(days)]
            accepted = sorted(bl.loc[~bl["veto"].astype(bool), "date"])
            st.session_state["day"] = (accepted or days)[0]  # première date où une proposition est acceptée
        day = pd.Timestamp(c.selectbox(":material/calendar_month: Date", days, key="day", format_func=long_date))

    w, d = decisions_of("weights_exchange"), decisions_of("decisions_exchange")
    w = w[w["strategy"].astype(str) == "BL calibré"]
    row = d[d["strategy"].astype(str) == "BL calibré"].iloc[0]
    regimes = data.delivery("regime_probabilities", scenario).set_index("date").loc[day]
    mood = MOOD[max(MOOD, key=lambda k: regimes[k])]
    cash = "CASH" in set(w["asset"].astype(str))

    with st.container(border=True):
        st.subheader(":material/pie_chart: 1. La proposition")
        st.markdown(f"Le {long_date(day)}, le marché semble **{mood}**.")
        if cash:
            st.error("Le risque est trop élevé : gardez votre argent pour l'instant.", icon=":material/block:")
        elif row["justification"].startswith(BLOCKED):
            st.error("Le risque est trop élevé : n'achetez rien et ne vendez rien. Voici le portefeuille déjà en place.",
                     icon=":material/block:")
        elif row["veto"]:
            st.warning("Le premier choix était trop risqué. Voici une version plus prudente.", icon=":material/shield:")
        else:
            st.success("Le risque est acceptable. Voici la répartition proposée.", icon=":material/check_circle:")
        if not cash:
            df = w.assign(Actif=w["asset"].map(nice).astype(str), montant=w["weight"] * amount)
            df = df[df["weight"] >= 0.005].sort_values("weight", ascending=False)
            df["texte"] = [f"{money(m)}  ({pct(x, 0, False)})" for m, x in zip(df["montant"], df["weight"])]
            base = alt.Chart(df).encode(
                y=alt.Y("Actif:N", title=None, sort=df["Actif"].tolist(), axis=alt.Axis(ticks=False, domain=False)),
                x=alt.X("montant:Q", title=None, axis=None, scale=alt.Scale(domain=[0, df["montant"].max() * 1.35])),
                tooltip=[alt.Tooltip("Actif:N"), alt.Tooltip("texte:N", title="Montant")])
            show(base.mark_bar(size=22, cornerRadius=4, color=BLUE)
                 + base.mark_text(align="left", dx=6, color=INK, fontSize=13).encode(text="texte:N"), 36 * len(df) + 10)

    with st.container(border=True):
        st.subheader(":material/psychology: 2. Pourquoi ?")
        st.markdown("Trois agents donnent leur avis sur chaque actif, pour les cinq prochains jours de bourse.")
        views = data.exchange("views_exchange")
        views = views[(views["scenario_id"] == scenario) & (views["date"] == day)]
        views = views.assign(avis=["Neutre" if k < 0.52 else "▲ Hausse" if u > 0.5 else "▼ Baisse"
                                   for k, u in zip(views["confidence"], views["p_up_cal"])],
                             agent=views["agent"].astype(str), asset=views["asset"].astype(str))
        table = views.pivot(index="asset", columns="agent", values="avis")[list(AGENTS)]
        weights = w.assign(asset=w["asset"].astype(str)).set_index("asset")["weight"].reindex(table.index).fillna(0)
        table = table.loc[weights.sort_values(ascending=False, kind="stable").index]
        table = table.set_axis([":material/show_chart: Les prix", ":material/apartment: L'entreprise", ":material/newspaper: Les actualités"], axis=1).rename(index=nice).rename_axis("Actif")
        tone = {"▲ Hausse": "color: #00701a; font-weight: 600", "▼ Baisse": "color: #b3261e; font-weight: 600"}
        st.table(table.style.map(lambda v: tone.get(v, "color: #6b7785")))
        if cash or row["justification"].startswith(BLOCKED):
            st.caption("À cette date, ces avis n'ont pas été suivis : le contrôle du risque a bloqué la décision.")
        elif row["veto"]:
            st.caption("À cette date, ces avis n'ont pas été suivis : la version prudente cherche seulement à réduire le risque.")
        else:
            st.caption("Les actifs les plus présents dans la proposition sont en haut. Le calcul tient aussi compte du risque et "
                       "de la force de chaque avis.")

    with st.container(border=True):
        st.subheader(":material/trending_up: 3. Et ensuite ?")
        if st.toggle("Voir ce que votre argent serait devenu", key="suite"):
            df, _ = wealth(["BL calibré", "equal_weight"])
            df = df[df["date"] > day].copy()
            names = {"Black-Litterman calibré": "Avec les agents IA", "Équipondéré": "En répartissant tout à parts égales"}
            start = wealth(["BL calibré", "equal_weight"])[0]
            start = start[start["date"] <= day].groupby("serie")["valeur"].last()
            df["valeur"] = df["valeur"] / df["serie"].map(start).fillna(100).astype(float) * amount
            df["serie"] = df["serie"].map(names)
            first = pd.DataFrame({"date": day, "serie": list(names.values()), "valeur": float(amount)})
            df = pd.concat([first, df], ignore_index=True)
            end = df.sort_values("date").groupby("serie")["valeur"].last()
            with st.container(horizontal=True):
                for label in names.values():
                    st.metric(label, money(end[label]), ("+" if end[label] >= amount else "-") + money(abs(end[label] - amount)),
                              border=True)
            show(line_chart(df, {"a": (names["Black-Litterman calibré"], BLUE), "e": (names["Équipondéré"], YELLOW)}, "MAD"), 300)
            st.caption(f"Jusqu'au {long_date(df['date'].max())}, avec une nouvelle décision toutes les cinq séances. "
                       "Le coût du premier achat n'est pas compté en entier.")
        else:
            st.caption("Les agents ne connaissent pas la suite au moment de décider.")
    st.info("Marché simulé, pour un projet scolaire. Ce n'est pas un conseil financier.", icon=":material/info:")


def page_home():
    st.title("Le projet en bref")
    st.markdown("Trois agents analysent un marché simulé. Black-Litterman transforme leurs avis en portefeuille, "
                "puis un contrôle du risque accepte ou refuse chaque décision.")
    common, full = data.summary(True), data.summary(False)
    if "BL calibré" in full.index:
        bl, n = full.loc["BL calibré"], int(full.loc["BL calibré", "scenarios"])
        st.caption(f"Validation sur {n} scénarios, après coûts")
        with st.container(horizontal=True):
            st.metric("Rendement moyen de Black-Litterman", pct(bl["rendement"]), border=True,
                      help="Version calibrée, sur 76 séances, non annualisé.")
            st.metric("Rendement moyen équipondéré", pct(full.loc["equal_weight", "rendement"]), border=True,
                      help="Même montant sur chaque actif : la référence la plus simple.")
            st.metric("Black-Litterman bat l'équipondéré", f"{bl['part_gagnee'] * n:.0f} fois sur {n}", border=True)
    left, right = st.columns([3, 2])
    with left, st.container(border=True, height="stretch"):
        table = named(common if len(common) else full)
        st.subheader(":material/leaderboard: Ratio de Sharpe moyen")
        st.caption(f"Rendement par unité de risque, sur {int(table['scenarios'].min())} scénarios communs. Plus il est haut, mieux c'est.")
        bars(table, "sharpe", "Sharpe", "+.2f", 330)
    with right, st.container(border=True, height="stretch"):
        st.subheader(":material/route: Les étapes")
        for target, text in ((MARKET, "Des prix simulés et le régime du moment : haussier, baissier ou crise."),
                             (AGENTS_PAGE, "Trois avis par actif, avec une probabilité et un intervalle."),
                             (PORTFOLIO, "Les poids choisis, et la réponse du contrôle du risque."),
                             (RESULTS, "Six stratégies comparées, après coûts."),
                             (LLM, "Un modèle de langage qui décide sans aide.")):
            st.page_link(target)
            st.caption(text)
    st.info("Le marché est synthétique : ces résultats ne prouvent rien sur un marché réel.", icon=":material/info:")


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
        st.metric(f"{nice(asset)} depuis le début", pct(known[asset].iloc[-1] / known[asset].iloc[0] - 1), border=True)

    with st.container(border=True):
        st.subheader(f":material/show_chart: {nice(asset)} et MASI, base 100")
        df = (100 * wide[[asset, "MASI"]] / wide[[asset, "MASI"]].iloc[0]).rename(columns=nice).rename_axis(columns="serie")
        chart = line_chart(df.stack().rename("valeur").reset_index().astype({"serie": str}),
                           {"a": (nice(asset), BLUE), "m": ("MASI", GREY)}, "Base 100")
        show(chart + marker(day, "Date choisie") + marker(split_start(prices), "Début validation"))
    with st.container(border=True):
        st.subheader(":material/stacked_line_chart: Probabilités de régime (HMM)")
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
    st.caption(f"Scénario {scenario} · {nice(asset)} · décision du {day:%d/%m/%Y} · horizon 5 séances")
    views = data.exchange("views_exchange")
    today = views[(views["scenario_id"] == scenario) & (views["date"] == day)].copy()
    today["Agent"] = today["agent"].astype(str).map(AGENTS)
    mine = today[today["asset"] == asset]
    with st.container(horizontal=True):
        for r in mine.itertuples():
            st.metric(r.Agent, "Indécis" if r.confidence < 0.52 else "Hausse" if r.p_up_cal > 0.5 else "Baisse",
                      f"confiance {pct(r.confidence, 0, False)}", delta_color="off", delta_arrow="off", border=True)

    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        st.subheader(":material/target: Rendement attendu")
        st.caption("Point : prévision. Barre : intervalle à 90 %.")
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
    with right, st.container(border=True, height="stretch"):
        st.subheader(":material/newspaper: Informations du jour")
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
        news = news.head(4)
        st.table(pd.DataFrame({"Titre": news["headline"].astype(str).map(nice).tolist()},
                              index=pd.Index(news["available_at"].dt.strftime("%d/%m/%Y"), name="Publié le")))
        st.caption("Certains titres sont volontairement faux ou trompeurs.")

    with st.container(border=True):
        st.subheader(":material/grid_on: Probabilité de hausse, tous les actifs")
        base = alt.Chart(today.assign(asset=today["asset"].map(nice).astype(str))).encode(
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


RISK = re.compile(r"(GMV )?(GARCH-t|Normale[^|]*?) VaR (-?[\d.]+)%, CVaR (-?[\d.]+)%, vol ([\d.]+)%")


def risk_message(name, reason, status):
    """Traduit la décision du contrôle du risque en une phrase."""
    if name == "llm_seul":
        st.info("Justification du modèle : " + re.sub(r"^\[somme [\d.]+ normalisée\] ", "", reason), icon=":material/smart_toy:")
        return
    if name in NO_CONTROL:
        st.info("Même poids sur chaque actif, sans contrôle du risque.", icon=":material/info:")
        return
    text, box, icon = {
        "Accepté": ("Le portefeuille proposé respecte toutes les limites de risque.", st.success, ":material/check_circle:"),
        "Repli prudent": ("Le portefeuille proposé est trop risqué. Il est remplacé par le portefeuille de variance minimale.",
                          st.warning, ":material/shield:"),
        "Aucun ordre": ("Le portefeuille proposé et le repli prudent sont trop risqués. Aucun ordre n'est passé et une "
                        "validation humaine est demandée.", st.error, ":material/block:")}[status]
    box(text, icon=icon)


def risk_table(reason):
    """Risques lus dans la justification technique, face aux limites."""
    limits = data.risk_limits()
    rows = {"Limite": [limits["max_var"], limits["max_cvar"], limits["max_volatility"]]}
    for m in RISK.finditer(reason):
        rows["Repli prudent" if m[1] else "Portefeuille proposé"] = [float(m[i]) / 100 for i in (3, 4, 5)]
    if len(rows) > 1:
        table = pd.DataFrame(rows, index=["VaR à 95 %", "CVaR à 95 %", "Volatilité"])
        over = lambda c: ["color: #b3261e; font-weight: 600" if c.name != "Limite" and x > m else ""  # noqa: E731
                          for x, m in zip(c, table["Limite"])]
        with st.container(border=True):
            st.subheader(":material/shield: Risque à 5 séances")
            st.table(table.style.format(lambda x: pct(x, 2, False)).apply(over))
            st.caption("En rouge : limite dépassée. VaR : perte dépassée dans 5 % des cas. CVaR : perte moyenne dans ces cas.")
    with st.expander("Détail technique"):
        st.text(reason)


def page_portfolio():
    st.title("Portefeuille décidé")
    st.caption(f"Scénario {scenario} · décision du {day:%d/%m/%Y}")
    w, d = decisions_of("weights_exchange"), decisions_of("decisions_exchange")
    style = strategy_style(w["strategy"].astype(str))
    name = st.selectbox("Stratégie", list(style), format_func=lambda n: style[n][0])
    row = d[d["strategy"] == name].iloc[0]
    reason = row["justification"]
    blocked = reason.startswith(BLOCKED)
    status = ("Aucun" if name in NO_CONTROL else "Aucun ordre" if blocked else "Repli prudent" if row["veto"] else "Accepté")
    with st.container(horizontal=True):
        st.metric("Contrôle du risque", status, border=True)
        st.metric("Rotation", pct(row["turnover"], 0, False), border=True, help="Achats + ventes, en part du portefeuille.")
        st.metric("Coût de la décision", pct(row["turnover"] * 0.001, 2, False), border=True,
                  help="10 points de base par unité de rotation.")
    risk_message(name, reason, status)
    mine = w[w["strategy"] == name]
    mine = mine.assign(asset=mine["asset"].astype(str).replace({"CASH": "Liquidités"}).map(nice))
    with st.container(border=True):
        st.subheader(":material/bar_chart: Poids par actif")
        base = alt.Chart(mine).encode(
            x=alt.X("asset:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("weight:Q", title="Poids", axis=alt.Axis(format=".0%")),
            tooltip=[alt.Tooltip("asset:N", title="Actif"), alt.Tooltip("weight:Q", title="Poids", format=".1%")])
        ref = alt.Chart(pd.DataFrame({"y": [0.1]})).mark_rule(color=GREY).encode(y="y:Q")
        show(ref + base.mark_bar(size=34, color=style[name][1], cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
             + base.mark_text(dy=-8, color=INK).encode(text=alt.Text("weight:Q", format=".0%")))
        st.caption("Trait gris : 10 %, le poids équipondéré." + (" Positions conservées de la décision précédente." if blocked else ""))
    if name not in NO_CONTROL:
        risk_table(reason)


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
    st.title("Résultats")
    views = [f"Six stratégies · {len(data.llm_scenarios())} scénarios", f"Sans le LLM · {decisions['scenario_id'].nunique()} scénarios"]
    mode = st.segmented_control("Comparaison", views, default=views[0], required=True, label_visibility="collapsed")
    s = data.summary(mode == views[0])
    if s.empty:
        st.info("Pas encore de résultats du LLM.", icon=":material/info:")
        return
    s, n = named(s), int(s["scenarios"].min())
    st.caption(f"Validation, moyenne sur {n} scénarios, après coûts. " + (
        "Le LLM est lent : il n'a été calculé que sur ces scénarios." if mode == views[0] else "Sans le LLM, qui n'a pas été calculé partout."))
    best, second = s.iloc[0], s[~s["code"].isin(["BL calibré", "BL brut", "MASI"])].iloc[0]
    st.markdown(f"**{best['Stratégie']}** obtient le meilleur Sharpe ({comma(best['sharpe'])}). "
                f"Première stratégie derrière Black-Litterman : **{second['Stratégie']}** ({comma(second['sharpe'])}).")
    with st.container(border=True):
        st.subheader(":material/leaderboard: Rendement moyen")
        bars(s, "rendement", "Rendement", "+.1%")
    with st.container(border=True):
        st.subheader(":material/table_chart: Comparaison détaillée")
        d = data.exchange("decisions_exchange")
        d = d[(d["split"].astype(str) == "validation")]
        if mode == views[0]:
            d = d[d["scenario_id"].isin(data.llm_scenarios())]
        blocked = d["justification"].str.startswith(BLOCKED).groupby(d["strategy"].astype(str)).mean()
        table = pd.DataFrame({
            "Stratégie": s["Stratégie"], "Sharpe": s["sharpe"], "Rendement": s["rendement"],
            "Volatilité annuelle": s["volatilite_an"], "Perte maximale": s["drawdown_max"],
            "Bat l'équipondéré": [None if c == "equal_weight" else v for c, v in zip(s["code"], s["part_gagnee"])],
            "Sans ordre": [None if c in NO_CONTROL | {"MASI"} else blocked.get(c) for c in s["code"]]})
        st.table(table.set_index("Stratégie").style.format({
            "Sharpe": comma, "Rendement": pct, "Volatilité annuelle": lambda x: pct(x, 1, False),
            "Perte maximale": pct, "Bat l'équipondéré": lambda x: pct(x, 0, False), "Sans ordre": lambda x: pct(x, 0, False)},
            na_rep="–"))
        st.caption("Bat l'équipondéré : part des scénarios gagnés. Sans ordre : décisions bloquées par le contrôle du risque, "
                   "qui ne s'applique ni au LLM ni à l'équipondéré. Le MASI est un benchmark, pas une des six stratégies.")
    with st.container(border=True):
        st.subheader(f":material/show_chart: Valeur du portefeuille, scénario {scenario}")
        df, style = wealth()
        names = {v[0]: k for k, v in style.items()}
        first = [style[c][0] for c in ("BL calibré", "llm_seul", "equal_weight", "Markowitz") if c in style]
        chosen = st.pills("Stratégies affichées", list(names), default=first, selection_mode="multi", key=f"courbes_{len(names)}")
        if chosen:
            show(line_chart(df[df["serie"].isin(chosen)], {names[c]: style[names[c]] for c in names if c in chosen}, "Base 100"), 340)
        else:
            st.caption("Choisissez au moins une stratégie.")
        if "llm_seul" not in style:
            st.caption("Le LLM n'a pas été calculé sur ce scénario.")
    with st.container(border=True):
        st.subheader(":material/fact_check: Qualité des prévisions des agents")
        f = data.forecasts()
        st.table(pd.DataFrame({"AUC": f["auc"], "Couverture de l'intervalle": f["couverture_90"]}).rename(index=AGENTS)
                 .rename_axis("Agent").sort_values("AUC", ascending=False).style.format(
            {"AUC": lambda x: comma(x, 3), "Couverture de l'intervalle": lambda x: pct(x, 1, False)}))
        st.caption("AUC : 0,5 équivaut au hasard, 1 à une prévision parfaite. Couverture visée : 90 %.")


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
        st.metric("Réponses invalides", int(failed.sum()), border=True)
        st.metric("Sommes de poids corrigées", f"{int((d['somme'] != 1).sum())} sur {len(d)}", border=True,
                  help="Le modèle a donné des poids dont la somme n'était pas 1 ; ils ont été ramenés à 1.")
        st.metric("Rotation moyenne", pct(d["turnover"].mean(), 0, False), border=True)
    with st.container(border=True):
        st.subheader(":material/show_chart: Face aux autres stratégies")
        df, style = wealth(["llm_seul", "BL calibré", "equal_weight"])
        show(line_chart(df, style, "Base 100"))
    with st.container(border=True):
        st.subheader(":material/list_alt: Décisions et justifications")
        d["texte"] = d["justification"].str.replace(r"^\[somme [\d.]+ normalisée\] ", "", regex=True)
        table = d[["date", "somme", "turnover", "texte"]].set_axis(
            ["Date", "Somme des poids", "Rotation", "Justification du modèle"], axis=1).set_index("Date")
        table.index = table.index.strftime("%d/%m/%Y")
        whole = lambda x: pct(x, 0, False)  # noqa: E731
        st.table(table.style.format({"Somme des poids": whole, "Rotation": whole}))
        st.caption("Somme des poids : total donné par le modèle avant correction. Il devrait être de 100 %.")


# ------------------------------------------------------------------ cadre commun
missing = data.missing_files()
if missing:
    st.error("Fichiers manquants : " + ", ".join(missing))
    st.markdown("Lancez `python -m djagbare.hmm` puis `python main.py`.")
    st.stop()

SIMPLE = st.Page(page_simple, title="Simulateur", icon=":material/savings:", url_path="simulateur", default=True)
HOME = st.Page(page_home, title="Le projet", icon=":material/info:", url_path="projet")
MARKET = st.Page(page_market, title="Marché", icon=":material/show_chart:", url_path="marche")
AGENTS_PAGE = st.Page(page_agents, title="Agents", icon=":material/groups:", url_path="agents")
PORTFOLIO = st.Page(page_portfolio, title="Portefeuille", icon=":material/pie_chart:", url_path="portefeuille")
RESULTS = st.Page(page_results, title="Résultats", icon=":material/leaderboard:", url_path="resultats")
LLM = st.Page(page_llm, title="LLM seul", icon=":material/smart_toy:", url_path="llm")
page = st.navigation({"": [SIMPLE], "Pour aller plus loin": [HOME, MARKET, AGENTS_PAGE, PORTFOLIO, RESULTS, LLM]})
current = page.title
st.logo(str(data.ROOT / "app" / "logo.svg"), size="large")
st.html("""<style>
.stMainBlockContainer {padding-top: 3.5rem}
.st-key-hero {background: #0f2742; border-radius: 0.8rem; padding: 1.6rem 1.8rem 1.4rem}
.st-key-hero h1, .st-key-hero p {color: #ffffff}
.st-key-hero p {opacity: 0.85}
[data-testid="stMetric"] {background: #f7f9fc}
</style>""")

for k in ("scenario", "day", "asset", "montant"):  # garder les choix quand une page n'affiche pas le réglage
    if k in st.session_state:
        st.session_state[k] = st.session_state[k]
decisions = data.read(data.EXCHANGE / "decisions_exchange.csv")
if current not in ("Simulateur", "Le projet"):
    with st.sidebar:
        ids = sorted(decisions["scenario_id"].unique().tolist())
        ids = (data.llm_scenarios() or ids) if current == "LLM seul" else ids
        if st.session_state.get("scenario") not in ids:
            st.session_state["scenario"] = ids[0]
        scenario = st.selectbox("Scénario", ids, key="scenario",
                                help="Scénarios calculés avec le LLM." if current == "LLM seul" else None)
        if current in ("Marché", "Agents", "Portefeuille"):
            days = sorted(decisions.loc[decisions["scenario_id"] == scenario, "date"].unique())
            if st.session_state.get("day") not in days:
                st.session_state["day"] = days[-12]
            day = pd.Timestamp(st.select_slider("Date de décision", days, key="day",
                                                format_func=lambda d: f"{pd.Timestamp(d):%d/%m/%Y}"))
            validation = day >= split_start(data.delivery("prices", scenario))
            st.caption("Période de validation" if validation else "Période de calibration")
        if current in ("Marché", "Agents"):
            asset = st.selectbox("Actif", [f"Actif_{i:02d}" for i in range(1, 11)], key="asset", format_func=nice)
page.run()
