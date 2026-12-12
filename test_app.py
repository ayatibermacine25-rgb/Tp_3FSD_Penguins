"""Test automatique de PenguinLab : lance l'application sans navigateur et vérifie
(1) qu'aucune page ne plante, (2) que les chiffres affichés = chiffres recalculés
indépendamment depuis le CSV, (3) que les filtres et le bouton Reset marchent.

Utilisation :   python test_app.py
"""
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).parent
APP = str(HERE / "app.py")
PAGES = ["Overview", "Species analysis", "Measurements", "Relationships", "Prediction Lab",
         "Data quality", "Dictionary & cleaning log", "Conclusions & limits"]
MES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

results = []
def check(name, cond, detail=""):
    results.append(bool(cond))
    print(("PASS  " if cond else "FAIL  ") + name + (f"   -> {detail}" if detail and not cond else ""))

# ---- valeurs de référence recalculées indépendamment (sans passer par l'application)
raw = pd.read_csv(HERE / "data" / "penguins.csv")
ref = raw.drop_duplicates().dropna(subset=MES + ["species"])
n_ref = len(ref)
n_gentoo = int((ref.species == "Gentoo").sum())
mass_ref = ref.body_mass_g.mean()

def metric(at, label):
    for m in at.metric:
        if m.label == label:
            return m.value
    return None

def new_app():
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    return at

def goto(at, page):
    at.sidebar.radio[0].set_value(page).run()
    return at

# ---- 1. aucune page ne plante
at = new_app()
check("L'application démarre sans erreur", not at.exception, at.exception)
for p in PAGES:
    goto(at, p)
    check(f"Page « {p} » s'affiche sans erreur", not at.exception, [e.value[:80] for e in at.exception])

# ---- 2. chiffres de la page Overview
goto(at, "Overview")
check("Observations = 342 (attendu depuis le CSV)", metric(at, "Observations") == f"{n_ref:,}", metric(at, "Observations"))
check("Species = 3", metric(at, "Species") == "3", metric(at, "Species"))
check("Islands = 3", metric(at, "Islands") == "3", metric(at, "Islands"))
check("Masse moyenne affichée = masse recalculée",
      metric(at, "Mean body mass") == f"{mass_ref:,.0f} g", metric(at, "Mean body mass"))
check("Valeurs manquantes (source) = 19", metric(at, "Missing values (source)") == str(int(raw.isna().sum().sum())),
      metric(at, "Missing values (source)"))

# ---- 3. filtre : seulement Gentoo
at.multiselect(key="f_species").set_value(["Gentoo"]).run()
check("Filtre Gentoo : pas d'erreur", not at.exception, at.exception)
check(f"Filtre Gentoo : Observations = {n_gentoo}", metric(at, "Observations") == str(n_gentoo), metric(at, "Observations"))
check("Filtre Gentoo : Species = 1", metric(at, "Species") == "1", metric(at, "Species"))

# ---- 4. filtre vide : message d'avertissement, pas de plantage
at.multiselect(key="f_species").set_value([]).run()
check("Filtre vide : pas de plantage", not at.exception, at.exception)
check("Filtre vide : un avertissement est affiché", len(at.warning) > 0)

# ---- 5. bouton Reset
at.sidebar.button[0].click().run()
check("Reset : retour à 342 observations", metric(at, "Observations") == f"{n_ref:,}", metric(at, "Observations"))

# ---- 6. autres pages avec un filtre actif (aucune ne doit planter)
at.multiselect(key="f_species").set_value(["Adelie"]).run()
for p in PAGES:
    goto(at, p)
    check(f"Filtre Adelie + page « {p} » sans erreur", not at.exception, [e.value[:80] for e in at.exception])

# ---- 7. Prediction Lab : valeurs cohérentes
at = new_app()
goto(at, "Prediction Lab")
mae_test = metric(at, "Test MAE (model)")
mae_naive = metric(at, "Test MAE (naive mean)")
check("Prediction Lab : le modèle bat la prédiction naïve",
      mae_test is not None and mae_naive is not None and float(mae_test) < float(mae_naive), (mae_test, mae_naive))

print()
print(f"{sum(results)} / {len(results)} tests réussis")
sys.exit(0 if all(results) else 1)
