import pandas as pd
import numpy as np
import os
import glob

#  CONSTANTES

DATA_FOLDER  = "data/"
PERSONS_FILE = "BMW-fkaStudy_GroundTruthSample.xlsx"

#CAPTEURS_PERC = [f"C{i}_perc"   for i in range(1, 11)]
CAPTEURS_OFF  = [f"C{i}_offset" for i in range(1, 11)]

COLS_KEEP = (
    ["ID", "occupant_position", "timestamp"]
    + CAPTEURS_OFF
   # + CAPTEURS_PERC
    + ["target_class"]
)

POSITIONS_KEEP = [
    '1. Nominal position without Jacket',
    '2. Nominal position with Jacket',
    '3. Child Forward/Reward facing',
    '10. Leaning Forward Distance 10',
    '11. Leaning Forward Distance 40',
    '12. Legs crossed while sitting',
    '13. Legs on dashboard with blanket',
    '14. Legs left on dashboard',
    '15. Legs center on dashboard',
    '16. Legs right on Dashboard',
    '17. Relax position - Good Posture',
    '18. Relax position - Upright posture',
]

#  LOGIQUE OCS COMPLÈTE (Grey Zones + hors tableau)

OCS_ZONES = [
    {"zone_id": 0,"w_min": 21.1, "w_max": 25.7, "h_min": 114.3, "h_max": 124.5, "candidates": [6]},
    {"zone_id": 1,"w_min": 26.0, "w_max": 38.0, "h_min": 114.0, "h_max": 128.0, "candidates": [6]},
    {"zone_id": 2,"w_min": 38.0, "w_max": 43.0, "h_min": 114.0, "h_max": 138.0, "candidates": [6,5]},
    {"zone_id": 3,"w_min": 43.0, "w_max": 46.0, "h_min": 136.0, "h_max": 139.0, "candidates": [5]},
    {"zone_id": 5.0,"w_min": 46.8, "w_max": 51.3, "h_min": 139.7, "h_max": 160.0, "candidates": [5]},
    {"zone_id": 4,"w_min": 51.3, "w_max": 60.0, "h_min": 160.0, "h_max": 172.0, "candidates": [5]},
    {"zone_id": 5,"w_min": 60.0, "w_max": 70.0, "h_min": 160.0, "h_max": 172.0, "candidates": [5, 50]},
    {"zone_id": 6,"w_min": 70.0, "w_max": 76.3, "h_min": 160.0, "h_max": 172.0, "candidates": [50]},
    {"zone_id": 50,"w_min": 76.3, "w_max": 80.8, "h_min": 172.0, "h_max": 182.0, "candidates": [50]},
    {"zone_id": 7,"w_min": 80.8, "w_max": 87.0, "h_min": 182.0, "h_max": 187.0, "candidates": [50]},
    {"zone_id": 8,"w_min": 87.0, "w_max": 93.0, "h_min": 182.0, "h_max": 187.0, "candidates": [50, 95]},
    {"zone_id": 9,"w_min": 93.0, "w_max": 99.0, "h_min": 182.0, "h_max": 187.0, "candidates": [95]},
    {"zone_id": 95,"w_min": 99.0, "w_max": 130.0, "h_min": 187.0, "h_max": 240.0, "candidates": [95]},
]

CLASS_CENTERS = {
    6:  {"w": 23.4,  "h": 119.4},
    5:  {"w": 49.1,  "h": 149.9},
    50: {"w": 78.6,  "h": 177.0},
    95: {"w": 101.3, "h": 190.0},
}

W_MIN, W_MAX = 21.1, 115.0
H_MIN, H_MAX = 114.0, 220.0


def _norm(v, vmin, vmax):
    return (v - vmin) / (vmax - vmin)


def _best_candidate(weight, height, candidates):
    """Distance euclidéenne normalisée vers chaque centre de classe candidate."""
    wn = _norm(weight, W_MIN, W_MAX)
    hn = _norm(height, H_MIN, H_MAX)
    best, best_dist = None, float("inf")
    for cls in candidates:
        c = CLASS_CENTERS[cls]
        d = np.sqrt(
            0.7 * (_norm(c["w"], W_MIN, W_MAX) - wn) ** 2 +
            0.3 * (_norm(c["h"], H_MIN, H_MAX) - hn) ** 2
        )
        if d < best_dist:
            best_dist, best = d, cls
    return best


def _ocs_source(zone, candidates):
    """Retourne le label de source pour la colonne ocs_source."""
    if zone is None:
        return "hors_tableau"
    if len(candidates) == 1:
        return f"Grey_zone_{zone['zone_id']}"
    return f"Grey_zone_{zone['zone_id']}"

"""
# Classifier un occupant 
def classify_occupant(row):
    h = row.get("Height") or row.get("height")
    w = row.get("Weight") or row.get("weight")

    if pd.isna(h) or pd.isna(w):
        return -1

    # CLASS 1 — ENFANTS
    if h < 130 and w < 38:
        return 6

    # CLASS 4 — LOURD (priorité absolue)
    if w >= 90:
        return 95

    # CLASS 2 — PETIT / LEGER
    if h < 160:
        if w < 60:
            return 5
        else:
            return 50   # petit mais lourd → moyen

    # CLASS 3 — ADULTE MOYEN
    if 160 <= h < 180:
        if w < 60:
            return 5    # mince → class 2
        elif w <= 85:
            return 50   # normal
        else:
            return 95   # lourd

    # GRANDS (h >= 180)
    if h >= 180:
        if w < 70:
            return 50   # grand mais mince
        elif w < 90:
            return 50   # normal
        else:
            return 95   # lourd

    # FALLBACK (sécurité)
    return -1
"""
"""

def classify_occupant(row):
    h = row.get("Height") or row.get("height")
    w = row.get("Weight") or row.get("weight")

    hip      = row.get("hip_width")          or row.get("Hip width")
    shoulder = row.get("shoulder_width_ext") or row.get("Shoulder width - external")
    ub_sit   = row.get("upper_body_sitting") or row.get("Upper body length - sitting")

    if pd.isna(h) or pd.isna(w):
        return -1

    # 🔴 filtre valeurs aberrantes
    if h < 50 or h > 250 or w < 10 or w > 300:
        return -1

    # ── Classe 6 — Enfant (corrigé) ─────────────────────────
    if w < 38 :
        return 6

    # ── Classe 95 — lourd (priorité poids) ─────────────────
    if w >= 93:
        return 95

    # ── Classe 5 — léger (corrigé avec taille) ─────────────
    if   38<= w < 60 and h < 172:
        return 5

    # ── Classe 50 — zone claire ────────────────────────────
    if 70 <= w < 87:
        return 50

    # ── ZONE GRISE 60–70 ───────────────────────────────────
    if 60 <= w < 70:

        # morpho disponible
        if not pd.isna(hip) and not pd.isna(shoulder):

            morpho_score = 0
            if hip > 43: morpho_score += 1
            if shoulder > 44: morpho_score += 1
            if not pd.isna(ub_sit) and ub_sit > 59:
                morpho_score += 1

            return 50 if morpho_score >= 2 else 5

        # fallback sans morpho
        else:
            if h < 165:
                return 5
            return 50

    # ── Zone 85–100 ────────────────────────────────────────
    if 87 <= w < 93:
        return 95 if h >= 182 else 50

    # ── fallback
    return -1
    """
def classify_occupant(row) -> dict:

    h = row.get("Height") or row.get("height")
    w = row.get("Weight") or row.get("weight")

    # Valeurs manquantes ou aberrantes
    if pd.isna(h) or pd.isna(w) or h < 50 or h > 250 or w < 10 or w > 300:
        return {"human_class": -1, "ocs_source": "invalide"}

    # Recherche dans le tableau OCS
    matched_zone = None
    for zone in OCS_ZONES:
        if zone["w_min"] <= w <= zone["w_max"] and zone["h_min"] <= h <= zone["h_max"]:
            matched_zone = zone
            break

    if matched_zone is not None:
        candidates = matched_zone["candidates"]
        cls = _best_candidate(w, h, candidates)
        return {"human_class": cls, "ocs_source": _ocs_source(matched_zone, candidates)}

    # Hors tableau → approximation vers la classe la plus proche
    cls = _best_candidate(w, h, list(CLASS_CENTERS.keys()))
    return {"human_class": cls, "ocs_source": "hors_tableau"}


#  NETTOYAGE CAPTEURS

def clean_sensor_df(df: pd.DataFrame) -> pd.DataFrame:
    cols_present = [c for c in COLS_KEEP if c in df.columns]
    df = df[cols_present].copy()
    if "human_class" in df.columns:
        df = df.drop(columns=["human_class"])
    return df


#  EXTRACTION ID

def extract_person_id(filepath: str) -> str | None:
    filename = os.path.basename(filepath)
    parts = os.path.splitext(filename)[0].split("_")
    if len(parts) < 2 or parts[0] != "test":
        return None
    return parts[1]


#  CHARGEMENT FICHIER PERSONNES

def load_persons(persons_file: str) -> pd.DataFrame:
    df = pd.read_excel(persons_file, header=1
    )
    df.columns = df.columns.str.replace("\n", " ").str.strip()
    df = df.rename(columns={"Participant ID": "ID"})

    MORPHO_RENAME = {
        "Height"                       : "Height",
        "Weight"                       : "Weight",
     
    }

    df = df.rename(columns={k: v for k, v in MORPHO_RENAME.items() if k in df.columns})

    NUMERIC_COLS = ["Height", "Weight"] + [
        v for v in MORPHO_RENAME.values() if v not in ["ID"] and v in df.columns
    ]
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", ".").str.replace("-", ""),
                errors="coerce"
            )

    # ── Classification OCS complète ──
    results = df.apply(classify_occupant, axis=1)
    df["human_class"] = results.apply(lambda x: x["human_class"])
    df["ocs_source"]  = results.apply(lambda x: x["ocs_source"])

    # ── Affichage tableau de vérification ──
    class_labels = {
        6: " (6YO)", 5: "(5th pct)",
        50: "(50th pct)", 95: " (95th pct)",
        -1: "Non classifié"
    }
    display_df = df[["ID", "Height", "Weight", "human_class", "ocs_source"]].copy()
    display_df["Categorie"] = display_df["human_class"].map(class_labels)
    print("\n" + "=" * 80)
    print("TABLEAU DES INDIVIDUS — Classification OCS")
    print("=" * 80)
    print(display_df.rename(columns={
        "Height": "Height (cm)", "Weight": "Weight (kg)",
        "human_class": "Code classe", "ocs_source": "Source"
    }).to_string(index=False))
    print("=" * 80)

    print(f"\nDistribution human_class :")
    print(df["human_class"].value_counts().sort_index())
    print(f"\nDistribution ocs_source :")
    print(df["ocs_source"].value_counts())

    # ── Colonnes à retourner : ID + human_class + ocs_source + morpho ──
    morpho_cols = [v for v in MORPHO_RENAME.values()
                   if v in df.columns and v not in ["Height", "Weight"]]
    cols_to_return = ["ID", "Height", "Weight", "human_class", "ocs_source"] + morpho_cols
    cols_to_return = [c for c in cols_to_return if c in df.columns]


    return df[cols_to_return]


#  CHARGEMENT FICHIERS CAPTEURS

def load_sensor_files(data_folder: str) -> pd.DataFrame:
    fichiers = glob.glob(os.path.join(data_folder, "test_*.csv"))
    print(f"Fichiers trouvés : {len(fichiers)}")

    all_dfs = []
    for filepath in fichiers:
        person_id = extract_person_id(filepath)
        if person_id is None:
            continue
        df = pd.read_csv(filepath, sep=";")
        if df.empty:
            continue
        df["ID"] = person_id
        df = clean_sensor_df(df)
        all_dfs.append(df)

    if not all_dfs:
        raise ValueError("Aucun fichier capteur valide trouvé.")

    df_sensors = pd.concat(all_dfs, ignore_index=True)
    print(f"Capteurs chargés : {df_sensors.shape[0]} lignes | {df_sensors['ID'].nunique()} personnes\n")
    return df_sensors


#  MERGE CAPTEURS + PERSONNES

def merge_sensors_persons(df_sensors: pd.DataFrame,
                          df_persons: pd.DataFrame) -> pd.DataFrame:
    
    # ── normalisation IDs ─────────────────────────────
    df_sensors["ID"] = df_sensors["ID"].astype(str).str.strip().str.lower()
    df_persons["ID"] = df_persons["ID"].astype(str).str.strip().str.lower()
 

    # ── sécurité colonnes physiques ───────────────────
    required_cols = ["Height", "Weight"]
    for col in required_cols:
        if col not in df_persons.columns:
            df_persons[col] = np.nan   # ou 0 si tu préfères

    # ── merge principal ───────────────────────────────
    df = df_sensors.merge(df_persons, on="ID", how="inner")

    # ── contrôle IDs ──────────────────────────────────
    sensor_ids = set(df_sensors["ID"].unique())
    person_ids = set(df_persons["ID"].unique())
    missing    = sensor_ids - person_ids

    print(f"IDs communs : {len(sensor_ids & person_ids)}")

    if missing:
        print(f"  {len(missing)} IDs ignorés : {sorted(list(missing))}")

    # ── distributions ─────────────────────────────────
    if "human_class" in df.columns:
        print(f"\nDistribution finale :\n{df['human_class'].value_counts().sort_index()}")

    if "ocs_source" in df.columns:
        print(f"\nDistribution ocs_source dans le dataset final :")
        print(df["ocs_source"].value_counts())

    # ── vérification finale des features physiques ────
    print("\nCheck height/Weight :")
    print(df[["Height", "Weight"]].describe())

    return df

#  PIPELINE PRINCIPAL

def build_dataset(data_folder=DATA_FOLDER, persons_file=PERSONS_FILE) -> pd.DataFrame:
    df_sensors = load_sensor_files(data_folder)
    df_persons = load_persons(persons_file)
    df_final   = merge_sensors_persons(df_sensors, df_persons)

    # Filtrage des positions
    position_counts = df_final.groupby("occupant_position")["ID"].nunique()
    print("\nNombre de personnes par position (avant filtrage):")
    for pos, count in position_counts.items():
        print(f"  {pos}: {count} personnes")

    df_final = df_final[df_final["occupant_position"].isin(POSITIONS_KEEP)]

    print(f"\nPositions gardées : {len(POSITIONS_KEEP)}")
    print(f"Shape final après filtrage : {df_final.shape}")
    print(f"Colonnes : {df_final.columns.tolist()}")
    return df_final


#  LANCEMENT
import pandas as pd

# ── DIAGNOSTIC ──
df_test = pd.read_excel("BMW-fkaStudy_GroundTruthSample.xlsx", header=None)
print("=== 5 premières lignes brutes ===")
print(df_test.head(5).to_string())
print("\n=== Colonnes avec header=0 ===")
print(pd.read_excel("BMW-fkaStudy_GroundTruthSample.xlsx", header=1).columns.tolist())
print("\n=== Colonnes avec header=1 ===")
print(pd.read_excel("BMW-fkaStudy_GroundTruthSample.xlsx", header=1).columns.tolist())
df_final = build_dataset()
df_final = df_final[df_final["human_class"] != -1]
sensor_cols = [f"C{i}_offset" for i in range(1, 11)]
print(f"\nDistribution human_class :\n{df_final['human_class'].value_counts().sort_index()}\n")
print(df_final.groupby("human_class")[["ID"]].nunique())
print(df_final.columns)


# Sauvegarde finale
df_final.to_csv("df_final.csv", index=False, sep=";")
print(f"Dataset final : {df_final.shape}")