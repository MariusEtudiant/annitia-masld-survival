from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT  = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

TRAIN_CSV      = DATA / "train.csv"
TEST_CSV       = DATA / "test.csv"
SAMPLE_SUB_CSV = DATA / "hello_world_submission.csv"

ID_COLS       = ["patient_id_anon", "trustii_id"]
TARGET_COLS   = [
    "evenements_hepatiques_majeurs",
    "evenements_hepatiques_age_occur",
    "death",
    "death_age_occur",
]

STATIC_COLS = [
    "gender", "T2DM", "Hypertension", "Dyslipidaemia",
    "bariatric_surgery", "bariatric_surgery_age",
]

BIOMARKER_PREFIXES = [
    "BMI",
    "alt", "ast", "bilirubin",
    "chol", "ggt", "gluc_fast",
    "plt", "triglyc",
    "aixp_aix_result_BM_3",
    "fibrotest_BM_2",
    "fibs_stiffness_med_BM_1",
]

CLINICAL_THRESHOLDS = {
    "fib4": 2.67,
    "apri": 1.0,
    "fibs_stiffness_med_BM_1": 12.0,
    "fibrotest_BM_2": 0.58,
    "aixp_aix_result_BM_3": 10.0,
    "alt": 40.0, "ast": 40.0, "ggt": 55.0,
    "gluc_fast": 7.0,
    "BMI": 30.0,
    "nfs": 0.676,
    "ggt_plt": 0.5,
}

SEED = 42
N_SPLITS = 5

W_HEPATIC = 0.7
W_DEATH   = 0.3
