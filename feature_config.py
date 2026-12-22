"""Shared feature definitions, Chinese labels, and option mappings for Smart Health Risk Profiler."""

FEATURE_COLUMNS = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

HW3_CLUSTER_FEATURES = [
    "BMI",
    "GenHlth",
    "PhysHlth",
    "MentHlth",
    "Age",
    "Income",
    "HighBP",
    "HighChol",
    "PhysActivity",
    "DiffWalk",
    "Smoker",
]

FEATURE_LABELS_ZH = {
    "HighBP": "高血壓",
    "HighChol": "高膽固醇",
    "CholCheck": "近5年膽固醇檢查",
    "BMI": "身體質量指數 (BMI)",
    "Smoker": "吸菸習慣（累計>100支）",
    "Stroke": "曾有中風病史",
    "HeartDiseaseorAttack": "冠心病或心肌梗塞病史",
    "PhysActivity": "近30天規律運動",
    "Fruits": "每日攝取水果",
    "Veggies": "每日攝取蔬菜",
    "HvyAlcoholConsump": "重度飲酒",
    "AnyHealthcare": "擁有醫療保險",
    "NoDocbcCost": "曾因費用無法就醫",
    "GenHlth": "自評健康狀況（1佳~5差）",
    "MentHlth": "近30天心理不適天數",
    "PhysHlth": "近30天身體不適天數",
    "DiffWalk": "行動／爬樓梯困難",
    "Sex": "生理性別",
    "Age": "年齡區間",
    "Education": "教育程度",
    "Income": "家庭年收入級距",
}

AGE_OPTIONS = {
    1: "18–24 歲",
    2: "25–29 歲",
    3: "30–34 歲",
    4: "35–39 歲",
    5: "40–44 歲",
    6: "45–49 歲",
    7: "50–54 歲",
    8: "55–59 歲",
    9: "60–64 歲",
    10: "65–69 歲",
    11: "70–74 歲",
    12: "75–79 歲",
    13: "80 歲以上",
}

GENHLTH_OPTIONS = {
    1: "1 - 極佳（幾乎沒有健康困擾）",
    2: "2 - 很好",
    3: "3 - 良好／普通",
    4: "4 - 尚可／偏弱",
    5: "5 - 較差（經常感到不適）",
}

EDUCATION_OPTIONS = {
    1: "1 - 未就學或僅幼稚園",
    2: "2 - 國小",
    3: "3 - 國中／高中肄業",
    4: "4 - 高中／高職畢業",
    5: "5 - 大專／大學肄業",
    6: "6 - 大學畢業或以上",
}

# Mapped by Taiwan vs. US household income percentiles (PPP-adjusted, not raw FX)
INCOME_OPTIONS = {
    1: "未滿 40 萬元／年",
    2: "40 – 55 萬元／年",
    3: "55 – 70 萬元／年",
    4: "70 – 85 萬元／年",
    5: "85 – 105 萬元／年",
    6: "105 – 130 萬元／年（接近台灣中位數）",
    7: "130 – 170 萬元／年",
    8: "170 萬元以上／年",
}


def classify_taiwan_bmi(bmi: float) -> tuple[str, str]:
    """Classify BMI using Taiwan Health Promotion Administration (國健署) cutoffs."""
    if bmi < 18.5:
        return "體重過輕", "info"
    if bmi < 24.0:
        return "健康體位（正常）", "success"
    if bmi < 27.0:
        return "體位過重（國健署 ≥24 標準）", "warning"
    return "肥胖（國健署 ≥27 標準）", "error"


def classify_who_bmi(bmi: float) -> str:
    """Classify BMI using WHO / US CDC cutoffs for reference comparison."""
    if bmi < 18.5:
        return "過輕 (<18.5)"
    if bmi < 25.0:
        return "正常 (18.5–24.9)"
    if bmi < 30.0:
        return "過重 (25.0–29.9)"
    return "肥胖 (≥30.0)"
