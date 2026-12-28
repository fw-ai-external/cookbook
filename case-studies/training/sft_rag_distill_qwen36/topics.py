"""Synthetic medical topics for the study, split by topic so no dev or test topic is ever trained on.

Each entry is (topic_id, English topic, Japanese topic). The documents, questions and prompts for a
topic are all generated from these strings, so swapping in your own domain starts here.
"""

TRAIN = [
    ("sepsis", "Early management of sepsis and septic shock: fluids, vasopressors and timing of antibiotics",
     "敗血症・敗血症性ショックの初期治療（輸液、血管収縮薬、抗菌薬投与のタイミング）"),
    ("htn_elderly", "Blood pressure targets and drug choice for hypertension in older adults",
     "高齢者高血圧の降圧目標と降圧薬の選択"),
    ("asthma_bio", "Biologic therapy for severe asthma (anti-IL-5, anti-IL-4 receptor and anti-TSLP antibodies)",
     "重症喘息に対する生物学的製剤（抗IL-5抗体、抗IL-4受容体抗体、抗TSLP抗体）"),
    ("copd_inhaled", "Escalating inhaled therapy in COPD (LAMA, LABA and ICS triple therapy)",
     "COPDの吸入療法のステップアップ（LAMA・LABA・ICSを含む3剤併用）"),
    ("hyperkalemia", "Acute and chronic management of hyperkalemia, including potassium binders",
     "高カリウム血症の急性期・慢性期管理（カリウム吸着薬を含む）"),
    ("lipid_nonstatin", "Lipid lowering beyond statins: ezetimibe, PCSK9 inhibitors and bempedoic acid",
     "スタチン以外の脂質低下療法（エゼチミブ、PCSK9阻害薬、ベムペド酸）"),
    ("gout_ult", "Urate-lowering therapy and flare prophylaxis in gout",
     "痛風の尿酸降下療法と発作予防"),
    ("subclin_hypothyroid", "Diagnosis and treatment of subclinical hypothyroidism",
     "潜在性甲状腺機能低下症の診断と治療"),
    ("pe_outpatient", "Outpatient management of acute pulmonary embolism and duration of anticoagulation",
     "急性肺塞栓症の外来管理と抗凝固療法の期間"),
    ("migraine_prev", "Preventive treatment of migraine, including CGRP-targeted drugs",
     "片頭痛の予防療法（CGRP関連薬を含む）"),
    ("depression_pc", "Choosing and switching antidepressants for major depression in primary care",
     "プライマリケアにおけるうつ病の抗うつ薬の選択と切り替え"),
    ("h_pylori", "Helicobacter pylori eradication regimens and antimicrobial resistance",
     "ヘリコバクター・ピロリ除菌療法のレジメンと薬剤耐性"),
    ("uti_women", "Uncomplicated urinary tract infection in women: antibiotic choice and duration",
     "女性の単純性尿路感染症の抗菌薬選択と治療期間"),
    ("dkd", "Kidney protection in type 2 diabetes with chronic kidney disease",
     "慢性腎臓病を合併した2型糖尿病の腎保護療法"),
    ("delirium", "Prevention and management of delirium in hospitalized older adults",
     "入院高齢者のせん妄の予防と管理"),
    ("periop_antithrombotic", "Perioperative management of anticoagulant and antiplatelet drugs",
     "抗凝固薬・抗血小板薬の周術期管理"),
    ("psoriasis", "Systemic and biologic therapy for moderate-to-severe plaque psoriasis",
     "中等症から重症の尋常性乾癬に対する全身療法と生物学的製剤"),
    ("ra_t2t", "Treat-to-target in rheumatoid arthritis and the place of JAK inhibitors",
     "関節リウマチの目標達成に向けた治療（Treat to Target）とJAK阻害薬の位置づけ"),
    ("iron_def", "Oral versus intravenous iron for iron-deficiency anemia",
     "鉄欠乏性貧血に対する経口鉄剤と静注鉄剤の使い分け"),
    ("smoking", "Pharmacotherapy for smoking cessation",
     "禁煙治療の薬物療法"),
    ("obesity_rx", "Anti-obesity medications in adults without diabetes",
     "糖尿病のない成人の肥満症に対する薬物療法"),
    ("hbv", "Antiviral therapy for chronic hepatitis B and prophylaxis of reactivation",
     "慢性B型肝炎の抗ウイルス療法と再活性化予防"),
    ("epilepsy_women", "Choosing antiseizure medication for women of childbearing potential",
     "妊娠可能年齢の女性における抗てんかん薬の選択"),
    ("aki_dosing", "Preventing acute kidney injury and adjusting drug doses when it occurs",
     "急性腎障害の予防と発症時の薬剤投与量の調整"),
]

DEV = [
    ("dka", "Management of diabetic ketoacidosis in adults",
     "成人の糖尿病性ケトアシドーシスの治療"),
    ("cellulitis", "Antibiotic treatment of cellulitis and when to suspect resistant organisms",
     "蜂窩織炎の抗菌薬治療と耐性菌を疑うべき状況"),
    ("insomnia_elderly", "Treating insomnia in older adults and tapering benzodiazepines",
     "高齢者の不眠症治療とベンゾジアゼピン系薬の減量"),
    ("stroke_secondary", "Antiplatelet therapy for secondary prevention after ischemic stroke",
     "虚血性脳卒中後の二次予防における抗血小板療法"),
]

TEST = [
    ("cdi", "Treatment of Clostridioides difficile infection, including recurrence",
     "クロストリディオイデス・ディフィシル感染症の治療（再発例を含む）"),
    ("cancer_pain", "Starting and converting opioids for cancer pain",
     "がん疼痛に対するオピオイドの導入と換算"),
]

ALL = TRAIN + DEV + TEST
SPLIT = {t[0]: "train" for t in TRAIN} | {t[0]: "dev" for t in DEV} | {t[0]: "test" for t in TEST}

EN_KINDS = [
    "a clinical practice guideline excerpt (recommendations with grades, rationale, practical notes)",
    "a summary of 2-3 key randomized trials and meta-analyses (populations, endpoints, hazard ratios, "
    "absolute risks, adverse events)",
    "a drug information summary (indications, dosing, renal and hepatic adjustment, contraindications, "
    "interactions, monitoring, patient counselling)",
    "a practical review for hospital clinicians (case-based scenarios, decision points, common pitfalls, "
    "special populations such as older adults, pregnancy and renal impairment)",
]
JA_KINDS = [
    "診療ガイドラインの抜粋（推奨とエビデンスレベル、根拠、実践上の注意）",
    "医薬品情報の要点（適応、用法用量、腎機能・肝機能に応じた調整、禁忌、相互作用、モニタリング、患者指導）",
]
N_DOCS = {"en": len(EN_KINDS), "ja": len(JA_KINDS)}

# Questions generated per topic and source-document language. Training topics get more, so the
# training set has several hundred prompts; dev gets 60 items over 4 topics and test 20 over 2.
QUESTIONS = {
    "train": {"en": 30, "ja": 6},
    "dev": {"en": 12, "ja": 3},
    "test": {"en": 8, "ja": 2},
}
