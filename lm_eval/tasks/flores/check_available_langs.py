from datasets import load_dataset_builder

# Our target languages
LANGS = {
    "mkd_Cyrl": "Macedonian",
    "hrv_Latn": "Croatian",
    "rus_Cyrl": "Russian",
    "slk_Latn": "Slovak",
    "srp_Cyrl": "Serbian",
    "ukr_Cyrl": "Ukrainian",
    "afr_Latn": "Afrikaans",
    "fry_Latn": "Frisian",
    "ltz_Latn": "Luxembourgish",
    "dan_Latn": "Danish",
    "nld_Latn": "Dutch",
    "deu_Latn": "German",
    "ben_Beng": "Bengali",
    "hin_Deva": "Hindi",
    "kan_Knda": "Kannada",
    "mal_Mlym": "Malayalam",
    "mar_Deva": "Marathi",
    "npi_Deva": "Nepali",
    "tam_Taml": "Tamil",
    "tel_Telu": "Telugu",
    "smo_Latn": "Samoan",
    "jav_Latn": "Javanese",
    "ceb_Latn": "Cebuano",
    "tgl_Latn": "Tagalog",
    "ind_Latn": "Indonesian",
    "zsm_Latn": "Malay",
    "spa_Latn": "Spanish",
    "por_Latn": "Portuguese",
    "fra_Latn": "French",
    "gle_Latn": "Irish",
    "ita_Latn": "Italian",
    "ron_Latn": "Romanian",
}

try:
    builder = load_dataset_builder('facebook/flores')
    all_configs = set(builder.builder_configs.keys())
    
    available = []
    missing = []
    
    for code, name in sorted(LANGS.items()):
        # Check both directions
        en_to_xx = f"eng_Latn-{code}"
        xx_to_en = f"{code}-eng_Latn"
        
        if en_to_xx in all_configs and xx_to_en in all_configs:
            available.append((code, name))
        else:
            missing.append((code, name, en_to_xx in all_configs, xx_to_en in all_configs))
    
    print(f"Available languages ({len(available)}):")
    for code, name in available:
        print(f"  ✓ {code:12} {name}")
    
    if missing:
        print(f"\nMissing languages ({len(missing)}):")
        for code, name, has_en_xx, has_xx_en in missing:
            print(f"  ✗ {code:12} {name:15} (en→xx: {has_en_xx}, xx→en: {has_xx_en})")
    
    print(f"\nSummary: {len(available)}/32 languages available")
    
except Exception as e:
    print(f"Error: {e}")
