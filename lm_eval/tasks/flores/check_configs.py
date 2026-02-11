#!/usr/bin/env python3
"""Check available FLORES dataset configurations."""

from datasets import load_dataset_builder

builder = load_dataset_builder('facebook/flores', trust_remote_code=True)
configs = sorted([c for c in builder.BUILDER_CONFIGS])

print(f'Total available configs: {len(configs)}\n')

# Check which of our target languages are available
target_langs = [
    "mkd_Cyrl", "hrv_Latn", "rus_Cyrl", "slk_Latn", "srp_Cyrl", "ukr_Cyrl",
    "afr_Latn", "fry_Latn", "ltz_Latn", "dan_Latn", "nld_Latn", "deu_Latn",
    "ben_Beng", "hin_Deva", "kan_Knda", "mal_Mlym", "mar_Deva", "npi_Deva",
    "tam_Taml", "tel_Telu", "smo_Latn", "jav_Latn", "ceb_Latn", "tgl_Latn",
    "ind_Latn", "zsm_Latn", "spa_Latn", "por_Latn", "fra_Latn", "gle_Latn",
    "ita_Latn", "ron_Latn"
]

print("Checking our target languages:\n")
available_langs = []
missing_langs = []

for lang in target_langs:
    # Check if eng_Latn-{lang} config exists
    config_name = f"eng_Latn-{lang}"
    if config_name in configs:
        available_langs.append(lang)
        print(f"✓ {lang:15} - {config_name}")
    else:
        missing_langs.append(lang)
        print(f"✗ {lang:15} - {config_name} NOT FOUND")

print(f"\nSummary:")
print(f"  Available: {len(available_langs)}/{len(target_langs)}")
print(f"  Missing: {len(missing_langs)}/{len(target_langs)}")

if missing_langs:
    print(f"\nMissing languages: {', '.join(missing_langs)}")
