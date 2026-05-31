# X-ELM FLORES Task Notes

This checkout carries the FLORES task behavior used by the X-ELM experiments.
Keep these changes in the `lm-evaluation-harness` fork so new evaluations use
the paper scoring rule directly.

## Task coverage

The `flores_en_xx` and `flores_xx_en` groups include English-centric translation
pairs for held-in training languages and held-out related languages. Individual
pair configs live under `en-xx/` and `xx-en/`. They are generated from the
canonical language map and prompt template in `gen_utils.py`:

```bash
python lm_eval/tasks/flores/gen_utils.py --overwrite
```

The project uses `glg_Latn` for Galician. Some MADLAD training languages are not
available in FLORES and therefore do not have pair configs.

## Generation and scoring

`flores_common.yaml` intentionally sets:

```yaml
generation_kwargs:
  until: []
  do_sample: false
  max_gen_toks: 512
filter_list:
  - name: none
    filter:
      - function: flores_first_line
      - function: take_first
```

Relaxing `until` avoids dropping translations from generations that begin with
a newline. The `flores_first_line` filter then applies the paper truncation
rule before BLEU and ChrF aggregation:

1. Remove leading whitespace.
2. Cut at the first real newline or literal `\n`, whichever occurs first.
3. Remove trailing whitespace.

Raw generations remain available in `--log_samples` output. This matters for
auditing old runs and checking whether prompt continuation affected scoring.

The filter is registered in `lm_eval/filters/extraction.py`. Its focused test is
`tests/test_flores_filter.py`.

## Verify

```bash
pytest tests/test_flores_filter.py
```
