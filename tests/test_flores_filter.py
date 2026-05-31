from lm_eval.filters.extraction import FloresFirstLineFilter


def test_flores_first_line_filter_trims_prompt_continuations():
    filter_ = FloresFirstLineFilter()

    assert filter_.apply(
        [
            ["  translation\n\nEnglish: next example"],
            ["  translation\\n\\nEnglish: next example"],
            ["\n translation\n"],
            [""],
        ],
        docs=[{}, {}, {}, {}],
    ) == [["translation"], ["translation"], ["translation"], [""]]
