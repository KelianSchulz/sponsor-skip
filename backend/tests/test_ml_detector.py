import ml_detector


def make_snippets(texts):
    snippets = []
    for index in range(len(texts)):
        snippets.append({"text": texts[index], "start": index * 2.0, "duration": 2.0})
    return snippets


def test_middle_snippet_gets_two_neighbours_on_each_side():
    snippets = make_snippets(["a", "b", "c", "d", "e"])

    texts = ml_detector.build_snippet_texts(snippets)

    assert texts[2] == "a b c d e"


def test_window_is_cut_at_the_start_and_end_of_the_video():
    snippets = make_snippets(["a", "b", "c", "d", "e"])

    texts = ml_detector.build_snippet_texts(snippets)

    assert texts[0] == "a b c"
    assert texts[4] == "c d e"


def test_one_text_per_snippet():
    snippets = make_snippets(["a", "b"])

    assert len(ml_detector.build_snippet_texts(snippets)) == 2
