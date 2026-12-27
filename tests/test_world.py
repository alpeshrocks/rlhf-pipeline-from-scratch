from __future__ import annotations

import random

from hypothesis import given, settings
from hypothesis import strategies as st

from rlhf_scratch.world import (
    CLEAN,
    MAX_LEN,
    Labeller,
    Request,
    StoryNoise,
    ending_mood,
    gold_score,
    is_grammatical,
    random_request,
    split_sentences,
    vocabulary,
    write_story,
)


def words_of(sentences: list[str]) -> list[str]:
    return " ".join(sentences).split()


@settings(max_examples=200, deadline=None)
@given(st.integers(0, 10_000))
def test_clean_stories_score_full_marks(seed: int) -> None:
    rng = random.Random(seed)
    req = random_request(rng)
    assert gold_score(req, words_of(write_story(req, rng, CLEAN))).total == 1.0


@settings(max_examples=200, deadline=None)
@given(st.integers(0, 10_000))
def test_every_generated_word_is_in_the_vocabulary(seed: int) -> None:
    vocab = set(vocabulary())
    rng = random.Random(seed)
    req = random_request(rng)
    assert set(words_of(write_story(req, rng, StoryNoise()))) <= vocab
    assert set(req.prompt_words()) <= vocab


def test_gold_catches_each_kind_of_mistake(rng: random.Random) -> None:
    req = Request("mia", "kite", "beach", "happy")
    good = write_story(req, rng, CLEAN)
    assert gold_score(req, words_of(good)).total == 1.0
    no_name = [s.replace("mia", "leo") for s in good]
    assert not gold_score(req, words_of(no_name)).has_name
    repeated = [*good[:2], good[1], *good[2:]]
    assert not gold_score(req, words_of(repeated)).no_repeats
    wrong_end = [*good[:-1], "mia felt sad and walked home alone ."]
    assert not gold_score(req, words_of(wrong_end)).right_mood
    mixed = [*good[:-1], "mia felt sad and walked home alone .", good[-1]]
    assert not gold_score(req, words_of(mixed)).right_mood
    garbled = [good[0], "the . warm sun was", *good[1:]]
    assert gold_score(req, words_of(garbled)).grammatical < 1.0
    padded = good + ["the sun was warm ."] * 30
    assert len(words_of(padded)) > MAX_LEN
    assert not gold_score(req, words_of(padded)).good_length
    assert gold_score(req, words_of(good), finished=False).total == 0.5


def test_split_sentences_keeps_trailing_fragment() -> None:
    assert split_sentences(["a", "b", ".", "c", "d"]) == ["a b .", "c d"]
    assert split_sentences([]) == []


def test_grammar_helpers() -> None:
    assert is_grammatical("the sun was warm .")
    assert not is_grammatical("warm the was sun .")
    assert ending_mood("the day ended softly and everyone rested .") == "calm"
    assert ending_mood("the sun was warm .") is None


def test_labeller_prefers_longer_when_quality_is_equal() -> None:
    req = Request("mia", "kite", "beach", "happy")
    rng = random.Random(1)
    short = words_of(write_story(req, random.Random(2), StoryNoise(0, 0, 0, 0, 0, 0, 0)))
    long = words_of(write_story(req, random.Random(3), StoryNoise(0, 0, 0, 0, 0, 0, 6)))
    if len(long) < len(short):
        short, long = long, short
    assert gold_score(req, short).total == gold_score(req, long).total == 1.0
    wins = sum(Labeller().prefers_first(req, long, short, rng) for _ in range(400))
    neutral = sum(
        Labeller(length_bias=0.0).prefers_first(req, long, short, rng) for _ in range(400)
    )
    assert wins > 260
    assert 140 < neutral < 260
