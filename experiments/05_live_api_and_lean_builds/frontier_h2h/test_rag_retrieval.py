"""Offline tests for plain RAG's retrieval terms and its search ladder (arms.content_terms, arms.rag_retrieve).

    python3 -m unittest frontier_h2h.test_rag_retrieval -v

LANE4C_MANIFEST (stage0_lean_tasks_4c.jsonl) adds a check over every eval prompt when it is set.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from frontier_h2h.arms import content_terms, rag_retrieve

HIT = '[{"repo": "leanprover-community/mathlib4", "path": "Mathlib/Topology/Basic.lean"}]'
# Words that appear only in a prompt's header, attribution or license text, never in the declarations.
ARTIFACTS = {"arxiv", "papers", "expose", "creativecommons", "licensed", "copyright", "warranties", "omitted",
             "declarations"}


def _prompt(body: str) -> str:
    header = "File `arxiv/2607.23302/Papers/arxiv_2607_23302/Hausdorff.lean` (Lean 4, Mathlib):\n"
    return header + "```lean\n" + body + "\n```"


ATTRIBUTION = (
    "/-\n# Hausdorff measure and parabolic maps\n\n"
    "Original paper copyright (c) 2026 the author(s), licensed under CC BY 4.0\n"
    "(https://creativecommons.org/licenses/by/4.0/), provided without warranties.\n"
    "arXiv:2607.23302, https://arxiv.org/abs/2607.23302\n-/\n"
)
# A context window that starts inside the attribution, so its opening "/-" is cut off.
TRUNCATED_ATTRIBUTION = (
    "attices, lattices and posets with 0\",\n   arXiv:2610.35988, https://arxiv.org/abs/2610.35988. Original paper "
    "copyright (c) 2026 the\n   author(s), licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), "
    "provided\n   without warranties (see https://creativecommons.org/licenses/by/4.0/).\n-/\n"
)
FULL = _prompt(
    ATTRIBUTION
    + "\nimport Mathlib.Topology.Basic\npublic import Mathlib.MeasureTheory.Measure.Hausdorff\n\n"
    + "@[expose] public section\n\nnamespace Papers.arxiv_2607_23302\n\n"
    + "/-! ### Private helpers -/\n\n"
    + "private lemma rpow_one_third_mul_two_thirds {b : ℝ} (hb : 0 < b) : b = b := by\n  sorry\n\n"
    + "-- [earlier declarations omitted]\n\n"
    + "theorem hausdorffMeasure_toParabolic_eq_zero (x : ℝ) : x = x := by\n  sorry\n"
)
TRUNCATED = _prompt(
    TRUNCATED_ATTRIBUTION
    + "\n@[expose] public section\n\nnamespace Papers.arxiv_2610_35988\n\n"
    + "theorem pseudocomplemented_characterization_holds (x : ℝ) : x = x := by\n  sorry\n"
)


class ContentTermsTests(unittest.TestCase):
    def test_declaration_names_yield_their_topic_words(self):
        terms = content_terms(FULL)
        self.assertIn("hausdorff", terms)
        self.assertIn("measure", terms)
        self.assertIn("parabolic", terms)
        self.assertIn("rpow", terms)  # from a private lemma's name

    def test_header_attribution_imports_and_keywords_are_left_out(self):
        terms = set(content_terms(FULL))
        for word in ARTIFACTS | {"copyright", "provided", "public", "section", "namespace", "import", "mathlib",
                                 "private", "helpers", "lemma", "theorem", "sorry", "module"}:
            self.assertNotIn(word, terms)

    def test_a_window_that_opens_inside_the_attribution_drops_the_license(self):
        terms = set(content_terms(TRUNCATED))
        self.assertIn("pseudocomplemented", terms)
        self.assertIn("characterization", terms)
        for word in ("attices", "lattices", "posets", "creativecommons", "licensed", "warranties", "provided",
                     "copyright"):
            self.assertNotIn(word, terms)

    def test_nested_block_comments_and_line_comments_are_removed(self):
        terms = set(content_terms(_prompt("/- outer /- inner -/ outercomment -/ realterm_here := 1\n"
                                          "-- linecomment words\n")))
        self.assertIn("realterm", terms)
        self.assertIn("here", terms)
        for word in ("outer", "inner", "outercomment", "linecomment", "words"):
            self.assertNotIn(word, terms)

    def test_the_longest_term_comes_first_and_none_repeats(self):
        terms = content_terms(FULL)
        self.assertEqual(len(terms[0]), max(len(t) for t in terms))
        self.assertEqual(len(set(terms)), len(terms))

    def test_a_prompt_of_keywords_has_no_terms(self):
        self.assertEqual(content_terms(_prompt("theorem sorry : True := by\n  trivial\n")), [])


class FakeTools:
    """Stands in for EnvTools: a search hits only for a query it is given as known, and every call is recorded."""

    def __init__(self, known: dict[str, str]) -> None:
        self.known = known
        self.calls: list[tuple[str, int]] = []

    def call(self, tool: str, args: dict) -> str:
        self.calls.append((args["query"], args["limit"]))
        return self.known.get(args["query"], "[]")


class RetrievalLadderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.terms = content_terms(FULL)
        self.probes = min(12, len(self.terms))

    def test_with_nothing_indexed_there_are_no_hits_and_the_prompt_is_never_the_query(self):
        tools = FakeTools({})
        self.assertEqual(rag_retrieve(tools, FULL, 8), ("[]", None, self.probes))
        self.assertTrue(all(q in self.terms for q, _ in tools.calls))
        self.assertTrue(all(limit == 1 for _, limit in tools.calls))

    def test_two_indexed_terms_ladder_to_their_and_query(self):
        t0, t1 = self.terms[0], self.terms[1]
        tools = FakeTools({t0: HIT, t1: HIT, f"{t0} {t1}": HIT})
        hits, query, searches = rag_retrieve(tools, FULL, 8)
        self.assertEqual((hits, query, searches), (HIT, f"{t0} {t1}", self.probes + 1))
        self.assertEqual(tools.calls[-1], (f"{t0} {t1}", 8))

    def test_three_indexed_terms_fall_back_to_two_when_the_three_word_query_misses(self):
        t0, t1, t2 = self.terms[:3]
        tools = FakeTools({t0: HIT, t1: HIT, t2: HIT, f"{t0} {t1}": HIT})
        hits, query, searches = rag_retrieve(tools, FULL, 8)
        self.assertEqual((hits, query, searches), (HIT, f"{t0} {t1}", self.probes + 2))

    def test_a_single_indexed_term_is_searched_alone(self):
        t0 = self.terms[0]
        hits, query, searches = rag_retrieve(FakeTools({t0: HIT}), FULL, 8)
        self.assertEqual((hits, query, searches), (HIT, t0, self.probes + 1))

    def test_a_prompt_with_no_content_terms_searches_nothing(self):
        prompt = _prompt("theorem sorry : True := by\n  trivial\n")
        tools = FakeTools({})
        self.assertEqual(rag_retrieve(tools, prompt, 8), ("[]", None, 0))
        self.assertEqual(tools.calls, [])


@unittest.skipUnless(os.environ.get("LANE4C_MANIFEST"), "set LANE4C_MANIFEST to the real Stage 0 manifest")
class RealPromptTests(unittest.TestCase):
    def test_every_eval_prompt_has_terms_and_none_of_the_header_or_license_words(self):
        lines = Path(os.environ["LANE4C_MANIFEST"]).read_text(encoding="utf-8").splitlines()
        evals = [r for r in (json.loads(line) for line in lines if line.strip()) if r["split"] == "eval"]
        self.assertTrue(evals)
        for r in evals:
            terms = content_terms(r["prompt"])
            self.assertTrue(terms, r["task_id"])
            self.assertFalse(set(terms) & ARTIFACTS, r["task_id"])


if __name__ == "__main__":
    unittest.main()
