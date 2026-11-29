from itertools import combinations
from random import Random
import unittest

from research.flexible_scheduling.evidence_dependencies import (
    held_support, local_cut_bundles, nonanticipative, terminal_rewrite,
)
from research.flexible_scheduling.event_workflow import Query


class EvidenceDependenciesTest(unittest.TestCase):
    def test_shared_material_and_alternatives_must_cover_all_worlds(self):
        worlds = ((({"id"}, {"both"}), ({"temp"}, {"both"})), (({"temp"}, {"both"}),))
        self.assertEqual(local_cut_bundles(worlds, held=(), outside=(), local={"id", "temp", "both"}),
                         {frozenset({"both"}), frozenset({"id", "temp"})})
        self.assertEqual(local_cut_bundles(worlds, held={"id"}, outside=(), local={"temp", "both"}),
                         {frozenset({"both"}), frozenset({"temp"})})
        self.assertEqual(local_cut_bundles(worlds, held={"id"}, outside={"temp"}, local={"both"}),
                         {frozenset()})

    def test_empty_obligation_and_impossible_support_are_distinct(self):
        self.assertEqual(local_cut_bundles([[]], held=(), outside=(), local=()), {frozenset()})
        self.assertEqual(local_cut_bundles([[[]]], held=(), outside=(), local=()), set())
        self.assertEqual(local_cut_bundles([], held=(), outside=(), local=()), set())

    def test_independent_subset_enumeration(self):
        rng = Random(261129)
        materials = tuple("abcdef")
        for _ in range(200):
            worlds = tuple(tuple(tuple(set(rng.sample(materials, rng.randrange(4)))
                                       for _ in range(rng.randrange(4))) for _ in range(rng.randrange(4)))
                           for _ in range(rng.randrange(1, 4)))
            held = set(rng.sample(materials, 2))
            outside = set(rng.sample(sorted(set(materials) - held), 1))
            local = tuple(sorted(set(materials) - held - outside))
            brute = []
            for n in range(len(local) + 1):
                for result in map(frozenset, combinations(local, n)):
                    pool = result | held | outside
                    if all(all(any(support <= pool for support in elem) for elem in w) for w in worlds):
                        if not any(other <= result for other in brute):
                            brute.append(result)
            self.assertEqual(local_cut_bundles(worlds, held=held, outside=outside, local=local), set(brute))

    def test_worlds_can_only_diverge_after_a_real_observed_event(self):
        self.assertFalse(nonanticipative([[("pending", "left")], [("pending", "right")]]))
        self.assertTrue(nonanticipative([[("pending", "wait"), ("true", "left")],
                                         [("pending", "wait"), ("false", "right")],
                                         [("pending", "wait"), ("unknown", "retry")]]))

    def test_early_departure_rejects_missing_material_of_unsettled_branch(self):
        queries = (Query("gate", (0,)), Query("conditioned", (2,), (((0, True),),)))
        self.assertFalse(held_support(queries, {}, {"front": 0, "side": 1}))
        self.assertEqual(held_support(queries, {}, {"front": 0, "right": 2}), {frozenset({"front", "right"})})
        self.assertEqual(held_support(queries, {0: False}, {}), {frozenset()})

    def test_other_branch_requires_actual_held_material_before_positioning(self):
        queries = (Query("gate", (0,)), Query("conditioned", (1,), (((0, True),),)))
        self.assertIsNone(terminal_rewrite(queries, {}, {0: "front"},
                                           {"front": 0}, {"front": "a"}))
        candidate = terminal_rewrite(queries, {}, {0: "front"},
                                     {"front": 0, "side": 1}, {"front": "a", "side": "b"})
        self.assertEqual((candidate.complete_branches, candidate.possible_branches), (1, 2))
        self.assertEqual(candidate.image_hashes, (("front", "a"), ("side", "b")))

    def test_terminal_rewrite_needs_frozen_source_and_closes_every_boolean_branch(self):
        queries = (Query("crack", (0,)), Query("plate", (1,), (((0, True),),)),
                   Query("label", (1,)))
        sites = {"front": 0, "side": 1}
        identity = {"front": "a", "side": "b"}
        self.assertIsNone(terminal_rewrite(queries, {}, {0: "front", 1: "side"}, sites, identity))
        self.assertEqual(terminal_rewrite(queries, {}, {0: "front", 2: "side"}, sites, identity)
                         .complete_branches, 2)
        self.assertIsNone(terminal_rewrite(queries, {0: True}, {1: "side", 2: "side"}, sites, {}))
        self.assertIsNone(terminal_rewrite(queries, {0: True}, {1: "front", 2: "side"}, sites, identity))
        candidate = terminal_rewrite(queries, {0: True}, {1: "side", 2: "side"}, sites, identity)
        self.assertEqual(candidate.complete_branches, 4)
        self.assertEqual(candidate.image_hashes, (("side", "b"),))
