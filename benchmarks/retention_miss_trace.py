"""Trace retention, candidate selection, and first-place results on the four approved histories."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

import numpy as np

import automatic_retention as automatic
import retention_independent_smoke as smoke
from dormant_recall import CachedEncoder, DormantPrototype
from exact_repeat_retention import EXACT_MODE, ExactRepeatPriority, frozen_hashes
from mnemoai.configuration import ConfigurableMemory, stable_config
from mnemoai.embeddings import MODEL_REVISION
from mnemoai.stage_a_correction import _bm25_counts, _prepare_windows, _unit_scores


MODES = ('fifo', 'classifier', 'classifier_with_reserve', EXACT_MODE)
STAGES = ('not_available_at_cutoff', 'deleted_before_search', 'retained_outside_shortlist',
          'shortlisted_but_not_returned', 'returned_below_first', 'returned_first')


class SearchTrace(DormantPrototype):
    """Record the original candidate and result IDs without changing search decisions."""

    def candidates(self, query_terms, reasons, vector):
        self.dormant_ids = super().candidates(query_terms, reasons, vector)
        return self.dormant_ids

    def search(self, query, vector):
        original = self.original_search

        def capture(*args):
            outcome = original(*args)
            self.initial_first = next((item['row']['memory_id'] for item in outcome['results']), None)
            return outcome

        self.original_search = capture
        try:
            return super().search(query, vector)
        finally:
            self.original_search = original


def assess_order(rows, windows, query, vector, gold):
    scores = dict(zip((row['memory_id'] for row in rows), _unit_scores(rows, np.asarray(vector)), strict=True))
    semantic_order = sorted(rows, key=lambda row: (-scores[row['memory_id']], row['seq']))
    semantic_ranks = {row['memory_id']: rank for rank, row in enumerate(semantic_order, 1)}
    fragments = _prepare_windows(rows)
    word_scores = _bm25_counts(query, [counts for _, counts in fragments])
    lexical_order = sorted(zip(fragments, word_scores, strict=True),
                           key=lambda item: (-item[1], item[0][0]['row']['seq'], item[0][0]['start']))
    lexical_ranks = {(fragment['row']['memory_id'], fragment['start']): rank
                     for rank, ((fragment, _), _) in enumerate(lexical_order, 1)}

    def ranks(item):
        row = item['row']
        return {'meaning_rank': semantic_ranks[row['memory_id']],
                'word_match_rank': lexical_ranks[row['memory_id'], item['start']]}

    if not windows:
        return dict(meaning_only_first_correct=False, first_result_ranks=None, first_evidence_result_ranks=None)
    semantic_first = max(windows, key=lambda item: scores[item['row']['memory_id']])
    evidence = next((item for item in windows if item['row']['source_id'] in gold), None)
    return dict(meaning_only_first_correct=semantic_first['row']['source_id'] in gold,
                first_result_ranks=ranks(windows[0]),
                first_evidence_result_ranks=ranks(evidence) if evidence else None)


def trial(inputs, cutoff, mode, classifier, query, vector, gold):
    options = stable_config(active_bytes=smoke.ACTIVE, total_bytes=smoke.TOTAL, compact_dormant=True)
    engine = ConfigurableMemory.create(options, None, archive_policy='fifo' if mode == 'fifo' else 'strength')
    try:
        trace = SearchTrace(engine, semantic=True, rerank=True)
        evictions = {}
        original_delete = engine._delete

        def observe_delete(identity, reason):
            source, status = engine.db.execute('''
                SELECT s.source_id, n.status FROM units u JOIN sessions s USING(session_key)
                JOIN nodes n ON n.node_id=u.memory_id WHERE u.memory_id=?
            ''', (identity,)).fetchone()
            high, ordinary = engine.db.execute('''
                SELECT sum(importance>0), sum(importance=0) FROM nodes WHERE is_session=1 AND status=?
            ''', (status,)).fetchone()
            evictions[source] = {'tier': status, 'priority_notes_in_tier': high, 'ordinary_notes_in_tier': ordinary}
            original_delete(identity, reason)

        engine._delete = observe_delete
        if mode in ('classifier_with_reserve', EXACT_MODE):
            choose = ExactRepeatPriority().choose if mode == EXACT_MODE else None
            engine._enforce_total = lambda: automatic.enforce_reserve(engine, choose)
        for seq, (unit, turns, vectors, when) in enumerate(inputs):
            importance = 0.0 if mode == 'fifo' else smoke.classifier_importance(classifier, vectors)
            engine.add(seq, unit, vectors.tolist(), turns, now=when, importance=importance)
        engine.refresh(cutoff)
        before_search_evictions = dict(evictions)
        image = engine.db.serialize()
        retained = list(engine.db.execute('''
            SELECT u.memory_id, s.source_id, n.status
            FROM units u JOIN sessions s USING(session_key)
            JOIN nodes n ON n.node_id=u.memory_id AND n.is_session=1
        '''))
        statuses = {row['memory_id']: row for row in retained}
        retained_sources = {row['source_id'] for row in retained}
        active = [row['memory_id'] for row in retained if row['status'] == 'active']

        outcome = engine.search(query, vector)
        windows = outcome['results']
        returned = [item['row']['source_id'] for item in windows]
        shortlist = active + trace.dormant_ids
        shortlisted_sources = {statuses[identity]['source_id'] for identity in shortlist}
        expected_at_cutoff = {unit.session_id for unit, _, _, _ in inputs}
        failures = Counter()
        for source in gold:
            if source not in expected_at_cutoff:
                key = 'not_available_at_cutoff'
            elif source not in retained_sources:
                key = 'deleted_before_search'
            elif source not in shortlisted_sources:
                key = 'retained_outside_shortlist'
            elif source not in returned:
                key = 'shortlisted_but_not_returned'
            else:
                key = 'returned_first' if returned[0] == source else 'returned_below_first'
            failures[key] += 1

        size = engine.sizes()
        if size['total_sqlite_bytes'] > smoke.TOTAL or size['active_index_bytes'] > smoke.ACTIVE:
            raise AssertionError('The trace exceeded a matched storage limit')
        initial_top = statuses.get(trace.initial_first)
        engine.db.deserialize(image)
        engine.db.execute('PRAGMA foreign_keys=ON')
        rank_diagnosis = assess_order(engine._rows(ids=shortlist), windows, query, vector, gold)
        recorded = {
            'evidence_stages': {stage: failures[stage] for stage in STAGES},
            'first_result_matches_evidence': bool(returned and returned[0] in gold),
            'first_result_matches_before_last_ranking_pass': bool(initial_top and initial_top['source_id'] in gold),
            'live_bytes_after_search': size['total_sqlite_bytes'],
            **rank_diagnosis,
        }
        return recorded, gold - retained_sources, before_search_evictions
    finally:
        engine.close()


def run(encoder, classifier):
    cache_path = smoke.ROOT / 'data/cache/stage_a_correction_embeddings.sqlite'
    namespace = f'{MODEL_REVISION}|token-windows-v1|{encoder.encoder.model.max_seq_length}|f32|384|'
    cache = sqlite3.connect(cache_path.as_uri() + '?mode=ro', uri=True)
    results = []
    try:
        for index, record in zip(smoke.DEVELOPMENT_INDICES, smoke.approved_records(), strict=True):
            cutoff, inputs, aliases = smoke.inputs_for(record, cache, namespace)
            query = record['question'].strip()
            vector = encoder.embed(query)
            original_evidence = set(record['answer_session_ids'])
            # Unavailable sources get evaluator-only placeholders. They never enter ingestion or search.
            gold = {alias for alias, original in aliases.items() if original in original_evidence}
            missing = original_evidence - set(aliases.values())
            gold.update(f'unavailable-{sequence}' for sequence, _ in enumerate(sorted(missing)))
            modes, absent, deletions = {}, [], {}
            for mode in MODES:
                result, deleted, event_details = trial(inputs, cutoff, mode, classifier, query, vector, gold)
                modes[mode] = result
                absent.append(deleted)
                deletions[mode] = event_details
            differing_sources = set.union(*absent) - set.intersection(*absent)
            classifier_estimates = {}
            for unit, _, vectors, _ in inputs:
                if unit.session_id in differing_sources:
                    classifier_estimates.setdefault(unit.session_id, []).append(classifier.probability(vectors))
            results.append({
                'development_index': index, 'expected_sources': len(gold),
                'same_missing_sources_in_every_policy': all(group == absent[0] for group in absent),
                'sources_kept_by_some_policies': [{
                    'classifier_high_at_ingestion': any(value >= automatic.PRIORITY_THRESHOLD
                                                       for value in classifier_estimates[source]),
                    'retained_by': [mode for mode, group in zip(MODES, absent, strict=True) if source not in group],
                    'last_eviction': {mode: deletions[mode][source]
                                      for mode, group in zip(MODES, absent, strict=True)
                                      if source in group and source in deletions[mode]},
                } for source in sorted(differing_sources)],
                'modes': modes,
            })
    finally:
        cache.close()
    return results


def summary(histories):
    return {mode: {
        'evidence_stages': {stage: sum(case['modes'][mode]['evidence_stages'][stage] for case in histories)
                            for stage in STAGES},
        'standard_first_hit_count': sum(case['modes'][mode]['first_result_matches_evidence'] for case in histories),
        'meaning_only_first_hit_count_on_same_results':
            sum(case['modes'][mode]['meaning_only_first_correct'] for case in histories),
    } for mode in MODES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Supply a new output filename')
    frozen = frozen_hashes()
    encoder = CachedEncoder()
    classifier = automatic.ImportanceClassifier(encoder)
    histories = run(encoder, classifier)
    if frozen_hashes() != frozen:
        raise AssertionError('The comparison code changed during the trace')
    with args.output.open('x') as output:
        json.dump({'encoder': encoder.identity, 'active_bytes': smoke.ACTIVE, 'live_budget_bytes': smoke.TOTAL,
                   'histories': histories, 'summary': summary(histories)}, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
