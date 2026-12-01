"""Provisional research profile selected from the fixed validation report.

This is a configuration helper, not a new memory implementation. The caller
must choose real storage budgets and provide the encoder to CognitiveMemory.
"""
from dataclasses import replace
from .operations import BudgetError
from .cognitive import CognitiveConfig


def stable_config(*, active_bytes: int, total_bytes: int, **overrides) -> CognitiveConfig:
    """Use compact reversible memory and FIFO unless a caller opts into ablations.

    Decay and recall reinforcement remain available through CognitiveConfig;
    they are off by default because the current validation did not establish
    a retrieval benefit. Structured temporal updates remain explicit.
    """
    config=CognitiveConfig(active_bytes=active_bytes, total_bytes=total_bytes,
        mode='reversible', admission='fifo', compact_dormant=True,
        reinforcement=False, associative_enabled=True, adaptive_decay=False,
        temporal_enabled=True, fallback_limit=3)
    return replace(config,**overrides) if overrides else config


class ConfigurableMemory:
    """Factory for the selected engine and optional mechanism ablations.

    The returned object uses the existing CognitiveMemory implementation. The
    optional switches below are instance-level controls and are not written to
    snapshots; supply the same switches when restoring an experimental run.
    """
    @staticmethod
    def create(config, encoder, *, reversible=True, recovery=True, separate_strength=True, archive_policy='fifo'):
        from .cognitive import CognitiveMemory
        from .stage_a_correction import retrieve
        import time

        if archive_policy not in ('fifo','strength'):
            raise ValueError('archive_policy must be fifo or strength')

        class SelectedMemory(CognitiveMemory):
            def _reclaim_for_budget(self):
                # VACUUM alone keeps FTS segments and obsolete entries.
                self.db.execute("INSERT INTO keyword_index(keyword_index) VALUES ('optimize')")
                self.db.commit()
                self.db.execute('VACUUM')

            def _enforce_total(self):
                cap = self.config.total_bytes
                if cap is None or self.store.physical_bytes() <= cap:
                    return
                self._reclaim_for_budget()
                order = 'n.storage_strength,u.seq' if archive_policy == 'strength' else 'u.seq'
                while self.store.physical_bytes() > cap:
                    row = self.db.execute("""SELECT n.node_id FROM nodes n JOIN units u ON u.memory_id=n.memory_id
                        WHERE n.is_session=1 ORDER BY (n.status='active'), """ + order + ' LIMIT 1').fetchone()
                    if row is None:
                        self.db.execute("INSERT INTO keyword_index(keyword_index) VALUES ('delete-all')")
                        self.db.commit()
                        self.db.execute('VACUUM')
                        if self.store.physical_bytes() <= cap:
                            return
                        raise BudgetError('The total budget cannot fit retained metadata and events')
                    self._delete(row['node_id'], 'total_storage_pressure')
                    self._reclaim_for_budget()

            def _demote(self, memory_id, reason):
                if reversible:
                    return super()._demote(memory_id,reason)
                self._delete(memory_id,'active_index_pressure')

            def _share_strength(self):
                if not separate_strength:
                    self.db.execute('UPDATE nodes SET storage_strength=accessibility')
                    self.db.commit();self._enforce_total()

            def refresh(self, now):
                super().refresh(now)
                self._share_strength()

            def add(self,*args,**kwargs):
                super().add(*args,**kwargs)
                self._share_strength()

            def confirm_use(self,memory_id):
                super().confirm_use(memory_id)
                self._share_strength()

            def search(self,query,vector):
                if recovery:
                    return super().search(query,vector)
                if self.now is None:raise ValueError('No clock time')
                start=time.perf_counter()
                active=self._rows(status='active')
                results,used,windows=retrieve(active,query,vector)
                elapsed=time.perf_counter()-start
                self.last_result_ids={item['row']['memory_id'] for item in results}
                return {'results':results,'fallback':False,'fallback_reasons':['recovery_disabled'],
                        'dormant_candidates':0,'recovered_ids':[],'output_bytes':used,'candidate_windows':windows,
                        'best_active_similarity':None,'active_search_seconds':elapsed,'fallback_lookup_seconds':0.0,
                        'final_ranking_seconds':0.0,'event_budget_seconds':0.0,'regeneration_count':0,
                        'regeneration_seconds':0.0,'regeneration_peak_bytes':0,'regeneration_candidate_bytes':0}

        return SelectedMemory(config, encoder, page_size=1024)
