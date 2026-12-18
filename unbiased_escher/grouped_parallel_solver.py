"""Use the same structured UCV learner in driver and traversal actors."""
from .hulhe_structured_solver import StructuredHULHEGroupedWideUCVEscher
from .parallel_solver import ParallelUnbiasedControlVariateEscher, UCVEscherTraversalWorker


class StructuredGroupedTraversalWorker(UCVEscherTraversalWorker):
    SOLVER_CLASS = StructuredHULHEGroupedWideUCVEscher

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._solver.regret_target_estimator == 'public_all_hands_v1':
            from hulhe_escher.public_supervision_training import install_public_scratch
            install_public_scratch(self._solver, self._max_traversals)
        if self._solver.regret_target_estimator == 'public_reuse_v2':
            from hulhe_escher.public_reuse_training import install_reuse_scratch
            from hulhe_escher.public_reuse_critic import RangeActionCritic
            install_reuse_scratch(self._solver, self._max_traversals)
            self._solver.range_critic = RangeActionCritic(
                seed=self._solver.feature_replay_seed+121832, inference_only=True,
                **self._solver.public_range_critic_config)
            self._solver._public_reuse_records = []

    def _clear_collection_buffers(self):
        super()._clear_collection_buffers()
        if hasattr(self._solver, '_public_reuse_records'):
            self._solver._public_reuse_records.clear()

    def _load_snapshot(self, snapshot, iteration):
        super()._load_snapshot(snapshot, iteration)
        if self._solver.regret_target_estimator == 'public_reuse_v2':
            self._solver.range_critic.load_inference_state(snapshot['range_critic'])

    def collect(self, *args, **kwargs):
        result = super().collect(*args, **kwargs)
        if self._solver.regret_target_estimator == 'public_reuse_v2':
            result['range_critic_records'] = list(self._solver._public_reuse_records)
        return result


class ParallelStructuredGroupedUCVEscher(
    ParallelUnbiasedControlVariateEscher, StructuredHULHEGroupedWideUCVEscher
):
    def _traversal_worker_class(self):
        return StructuredGroupedTraversalWorker

    def _after_collection_chunk(self):
        self._maybe_run_early_node_checkpoint()

    def iteration(self):
        super().iteration()
        # ParallelUnbiased.iteration owns its own loop and does not invoke the
        # serial Structured.iteration hook through the MRO.
        self._fit_range_critic()
        self._maybe_run_training_time_checkpoint()

    def _inference_snapshot(self):
        result = super()._inference_snapshot()
        if self.regret_target_estimator == 'public_reuse_v2':
            result['range_critic'] = self.range_critic.inference_state()
        return result

    def _merge_worker_result(self, traverser, result):
        super()._merge_worker_result(traverser, result)
        if self.regret_target_estimator == 'public_reuse_v2':
            self.range_critic.add_records(result['range_critic_records'])
