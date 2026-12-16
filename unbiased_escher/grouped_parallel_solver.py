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


class ParallelStructuredGroupedUCVEscher(
    ParallelUnbiasedControlVariateEscher, StructuredHULHEGroupedWideUCVEscher
):
    def _traversal_worker_class(self):
        return StructuredGroupedTraversalWorker

    def _after_collection_chunk(self):
        self._maybe_run_early_node_checkpoint()

    def iteration(self):
        super().iteration()
        self._maybe_run_training_time_checkpoint()
