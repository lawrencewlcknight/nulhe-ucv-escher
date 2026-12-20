"""Frozen design for the Wide P200--P320 average-policy round robin (stdlib only)."""
from itertools import combinations

EXPERIMENT_ID = "hulhe_p200_p320_round_robin_v1"
RUN_NAME = "hulhe-p200-p320-round-robin"
LABELS = ("P200", "P212", "P224", "P248", "P272", "P296", "P308", "P320")
MATCHUPS = tuple((f"{a}-vs-{b}", a, b) for a, b in combinations(LABELS, 2))
TARGET_GROUPS = 1_000_000
HANDS_PER_GROUP = 2 * len(MATCHUPS)
WORKERS = 16
DEAL_SEED = 2027010201
SMOKE_SEED = 2027010299
SMOKE_GROUPS = 4
BATCH_GROUPS = 32
FAMILY_ALPHA = 0.05
SETUP_SECONDS = 3600
INITIALIZATION_SECONDS = 1800
EVALUATION_SECONDS = 14 * 3600
FINALIZATION_SECONDS = 3600
TASK_SECONDS = 17 * 3600
