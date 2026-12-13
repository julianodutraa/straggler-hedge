"""straggler-hedge: model based speculative execution for batch pipeline stages."""
from .model import MixtureRuntimeModel
from .sim import Scenario, Stage, make_stage, simulate
from .policies import (no_speculation, SparkHeuristic, SizeNormalizedHeuristic,
                       ModelHedge, HindsightOracle)

__all__ = ["MixtureRuntimeModel", "Scenario", "Stage", "make_stage", "simulate",
           "no_speculation", "SparkHeuristic", "SizeNormalizedHeuristic",
           "ModelHedge", "HindsightOracle"]
