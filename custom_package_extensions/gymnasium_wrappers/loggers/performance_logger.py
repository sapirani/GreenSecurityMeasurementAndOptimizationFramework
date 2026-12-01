from logging import Logger
from typing import SupportsFloat, Any, cast
import gymnasium as gym
from gymnasium.core import WrapperActType, WrapperObsType, ObsType, ActType, Env

from DTOs.hadoop.drl.job_properties import JobProperties
from DTOs.hadoop.drl.training.training_step_results import TrainingStepResults
from hadoop_optimizer.drl_envs.consts import PERFORMANCE_RESULTS_KEY


class PerformanceLoggerWrapper(gym.Wrapper):
    def __init__(self, env: Env[ObsType, ActType], logger: Logger):
        super().__init__(env)
        self.logger = logger
        self.seen_job_descriptors = set()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[WrapperObsType, dict[str, Any]]:
        """
        Log real baseline executions all the time,
        and log simulated result once per training session
        :return:
        """
        job_properties, info = self.env.reset(seed=seed, options=options)
        job_properties = cast(JobProperties, job_properties)
        performance_results = cast(TrainingStepResults, info[PERFORMANCE_RESULTS_KEY])

        if not performance_results.job_performance.simulated or performance_results.job_descriptor not in self.seen_job_descriptors:
            self.logger.info(
                "Summarized Training Step Results",
                extra={
                    **performance_results.model_dump(),
                    "job_properties": job_properties.model_dump(),
                }
            )
            self.seen_job_descriptors.add(performance_results.job_descriptor)

        return job_properties, info

    def step(self, action: WrapperActType) -> tuple[WrapperObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)

        performance_results = cast(TrainingStepResults, info[PERFORMANCE_RESULTS_KEY])

        self.logger.info(
            "Summarized Training Step Results",
            extra=performance_results.model_dump()
        )

        return obs, reward, terminated, truncated, info
