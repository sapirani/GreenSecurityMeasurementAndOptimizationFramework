from DTOs.hadoop.drl.job_properties import JobProperties
from DTOs.hadoop.drl.training.episode_context import EpisodeContext
from DTOs.hadoop.job_descriptor import JobDescriptor
from DTOs.hadoop.job_types import JobType
from hadoop_optimizer.job_config_recommender.client.hadoop_optimizer_deployment_client import HadoopOptimizerDeploymentClient
from job_runner.clients.job_performance_evaluator_client import HadoopJobPerformanceEvaluatorClient

job_types = [
    (JobType.word_count, (0.6, 0.5)),
    (JobType.anagrams, (0.9, 0.9)),
    (JobType.line_statistics, (0.4, 0.25))
]
input_sizes = [0.3, 0.7, 1.0]


def main():
    # run selected config
    with HadoopJobPerformanceEvaluatorClient() as training_client:
        deployment_client = HadoopOptimizerDeploymentClient()
        for job_type, (cpu_intensity, io_intensity) in job_types:
            for input_size in input_sizes:
                job_descriptor = JobDescriptor(job_type=job_type, input_size_gb=input_size)
                print(f"**************** {job_descriptor} *******************")
                selected_id = f"test-test-type-{job_type}-size-{input_size}"

                # time.sleep()
                job_properties = JobProperties(
                    input_size_gb=input_size,
                    cpu_bound_scale=cpu_intensity,
                    io_bound_scale=io_intensity
                )

                print("Getting Optimal Congratulation")
                optimal_config = deployment_client.get_optimal_configuration(job_properties)
                print("optimal_config: ", optimal_config)
                print("Running Job")
                print(
                    training_client.run_job(
                        job_descriptor=job_descriptor,
                        execution_configuration=optimal_config,
                        session_id=selected_id,
                        episode_context=EpisodeContext(episode_num=10152, episode_step=1121)
                    )
                )


if __name__ == '__main__':
    main()
