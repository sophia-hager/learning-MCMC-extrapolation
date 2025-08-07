from absl import app
from absl import flags
from absl import logging
from ebm.experiments import get_data
import os
from pathlib import Path
import shutil

flags.DEFINE_enum('experiment', 'fudge_style_transfer',
                  ['yelp_sentiment_transfer_positive', 'fudge_style_transfer',
                   'fudge_style_transfer_episode_scoring', 'subreddit_style_transfer',
                  'subreddit_style_transfer_episode_scoring', "ace2", "code", "sentiment", "molecule"],
                  'What experiment to run')
flags.DEFINE_string('config_path', None, 'Path to configuration file')
flags.DEFINE_string('expt_dir', './experiments/experiment', 'Where to write results')
flags.DEFINE_string('reference_path', None, 'Path to file with reference embeddings')  # TODO: generalize to data_path
flags.DEFINE_boolean('test_mode', False, 'Test mode (FINAL EXPERIMENTS ONLY)')
flags.DEFINE_integer('seed', 42, 'Seed for shuffling')
flags.DEFINE_integer('num_shards', 16, 'Number of shards for array job')
flags.DEFINE_integer('batch_size', 64, 'Batch size')
flags.DEFINE_integer('save_interval', 50, 'Interval at which state is saved')

flags.mark_flag_as_required('config_path')

FLAGS = flags.FLAGS


def write_data_for_experiment(data, output_path):
  for i in range(FLAGS.num_shards):
    shard_path = output_path + f'.{i}'
    logging.info("Writing shard to: %s", shard_path)
    split = data.shard(num_shards=FLAGS.num_shards, index=i, contiguous=True)
    split.to_json(output_path + f'.{i + 1}', lines=True)


def main(argv):
  del argv
  if FLAGS.experiment in ['fudge_style_transfer', 'fudge_style_transfer_episode_scoring','subreddit_style_transfer', 'subreddit_style_transfer_episode_scoring', 'code']:
    assert FLAGS.reference_path is not None
  
  script_dir = os.path.dirname(os.path.abspath(__file__))
  main_script = os.path.join(script_dir, "batched_main.py")
  config_path = os.path.abspath(FLAGS.config_path)
  try:
    Path(FLAGS.expt_dir).mkdir(parents=True, exist_ok=False)
    data_dir = Path(os.path.join(FLAGS.expt_dir, "data"))
    data_dir.mkdir(parents=True, exist_ok=False)
  except FileExistsError:
    return f"Delete existing experiment directory: {FLAGS.expt_dir}"

  shutil.copyfile(config_path, os.path.join(FLAGS.expt_dir, 'config.py'))
  data_path = os.path.abspath(os.path.join(data_dir, FLAGS.experiment + '.json'))
  output_dir = os.path.join(FLAGS.expt_dir, "outputs")
  Path(output_dir).mkdir(parents=False, exist_ok=False)
  output_path = os.path.abspath(os.path.join(output_dir, 'decode.json'))
  periodic_output_path = os.path.abspath(os.path.join(output_dir, 'periodic.json'))
  data = get_data(FLAGS.experiment, test_mode=FLAGS.test_mode, seed=FLAGS.seed,
                  reference_path=FLAGS.reference_path)
  write_data_for_experiment(data, data_path)
  job_script_path = os.path.join(FLAGS.expt_dir, 'array_job.sh')
  log_dir = os.path.join(os.path.abspath(FLAGS.expt_dir), 'logs')
  Path(log_dir).mkdir(parents=False, exist_ok=False)
  new_config_path=os.path.join(FLAGS.expt_dir, 'config.py')

  # TODO: clunky; this should probably go in the config file
  if FLAGS.experiment == "fudge_style_transfer" or FLAGS.experiment =="subreddit_style_transfer":
    reference_key = " --reference_key=reference"
  elif FLAGS.experiment == "fudge_style_transfer_episode_scoring" or FLAGS.experiment =="subreddit_style_transfer_episode_scoring":
    reference_key = " --reference_key=reference --context_key=context"
  else:
    reference_key = ""
  if FLAGS.experiment == "code":
    text_key="state"
  else:
    text_key ="text"

  script_flags = [
      f"--config={new_config_path}{reference_key}",
      f"--input_path={data_path}.$SGE_TASK_ID",
      #f"--output_path={output_dir}", # defines the output folder not file
      f"--output_path={output_path}.$SGE_TASK_ID",
      f"--batch_size={FLAGS.batch_size}",
      f"--text_key={text_key}",
      f"--periodic_output_path={periodic_output_path}.$SGE_TASK_ID", # not used
      f"--save_interval={FLAGS.save_interval}"] # not used
  flags_str = " ".join(script_flags)
    
  with open(job_script_path, 'w') as script_file:
    script = (
        '#!/bin/bash\n'
        '#$ -cwd\n'
        f'#$ -o {log_dir}\n'
        f'#$ -e {log_dir}\n'
        f'#$ -t 1-{FLAGS.num_shards}\n'
        f'#$ -l num_proc=10,mem_free=64G,h_rt=48:00:00,gpu=1\n'
        f'python {main_script} {flags_str}\n'
    )
    script_file.write(script)

  print(f"To queue the jobs, run:\n\nqsub -q gpu.q -tc <NUMBER OF CONCURRENT JOBS> {job_script_path}")

if __name__ == '__main__':
  app.run(main) 
