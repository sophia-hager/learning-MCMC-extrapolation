from absl import app
from absl import flags
import json

FLAGS = flags.FLAGS
flags.DEFINE_string('input_path', None, 'tsv file')
flags.DEFINE_integer('size', 32, 'how large to chunk the eval')
flags.mark_flag_as_required('input_path')


def main(argv):
  del argv
  cutoff = FLAGS.size
  new_files = []
  lines = []
  f =open(FLAGS.input_path, 'r').readlines()
  header = f[0]
  f = f[1:]
  for i in range(len(f)):
    if i%cutoff==0 and i!=0:
        new_files.append(lines)
        lines = []
    lines.append(f[i])
  if len(lines)>0:
    new_files.append(lines)
  for num, i in enumerate(new_files):
    newpath = "/".join(FLAGS.input_path.split("/")[:-1])+"/split/split."+str(num)+".tsv"
    newfile = open(newpath, "w").close()
    newfile = open(newpath, 'a')
    newfile.write(header)
    for line in i:
        newfile.write(line)
    newfile.close()
    #print(i)

    

if __name__ == '__main__':
  app.run(main)