size=$1
path=$2
mkdir ${path}/split

python ace-format.py --input_dir=$path
python split.py --size=${size} --input_path=${path}/eval.tsv
m=0
for i in ${path}/split/split* 
do
bash eval.sh ${path}/split ${m}
m=$((m + 1))
done
#eof