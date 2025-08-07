
output_path= $1
input_path= $2
model_path= $3
python3 train_q_theta/sentiment/gen.py --model $model_path --trajectory=first_last --temp=1.1  --top_k=10000 --beams=1 --input_path=${input_path} --output_path=${output_path}
python3 train_q_theta/eval/sent-eval.py --path=$output_path
python3 train_q_theta/eval/fluency-eval.py --path=$output_path
