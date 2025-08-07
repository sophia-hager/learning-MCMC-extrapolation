from peft import PeftModel
from transformers import AlbertTokenizer, AutoModelForSeq2SeqLM 
import torch
import pandas as pd
from definition import load_tokenizer
import json
import time
from absl import app
from absl import flags
from tqdm import tqdm


FLAGS = flags.FLAGS
flags.DEFINE_float('temp', 1.1, 'temperature')
flags.DEFINE_integer('beams', 1, 'beams')
flags.DEFINE_integer('num_chains', 5, 'num_chains')
flags.DEFINE_string("model", None, "path to generative model")
flags.DEFINE_string('trajectory', "first_last", "trajectory")
flags.DEFINE_string('input_path', 'data/sentiment_test_1.jsonl' "path to take in data")
flags.DEFINE_string('output_path', "train_q_theta/sentiment/results.jsonl", "path to write predictions to")
flags.DEFINE_integer("top_k",16, "top_k")
flags.DEFINE_boolean("noreward", False, "Use a reward or not")
flags.DEFINE_boolean("markov", False, "markov")

def main(argv):
    del argv
    torch.manual_seed(42)
    model_name = "t5-base"
    trajectory = FLAGS.trajectory
    markov = FLAGS.markov
    temp = FLAGS.temp
    num_chains = FLAGS.num_chains
    top_p=1.0
    top_k = FLAGS.top_k
    beams = FLAGS.beams

    checkpoint_name = FLAGS.model
    outf = FLAGS.output_path
    gen_data = FLAGS.input_path

    sents = open(gen_data, 'r').readlines()



    model =AutoModelForSeq2SeqLM.from_pretrained(checkpoint_name,torch_dtype=torch.bfloat16,)
    tokenizer, model = load_tokenizer(model, trajectory=trajectory)

    #model= PeftModel.from_pretrained(orig_model, checkpoint_name)
    #model = model.merge_and_unload()
    model = model.to("cuda")
    model.eval()
    f = open(outf, 'w').close()
    f = open(outf, 'a')
    print("loaded successfully.")
    data = []
    print("beginning generation...")
    for prefix in ["make this positive: ", "make this negative: "]:
        if markov:
            with torch.no_grad():
                for t in tqdm(sents):
                    data = []
                    inputs = []
                    gen = tokenizer("[SEQ0]"+t+"[/SEQ0]", return_tensors="pt", padding=True)["input_ids"].to("cuda")
                    try:
                        for g in range(0, 10):
                            out= model.generate(input_ids=gen, max_new_tokens=256, do_sample=True, temperature=temp, num_beams=beams, top_k=top_k, top_p=top_p, early_stopping=True).cpu()
                            i = tokenizer.decode(out[0], skip_special_tokens=False).replace("<pad> ", "").replace(" </s>","")
                            if "[END]" in i or g==10:
                                o =i.split("[SEQ")[-1].split("[/SEQ")[0][2:]
                                data.append(o)
                                break
                            else:
                                gen = tokenizer(prefix+i, return_tensors="pt")["input_ids"].to("cuda")
                    except:
                        o = t
                    d = {"initial":t, "final":o}
                    json.dump(d, f)
                    f.write("\n")

        else:
            with torch.no_grad():
                for t in tqdm(sents):
                    data = []
                    inputs = []
                    inputs.append(prefix+"[SEQ0] "+t.strip()+" [/SEQ0]")
                    toks = tokenizer(inputs, return_tensors="pt")["input_ids"].to("cuda")
                    inittoks = tokenizer.decode(toks.cpu()[0], skip_special_tokens=True).replace("make this negative: ","").replace("make this positive: ","")
                    finished = False
                    counter=0
                    #print(i)
                    if trajectory != "first_last":
                        while finished==False and counter!=5:
                            counter+=1
                            try:
                                out = model.generate(input_ids=toks, max_new_tokens=1024, do_sample=True,temperature=temp, num_beams=beams, top_k=top_k, top_p=top_p, early_stopping=True).cpu()
                                i = tokenizer.batch_decode(out, skip_special_tokens=False)[0]
                                o = i.split("[")[-3].split("]")[1].strip()
                                o  = tokenizer.decode(tokenizer(o)["input_ids"], skip_special_tokens=True).strip()
                                try:
                                    int(o)
                                    print("2")
                                except:
                                    finished=True
                            except:
                                print(i)
                                print(counter)
                                
                                time.sleep(2)
                                pass
                        if counter==5:
                            o=inittoks
                    else:
                        out = model.generate(input_ids=toks, max_new_tokens=1024, do_sample=True,temperature=temp, num_beams=beams, top_k=top_k, top_p=top_p, early_stopping=True).cpu()
                        o = tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
                        
                    
                    data.append(o)

                    d = {"initial":inittoks, "final":data[0]}
                    json.dump(d, f)
                    f.write("\n")

if __name__ == '__main__':
    app.run(main)
