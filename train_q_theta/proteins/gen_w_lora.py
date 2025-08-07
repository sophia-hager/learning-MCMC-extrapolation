from peft import PeftModel
from transformers import AlbertTokenizer, AutoModelForSeq2SeqLM 
import torch
import pandas as pd
from definition import load_tokenizer

from absl import app
from absl import flags

FLAGS = flags.FLAGS
flags.DEFINE_float('temp', 1.5, 'temperature')
flags.DEFINE_integer('beams', 1, 'beams')
flags.DEFINE_integer('num_chains', 4, 'num_chains')
flags.DEFINE_string("model", None, "path to generative model")
flags.DEFINE_string('trajectory', "first_last", "trajectory")
flags.DEFINE_string('output_path', "train_q_theta/proteins/results.tsv", "path to write predictions to")
flags.DEFINE_integer("num_to_gen", 100, "number of mutants to generate")
flags.DEFINE_boolean("noreward", False, "Use a reward or not")
flags.DEFINE_boolean("markov", False, "markov")


def main(argv):
    del argv
    torch.manual_seed(46)
    model_name = "Rostlab/prot_t5_xl_uniref50"

    checkpoint_name = FLAGS.model
    outf = FLAGS.output_path

    num_to_gen = FLAGS.num_to_gen




    orig_model =AutoModelForSeq2SeqLM.from_pretrained(model_name,torch_dtype=torch.bfloat16,)
    tokenizer, orig_model = load_tokenizer(orig_model, trajectory=trajectory)

    model= PeftModel.from_pretrained(orig_model, checkpoint_name)
    model = model.merge_and_unload()
    model = model.to("cuda")

    print("loaded successfully.")
    data = []
    print("beginning generation...")
    if markov:
        wt = ' '.join("STIEEQAKTFLDKFNHEAEDLFYQSSLASWNYNTNITEENVQNMNNAGDKWSAFLKEQSTLAQMYPLQEIQNLTVKLQLQALQ")
        wt = "[SEQ0] "+wt+" [/SEQ0]"
        tok_wt = tokenizer(wt, return_tensors="pt")
        batch = tok_wt["input_ids"]
        input_ids = batch.to("cuda")
        while len(data) <num_to_gen:
            gen = input_ids
            for g in range(0, 10):
                out= model.generate(input_ids=gen, max_new_tokens=128, do_sample=True, temperature=1.5).cpu()
                i = tokenizer.decode(out[0], skip_special_tokens=False).replace("<pad> ", "").replace(" </s>","")
                if "[END]" in i:
                    o =i.split("[SEQ")[-1].split("[/SEQ")[0][2:].replace(" ", "").replace("[END]","")
                    if len(o)==83:
                        data.append(o)
                        break
                    else:
                        break
                else:
                    gen = tokenizer(i, return_tensors="pt")["input_ids"].to("cuda")

    else:
        if trajectory=="first_last":
            wt = ' '.join("STIEEQAKTFLDKFNHEAEDLFYQSSLASWNYNTNITEENVQNMNNAGDKWSAFLKEQSTLAQMYPLQEIQNLTVKLQLQALQ")
            wt = "[SEQ0] "+wt+" [/SEQ0]"
            tok_wt = tokenizer(wt, return_tensors="pt")
            batch = torch.vstack([tok_wt["input_ids"]]*32)
            input_ids = batch.to("cuda")
            while len(data) <num_to_gen:
                out= model.generate(input_ids=input_ids, max_new_tokens=85, do_sample=True, temperature=1.5).cpu()
                for i in tokenizer.batch_decode(out, skip_special_tokens=True):
                    if len(i.replace(" ",""))==83:
                        data.append(i.replace(" ","").replace("[END]",""))
        else:
            wt = ' '.join("STIEEQAKTFLDKFNHEAEDLFYQSSLASWNYNTNITEENVQNMNNAGDKWSAFLKEQSTLAQMYPLQEIQNLTVKLQLQALQ")
            wt = "[SEQ0] "+wt+" [/SEQ0]"
            tok_wt = tokenizer(wt, return_tensors="pt")
            batch = torch.vstack([tok_wt["input_ids"]]*32)
            input_ids = batch.to("cuda")
            while len(data) <num_to_gen:
                out= model.generate(input_ids=input_ids, max_new_tokens=450, do_sample=True, temperature=1.5).cpu()
                for i in tokenizer.batch_decode(out, skip_special_tokens=False):
                    o = i.split("[SEQ")[-1].split("[/SEQ")[0][2:]
                    if len(o.replace(" ",""))==83:
                        data.append(o.replace(" ","").replace("[END]",""))





                    
    create_dict = {}
    WT_seqs = ["STIEEQAKTFLDKFNHEAEDLFYQSSLASWNYNTNITEENVQNMNNAGDKWSAFLKEQSTLAQMYPLQEIQNLTVKLQLQALQ"]*num_to_gen
    create_dict["WT_seq"]=WT_seqs
    create_dict["MT_seq"]=data[:num_to_gen]
    create_dict['PDB'] = ["template2"]*num_to_gen
    create_dict['Start_index'] = [19]*num_to_gen
    create_dict['Chain'] = ['A']*num_to_gen
    data= pd.DataFrame(data=create_dict)
    data.to_csv(outf, sep="\t")

if __name__ == '__main__':
    app.run(main)