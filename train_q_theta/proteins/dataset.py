import json
import torch
import os
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AlbertTokenizer
import datetime
from copy import deepcopy
import numpy as np


def extract_chain(jsonl_file):
  d = open(jsonl_file, 'r').readlines()
  start_state_idx = int(list(json.loads(d[0]).keys())[1].split('_')[1])
  end_state_idx = int(list(json.loads(d[-1]).keys())[1].split('_')[1])
  
  mcmc_chains = []
  initial = json.loads(d[0])['initial']
  dictionary = {}
  for i in range(len(d)):
    idx = str(json.loads(d[i])['idx'])
    if idx not in dictionary:
      dictionary[str(idx)] = []
    dictionary[str(idx)].append(d[i])
  
    
  for k, v in dictionary.items():
    grouped_by_index = v
    temp_chains = []
    energy_chains = []

    for i in range(len(json.loads(grouped_by_index[0])["initial"])):
      temp_chains.append([json.loads(grouped_by_index[i])["initial"][i]])

    for idx, i in enumerate(range(start_state_idx, end_state_idx + 1)):
      current_step = json.loads(grouped_by_index[idx])[f'step_{i}']
      
      for k in range(len(current_step)):
          jj = current_step[k]
          if jj != temp_chains[k][-1]:
            temp_chains[k].append(jj)
            

    mcmc_chains += temp_chains
    
  return mcmc_chains

def extract_chain_energy(jsonl_file):
  d = open(jsonl_file, 'r').readlines()
  start_state_idx = int(list(json.loads(d[0]).keys())[1].split('_')[1])
  end_state_idx = int(list(json.loads(d[-1]).keys())[1].split('_')[1])
  mcmc_chains = []
  initial = json.loads(d[0])['initial']
  dictionary = {}
  for i in range(len(d)):
    idx = str(json.loads(d[i])['idx'])
    if idx not in dictionary:
      dictionary[str(idx)] = []
    dictionary[str(idx)].append(d[i])
  
    
  for k, v in dictionary.items():
    grouped_by_index = v
    temp_chains = []


    for i in range(len(json.loads(grouped_by_index[0])["initial"])):
      temp_chains.append([[json.loads(grouped_by_index[i])["initial"][i]],[0]])

    for idx, i in enumerate(range(start_state_idx, end_state_idx + 1)):
      current_step = json.loads(grouped_by_index[idx])[f'step_{i}']
      
      for k in range(len(current_step)):
          jj = current_step[k]
          energy = json.loads(grouped_by_index[idx])["energy"][k]
          if jj != temp_chains[k][0][-1]:
            temp_chains[k][0].append(jj)
            temp_chains[k][1].append(energy)
    mcmc_chains += temp_chains
    
  return mcmc_chains


class MCMCDataset(Dataset):
  """Read data from EBM periodic outputs"""
  def __init__(self, dataset_files, tokenizer, trajectory="first_last", max_length=1024, packing=4,num_chains=4, cutoff=10, markov=False, threshhold=0.2, thinning_factor=2):
    self.dataset_files = dataset_files

    self.trajectory = trajectory
    self.end_token = "[END]"
    self.tokenizer = tokenizer
    self.max_length = max_length
    self.cutoff = cutoff
    self.num_chains = num_chains
    self.text = []
    self.markov=markov
    self.threshhold=threshhold
    self.thinning_factor=thinning_factor
    self.lengths = []


    if self.markov:
      for dataset_file in self.dataset_files:
        mcmc_chains= extract_chain_energy(dataset_file)
        for chain in mcmc_chains:
          energy = np.array(chain[1])
          seqs = np.array(chain[0])
          if self.trajectory=="abbreviated":
            steps = [" ".join([f"[SEQ0]",seqs[0], f"[/SEQ0]"])]
            last = seqs[-1]
            i_chain = seqs[1:-1]
            
            cnt = 1
            
            if (len(seqs)//(self.num_chains-2))!=0:
              n = [energy[0]]
              for i in range(0, len(i_chain),len(seqs)//(self.num_chains-2)):
                n.append(energy[1:-1][i])
              norm = np.array(n)
              
              for i in range(0, len(i_chain),len(seqs)//(self.num_chains-2)):
                c = []
                c.append(f"[SEQ{cnt}]")
                c.append(i_chain[i])
                c.append(f"[/SEQ{cnt}]")
                c.append(str(int(norm[cnt])))
                cnt+=1
                steps.append(' '.join(c))
              
            else:
              norm = np.array(energy[1:-1])
              
              for i in range(0, len(i_chain)):
                c = []
                c.append(f"[SEQ{cnt}]")
                c.append(i_chain[i])
                c.append(f"[/SEQ{cnt}]")
                c.append(str(int(norm[cnt-1])))
                cnt+=1
                steps.append(' '.join(c))
            
            steps.append(" ".join([f"[SEQ{cnt}]", last, f"[/SEQ{cnt}]", "[END]"]))
            for i in range(0, len(steps)-1):
              self.text.append([steps[i], steps[i+1]+tokenizer.eos_token])
          
          elif self.trajectory=="energy":
            initial = seqs[0]
            steps = [" ".join([f"[SEQ0]",initial, f"[/SEQ0]"])]
            if len(seqs[0])>self.num_chains:
              
              last = seqs[-1]
              energy_diffs = energy[2:-1]-energy[1:-2]
              indexes = np.sort(np.argsort(energy_diffs)[:self.num_chains-2])
              seqs_to_add= seqs[indexes+2].tolist()
              seqs_to_add.append(last)
              n = energy[indexes+2]
              norm = np.array(n)
              
              cnt = 1
              for i in range(0, len(seqs_to_add)):
                c = []
                c.append(f"[SEQ{cnt}]")
                c.append(seqs_to_add[i])
                c.append(f"[/SEQ{cnt}]")
                if cnt<= len(norm):
                  c.append(str(int(norm[cnt-1])))
                else:
                  c.append("[END]")
                cnt+=1
                steps.append(' '.join(c))    
            elif len(seqs) > 1:
              
              cnt = 1
              norm = np.array(energy[:-1])

              for i in range(1, len(seqs)):
                c = []
                c.append(f"[SEQ{cnt}]")
                c.append(seqs[i])
                c.append(f"[/SEQ{cnt}]")
                if cnt< len(norm):
                  c.append(str(int(norm[cnt])))
                else:
                  c.append("[END]")
                cnt+=1
                steps.append(' '.join(c))

             

            for i in range(0, len(steps)-1):
              self.text.append([steps[i], steps[i+1]+tokenizer.eos_token])
          elif trajectory=="adaptive":
            if len(seqs[0])>1:
              initial = seqs[0]
              last = seqs[-1]
              steps = [" ".join([f"[SEQ0]",initial, f"[/SEQ0]"])]
              seqs_to_add = []
              percentage_change = (energy[2:-1]-energy[1:-2])/energy[1:-2]
              indexes = np.sort(np.argwhere(percentage_change>self.threshhold).flatten())
              if len(indexes)>0:
                seqs_to_add += seqs[indexes+2].tolist()
              seqs_to_add.append(last)
              n = energy[indexes+2]
              norm = np.array(n)

              cnt = 1
              for i in range(0, len(seqs_to_add)):
                c = []
                c.append(f"[SEQ{cnt}]")
                c.append(seqs_to_add[i])
                c.append(f"[/SEQ{cnt}]")
                if cnt<= len(norm):
                  c.append(str(int(norm[cnt-1])))
                else:
                  c.append("[END]")
                cnt+=1
                steps.append(' '.join(c))
              for i in range(0, len(steps)-1):
                self.text.append([steps[i], steps[i+1]+tokenizer.eos_token])
          elif trajectory=="thinning":
            initial = seqs[0]
            steps = [" ".join([f"[SEQ0]",initial, f"[/SEQ0]"])]
            c = []
            cnt = 1
            for i in range(1, len(seqs), self.thinning_factor):
              c.append(f"[SEQ{cnt}]")
              c.append(seqs[i])
              c.append(f"[/SEQ{cnt}]")
              c.append(str(int(energy[i])))
              cnt+=1
              steps.append(' '.join(c))
              c = []
            steps[-1] = steps[-1]+"[END]"
            for i in range(0, len(steps)-1):
              self.text.append([steps[i], steps[i+1]+tokenizer.eos_token])

          else:
            raise NotImplementedError(self.trajectory)
    else:
      for dataset_file in self.dataset_files:
        mcmc_chains= extract_chain_energy(dataset_file)
        for chain in mcmc_chains:
          energy = np.array(chain[1])
          seqs = np.array(chain[0])
          if self.trajectory =="first_last":
            if len(seqs) > 1:
              self.text.append([f"[SEQ0] {seqs[0]} [/SEQ0]", f"{seqs[-1]}[END]{tokenizer.eos_token}"])
          elif self.trajectory =="thinning":
            target_text = [" ".join([f"[SEQ0]",seqs[0], f"[/SEQ0]"])]
            c = []
            cnt = 1
            for i in range(1, len(seqs), self.thinning_factor):
              c.append(f"[SEQ{cnt}]")
              c.append(seqs[i])
              c.append(f"[/SEQ{cnt}]")
              c.append(str(int(energy[i])))
              cnt+=1
            self.lengths.append(len(range(1, len(seqs), self.thinning_factor)))
            c = c+["[END]",tokenizer.eos_token]
            target_text.append(' '.join(c))
            self.text.append(target_text)
          elif self.trajectory=="abbreviated":
            target_text = [" ".join([f"[SEQ0]",seqs[0], f"[/SEQ0]"])]
            last = seqs[-1]
            i_chain = seqs[1:-1]
            c = []
            cnt = 1
            n = []
            if (len(seqs)//(self.num_chains-2))!=0:
              n.append(energy[0])
              for i in range(0, len(i_chain),len(seqs)//(self.num_chains-2)):
                n.append(energy[1:-1][i])
              norm = np.array(n)

              for i in range(0, len(i_chain),len(seqs)//(self.num_chains-2)):
                c.append(f"[SEQ{cnt}]")
                c.append(i_chain[i])
                c.append(f"[/SEQ{cnt}]")
                c.append(str(int(norm[cnt])))
                cnt+=1
              
              
            else:
              norm = np.array(energy[1:-1])
              for i in range(0, len(i_chain)):
                c.append(f"[SEQ{cnt}]")
                c.append(i_chain[i])
                c.append(f"[/SEQ{cnt}]")
                c.append(str(int(norm[cnt-1])))
                cnt+=1
            c = c+[f"[SEQ{cnt}]", last, f"[/SEQ{cnt}]",str(int(energy[-1])), "[END]",tokenizer.eos_token]
            target_text.append(' '.join(c))
            self.text.append(target_text)
          
          elif self.trajectory=="energy":
            if len(seqs[0])>self.num_chains:
              initial = seqs[0]
              last = seqs[-1]
              energy_diffs = energy[2:-1]-energy[1:-2]
              indexes = np.sort(np.argsort(energy_diffs)[:self.num_chains-2])
              seqs_to_add= seqs[indexes+2].tolist()
              seqs_to_add.append(last)
              n = energy[indexes+2]
              norm = np.array(n)

              target_text = [" ".join([f"[SEQ0]",initial, f"[/SEQ0]"])]
              c = []
              cnt = 1
              for i in range(0, len(seqs_to_add)):
                c.append(f"[SEQ{cnt}]")
                c.append(seqs_to_add[i])
                c.append(f"[/SEQ{cnt}]")
                if cnt<= len(norm):
                  c.append(str(int(norm[cnt-1])))
                cnt+=1
              c = c+[str(int(energy[-1])),"[END]",tokenizer.eos_token]
              target_text.append(' '.join(c))
              self.text.append(target_text)
            elif len(seqs) > 1:
              initial = seqs[0]
              target_text = [" ".join([f"[SEQ0]",initial, f"[/SEQ0]"])]
              c = []
              cnt = 1
              norm = np.array(energy[:-1])

              for i in range(1, len(seqs)):
                c.append(f"[SEQ{cnt}]")
                c.append(seqs[i])
                c.append(f"[/SEQ{cnt}]")
                if cnt< len(norm):
                  c.append(str(int(norm[cnt])))
                cnt+=1
              c = c+[str(int(energy[-1])),"[END]",tokenizer.eos_token]
              target_text.append(' '.join(c))

              self.text.append(target_text)
          elif trajectory=="adaptive":
            if len(seqs[0])>1:
              seqs_to_add = []
              initial = seqs[0]
              last = seqs[-1]
              percentage_change = (energy[2:-1]-energy[1:-2])/energy[1:-2]
              indexes = np.sort(np.argwhere(percentage_change>self.threshhold).flatten())
              if len(indexes)>0:
                seqs_to_add += seqs[indexes+2].tolist()
              seqs_to_add.append(last)
              if len(seqs_to_add)>self.cutoff:
                seqs_to_add = seqs_to_add[len(seqs_to_add)-self.cutoff:]
              self.lengths.append(len(seqs_to_add))
              n = energy[indexes+2]
              norm = np.array(n)
              target_text = [" ".join([f"[SEQ0]",initial, f"[/SEQ0]"])]
              c = []
              cnt = 1
              for i in range(0, len(seqs_to_add)):
                c.append(f"[SEQ{cnt}]")
                c.append(seqs_to_add[i])
                c.append(f"[/SEQ{cnt}]")
                if cnt<= len(norm):
                  c.append(str(int(norm[cnt-1])))
                cnt+=1
              c = c+[str(int(energy[-1])),"[END]",tokenizer.eos_token]
              target_text.append(' '.join(c))
              self.text.append(target_text)

          else:
            raise NotImplementedError(self.trajectory)

  def tokenize(self, text):
    pad = 'max_length'
    tokenized = self.tokenizer(text[0], add_special_tokens=True, max_length=self.max_length, padding=False, truncation=True, return_tensors='pt')
    labels = self.tokenizer(text[1], add_special_tokens=False, max_length=self.max_length, padding=False, truncation=True, return_tensors='pt')
    tokenized['input_ids'] = tokenized['input_ids'].squeeze()
    tokenized['labels'] = labels['input_ids'].squeeze()
    tokenized['attention_mask'] = tokenized['attention_mask'].squeeze()
    del tokenized['token_type_ids']
    return tokenized

  def __len__(self):
    return len(self.text)
    
  def __getitem__(self, idx):
    return self.tokenize(self.text[idx])
