import pandas as pd
import numpy as np
import sys
import yaml

from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.clip_grad import clip_grad_norm

from torch.optim import AdamW 
from transformers import get_linear_schedule_with_warmup, RobertaModel, RobertaConfig, RobertaTokenizer

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, multilabel_confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from rdkit import Chem

import seaborn as sns
from pylab import rcParams
import matplotlib.pyplot as plt
from matplotlib import rc

from packaging import version

import torchmetrics
from torchmetrics import R2Score

from PolymerSmilesTokenization import PolymerSmilesTokenizer
from copy import deepcopy
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter()


class DownstreamRegression(nn.Module):
    def __init__(self, drop_rate=0.1):
        super(DownstreamRegression, self).__init__()
        self.PretrainedModel = deepcopy(PretrainedModel)
        self.PretrainedModel.resize_token_embeddings(len(tokenizer))

        self.Regressor = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(self.PretrainedModel.config.hidden_size, self.PretrainedModel.config.hidden_size),
            nn.SiLU(),
            nn.Linear(self.PretrainedModel.config.hidden_size, 1)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.PretrainedModel(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.last_hidden_state[:, 0, :]
        output = self.Regressor(logits)
        return output


def main(attention_config):
    if attention_config['task'] == 'pretrain':
        smiles = attention_config['smiles']
    else:
        data = pd.read_csv(attention_config['file_path'])
        smiles = data.values[attention_config['index'],0]

    if attention_config['add_vocab_flag']:
        vocab_sup = pd.read_csv(attention_config['vocab_sup_file'], header=None).values.flatten().tolist()
        tokenizer.add_tokens(vocab_sup)

    encoding = tokenizer(
        str(smiles),
        add_special_tokens=True,
        max_length=attention_config['blocksize'],
        return_token_type_ids=False,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt',
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    if attention_config['task'] == 'pretrain':
        outputs = PretrainedModel(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)
    else:
        model = DownstreamRegression(drop_rate=0).to(device)
        checkpoint = torch.load(attention_config['model_path'])
        model.load_state_dict(checkpoint['model'])
        model = model.float()

        model.eval()
        with torch.no_grad():
            outputs = model.PretrainedModel(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)

    attention = outputs[-1]

    fig, axes = plt.subplots(3,4, figsize=(attention_config['figsize_x'],attention_config['figsize_y']))
    xticklabels = tokenizer.convert_ids_to_tokens(input_ids.squeeze())
    # 🔥 Remove padding tokens
    ignore_tokens = {"<pad>", "<s>", "</s>", "^", "$"}
    valid_indices = [i for i, tok in enumerate(xticklabels) if tok not in ignore_tokens]
    xticklabels = [xticklabels[i] for i in valid_indices]

    if attention_config['task'] == 'pretrain':

        for i in range(3):
            for j in range(4):
                sns.heatmap(attention[attention_config['layer']][0,4*i+j,:,:].cpu().detach().numpy(), ax = axes[i,j], xticklabels=xticklabels, yticklabels=xticklabels)
                axes[i,j].set_title(label="Attention Head %s" % str(4*i+j+1), fontsize=attention_config['fontsize'])
                axes[i,j].tick_params(labelsize=attention_config['labelsize'])
                cbar = axes[i,j].collections[0].colorbar
                # here set the labelsize by 20
                cbar.ax.tick_params(labelsize=attention_config['labelsize'])

    else:
        yticklabels = ['Layer 1','Layer 2','Layer 3','Layer 4','Layer 5','Layer 6']
        all_head_records = []  # will collect one row per (head, token)
        for i in range(3):
            for j in range(4):
                attention_list = []

                for layer in range(6):
                    attention_sub = attention[layer][0,4*i+j,0,:].detach().cpu().float().numpy()
                    attention_list.append(attention_sub)

                attention_CLS = np.stack(attention_list, axis=0)
                # Apply same filtering to attention (remove padding)
                attention_CLS = attention_CLS[:, valid_indices]

                # Explainability: compute mean importance per token
                importance = attention_CLS.mean(axis=0)

                # Select top-k most important tokens
                top_k = min(8, len(importance))
                top_indices = importance.argsort()[-top_k:][::-1]

                # Use a local variable so xticklabels is never mutated across iterations
                top_xticklabels = [xticklabels[idx] for idx in top_indices]

                head_num = 4 * i + j + 1
                print(f"\nTop important tokens (Head {head_num}):")
                for rank, idx in enumerate(top_indices):
                    tok = xticklabels[idx]
                    mean_score = round(float(importance[idx]), 6)
                    print(tok, round(mean_score, 3))
                    record = {
                        'head': head_num,
                        'rank': rank + 1,
                        'token': tok,
                        'mean_importance': mean_score,
                    }
                    # also store per-layer attention score for this token
                    for layer_idx, layer_name in enumerate(yticklabels):
                        record[layer_name] = round(float(attention_CLS[layer_idx, idx]), 6)
                    all_head_records.append(record)

                attention_top = attention_CLS[:, top_indices]

                sns.heatmap(
                    attention_top,
                    ax=axes[i,j],
                    xticklabels=top_xticklabels,
                    cmap="magma"
                )

                axes[i,j].set_xticklabels(top_xticklabels, rotation=0)
                axes[i, j].set_title(label="Attention Head %s" % str(4 * i + j + 1), fontsize=attention_config['fontsize'])
                axes[i, j].set_yticklabels(rotation=attention_config['rotation'], labels=yticklabels)
                axes[i, j].tick_params(labelsize=attention_config['labelsize'])
                cbar = axes[i, j].collections[0].colorbar
                cbar.ax.tick_params(labelsize=attention_config['labelsize'])
        # Save token scores for all heads to CSV
        import os
        csv_path = os.path.splitext(attention_config['save_path'])[0] + '_token_scores.csv'
        scores_df = pd.DataFrame(all_head_records)
        scores_df.to_csv(csv_path, index=False)
        print(f"\nToken scores saved to: {csv_path}")

    plt.tight_layout()
    plt.savefig(attention_config['save_path'], bbox_inches='tight')

if __name__ == "__main__":

    attention_config = yaml.load(open("config_attention.yaml", "r"), Loader=yaml.FullLoader)

    """Device"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    PretrainedModel = RobertaModel.from_pretrained(attention_config['pretrain_path']).to(device)
    tokenizer = PolymerSmilesTokenizer.from_pretrained("roberta-base", max_len=attention_config['blocksize'])

    if attention_config['add_vocab_flag']:
        with open(attention_config['vocab_sup_file'], 'r') as _vf:
            vocab_sup = [line.strip() for line in _vf if line.strip()]
        tokenizer.add_tokens(vocab_sup)

    main(attention_config)

