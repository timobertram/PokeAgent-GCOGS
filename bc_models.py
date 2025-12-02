import os
os.environ["METAMON_CACHE_DIR"] = "data/"
from metamon.data import ParsedReplayDataset
import collections
import json
from metamon.interface import (ActionSpace, UniversalState, UniversalAction, DefaultShapedReward,
                            DefaultObservationSpace, ExpandedObservationSpace,OpponentMoveObservationSpace , BinaryReward, MinimalActionSpace, 
                            register_action_space, consistent_move_order, consistent_pokemon_order)
obs_space = OpponentMoveObservationSpace()
reward_fn = DefaultShapedReward()
import torch
from torch.nn.functional import normalize, cross_entropy, mse_loss, relu, silu, sigmoid, softplus, gaussian_nll_loss, layer_norm
import numpy as np
import gymnasium as gym
import torch.nn as nn
from tqdm import tqdm
import math
import copy

from bc_utils import compute_action_loss, compute_value_loss, turn_to_actions, move_to_opts

@register_action_space()
class TextActionSpace(ActionSpace):
    @property
    def gym_space(self) -> gym.spaces.Space:
        space = gym.spaces.Text(max_length = 100)
        space.n = 2487
        return space

    def agent_output_to_action(
        self, state, agent_output: int
    ) -> UniversalAction:
        return UniversalAction(action_idx=int(agent_output))

    def get_attack_stats(self, attack, is_tera = False):
        name = attack.name
        aux_string = f"{attack.move_type},{attack.category}"
        if is_tera:
            aux_string += ",tera"
        acc = attack.accuracy
        power = attack.base_power/100
        pp = attack.current_pp/attack.max_pp
        
        return name, aux_string, (acc, power, pp)

    def get_pkmn_stats(self, pkmn, moves):
        name = pkmn.name

        hp_pct = pkmn.hp_pct
        status = pkmn.status
        hp = pkmn.base_hp/100
        atk = pkmn.base_atk/100
        defense = pkmn.base_def/100
        spa = pkmn.base_spa/100
        spd = pkmn.base_spd/100
        spe = pkmn.base_spe/100
        types = pkmn.types.replace(" ", ",")
        moves_names = ",".join([m.name for m in moves])

        return name, f"{types},status,{moves_names}", (hp_pct, hp, atk, defense, spa, spd, spe)

    def action_to_agent_output(
        self, state: UniversalState, action: UniversalAction
    ) -> int:
    
        if action.action_idx == -1:
            return (("<PAD>"), ("<PAD>"), [0]), action.action_idx

        if action.action_idx >= 9:
            moves = consistent_move_order(state.player_active_pokemon.moves)
            attack = moves[action.action_idx-9]
            attack_stats = self.get_attack_stats(attack, is_tera = True)
            return attack_stats, action.action_idx


        if action.action_idx <= 3:
            moves = consistent_move_order(state.player_active_pokemon.moves)
            attack = moves[action.action_idx]
            attack_stats = self.get_attack_stats(attack)
            return attack_stats, action.action_idx


            
        elif action.action_idx <= 8:
            pkmn = consistent_pokemon_order(state.available_switches)
            chosen_pkmn = pkmn[action.action_idx-4]
            pkmn_moves = consistent_move_order(chosen_pkmn.moves)
            pkmn_stats = self.get_pkmn_stats(chosen_pkmn, pkmn_moves)

            return pkmn_stats, action.action_idx
        else:
            raise Exception


action_space = TextActionSpace()

def collate_fn(batch):
    batch_size = len(batch)
    num_seqs = []
    text_seqs = []
    move_seqs = []
    mask_seqs = []
    rewards_seqs = []
    done_seqs = []


    for i in range(batch_size):
        state_seq, act_seq, reward_seq, done_seq = batch[i]
        num_seqs.append(state_seq["numbers"])
        text_seqs.append(state_seq["text"])
        move_seqs.append(act_seq["chosen"])
        mask_seqs.append(act_seq["legal"])
        rewards_seqs.append(reward_seq)
        done_seqs.append(done_seq)

    return (num_seqs, text_seqs), (move_seqs, mask_seqs), rewards_seqs, done_seqs

class SwiGLU(nn.Module):
    def __init__(self, dim, mult=2):
        super().__init__()
        self.fc = nn.Linear(dim, int(mult*dim)*2)  # project to 2x bigger
        self.out = nn.Linear(int(mult*dim), dim)   # back to original size
        
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        a, b = self.fc(x).chunk(2, dim=-1)  # split in half
        return self.out(silu(a) * b)

class ResidualBlock(nn.Module):
    def __init__(self, d, mult=2, p=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            SwiGLU(d, mult),
            nn.Dropout(p),
        )
        self.gamma = nn.Parameter(torch.full((d,), 1e-2))

    def forward(self, x):
        y = self.ff(self.norm(x))
        y = y * self.gamma
        return x + y

class Predictor(nn.Module):
    def __init__(self, hidden_dim, vocab_size, predictor_heads = 4):
        super().__init__()
        self.action_embed = nn.Embedding(vocab_size+1, hidden_dim, padding_idx = 0)
        
        num_nums = 7

        self.num_embed = nn.Sequential(
            nn.LayerNorm(num_nums),
            nn.Linear(num_nums, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.fuse_embedding = nn.Sequential(
            nn.LayerNorm(hidden_dim*2),
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )


        self.main_block = nn.Sequential(
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        
        self.mean_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(predictor_heads)])

        self.logvar_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(predictor_heads)])

        self.gate_proj  = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gate_score = nn.Linear(hidden_dim, 1, bias=False)

        self.n_heads = predictor_heads



    def embed_actions(self, actions):
        moves, move_auxs, move_nums = actions

        move_embed = self.action_embed(moves)
        embedded_aux = self.action_embed(move_auxs)
        non_padded_aux = (embedded_aux.sum(dim = 3) != 0).sum(dim=2, keepdim = True)
        embedded_aux = embedded_aux.sum(dim=2)/non_padded_aux.clamp(min=1)
        
        action_embed = move_embed + embedded_aux
        num_embed = self.num_embed(move_nums.float())

        fused = torch.cat((action_embed, num_embed), dim = -1)
        fused = self.fuse_embedding(fused)

        return fused

    def forward(self, state, action):
        B, S, D = state.shape

       # move_tok = move_tok.reshape(B*S, -1)
       # switch_tok = switch_tok.reshape(B*S, -1)
       # switch_move_tok = switch_move_tok.reshape(B*S, -1, 4)

        # is_switch  = (actions >= 4).bool()
        # switch_moves = switch_move_tok[is_switch, actions[is_switch]-4]
        # is_move = ((actions < 4) & (actions >= 0)).bool()
        # unknown = (actions < 0).bool()
        # assert (torch.sum(is_move + is_switch + unknown) == B*S)

        # played_actions = torch.zeros_like(actions)
        # played_actions[is_move] = move_tok[is_move, actions[is_move]]
        # played_actions[is_switch] = switch_tok[is_switch, actions[is_switch]-4]

        embedded_action = self.embed_actions(action)
        # embedded_aux = self.action_embed(action_aux)
        # non_padded_aux = (embedded_aux.sum(dim = 2) != 0).sum(dim=1, keepdim = True)
        # embedded_aux = embedded_aux.sum(dim=1)/non_padded_aux.clamp(min=1)

        # full_action = embedded_action+embedded_aux
        
        # sm_embed = self.action_embed(switch_moves)
        # gate = torch.tanh(self.gate_proj(sm_embed))                 # (B,H)
        # attn = torch.softmax(self.gate_score(gate).squeeze(-1), dim=1)  # (B,A)
        # sm_pooled = (sm_embed*attn[..., None]).sum(dim=1)   
        #embedded_action[is_switch] += sm_pooled

        
        state = state.reshape(B*S, D)
        embedded_action = embedded_action.reshape(B*S, D)
        
        fused = self.fuse(torch.cat([state, embedded_action], dim = -1))
        h = self.main_block(fused)

        mu = [self.mean_heads[i](h) for i in range(self.n_heads)]
        logvar = [self.logvar_heads[i](h) for i in range(self.n_heads)]
        mu = torch.stack(mu, dim=1).reshape(B, S, self.n_heads, D)    
        logvar = torch.stack(logvar, dim=1).reshape(B, S, self.n_heads, D)

        return mu, logvar

class FiLMPredictor(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        # split actions into gamma/beta 
        self.film = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim)
        )
        self.head = nn.Sequential(
            ResidualBlock(hidden_dim, p=dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, state, action_emb):
        # state, action_emb: [B, T, D]
        gamma, beta = self.film(action_emb).chunk(2, dim=-1)
        mod = (1 + gamma) * state + beta
        return self.head(mod)

class ActionHead(nn.Module):
    def __init__(self, hidden_dim: int, vocab_size: int, proj_dim = 128):
        super().__init__()

        self.move_transform = nn.Sequential(
                        ResidualBlock(hidden_dim),
                        ResidualBlock(hidden_dim),
                        ResidualBlock(hidden_dim),
        )
        #self.switch_transform = ResidualBlock(hidden_dim)
        self.state_transform = nn.Sequential(
                        ResidualBlock(hidden_dim),
                        ResidualBlock(hidden_dim),
                        ResidualBlock(hidden_dim),
        )

        #self.W_h = nn.Linear(hidden_dim, proj_dim, bias = False)
        #self.W_a = nn.Linear(hidden_dim, proj_dim, bias = False)
      #  self.W_s = nn.Linear(hidden_dim, proj_dim, bias = False)

        
        # self.gate_proj  = nn.Linear(hidden_dim, hidden_dim, bias=False)
        # self.gate_score = nn.Linear(hidden_dim, 1, bias=False)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

        #self.proj_dim = proj_dim
        self.hidden_dim = hidden_dim
       # self.log_tau_s = nn.Parameter(torch.tensor(0.0))

    def forward(self, h: torch.Tensor, embedded_move, unpadded_legal):
        m = self.move_transform(embedded_move)


        # switch_embed = self.action_embed(switch_opts)
        # sm_embed = self.action_embed(switch_move_opts)

        # # learned pooling over the available switch moves
        # gate = torch.tanh(self.gate_proj(sm_embed))                 # (B,T,K,M, H)
        # attn = torch.softmax(self.gate_score(gate).squeeze(-1), dim=3)  # (B,T,K,M)
        # sm_pooled = (sm_embed*attn[..., None]).sum(dim=3)                     # (B,T,K, H)
        
        # switch_embed = switch_embed + sm_pooled
        # switch_embed = self.switch_transform(switch_embed)
        # switch_r = self.W_s(switch_embed)

        h = self.state_transform(h) 

        h = normalize(h, dim = -1)
        m = normalize(m, dim = -1)

       # switch_r = normalize(switch_r, dim = -1)

        logits = torch.einsum('btr,btkr->btk', h, m)* self.logit_scale.exp()
       # logits_s = torch.einsum('btr,btkr->btk', h_r, switch_r) * self.log_tau_s.exp()
  #      logits = torch.cat([logits_m, logits_s], dim = -1)

        # if legal_mask is not None: 
        #     legal_mask = legal_mask[...,:-1].bool()
        #     logits = logits.masked_fill(legal_mask == 0, float('-inf'))
        logits = logits.masked_fill(~unpadded_legal, float("-inf"))
        return logits

        

class PokeDataset(torch.utils.data.Dataset):
    def __init__(self, formats: list, max_size: int = None):
        self.vocab = None
        dataset = ParsedReplayDataset(
                    observation_space=obs_space,
                    action_space=action_space,
                    reward_function=reward_fn,
                    formats=formats)
        
        self.dataset = dataset
        if max_size:
            self.dataset.filenames = self.dataset.filenames[:max_size]
        #self.act_num = self.dataset.action_space.gym_space.n.item() + 1
        self.num_features = len(self.dataset[0][0]["numbers"][0])
    
    def __len__(self):
        return len(self.dataset)


    def __getitem__(self, idx):
        obs_seq, move_seq, reward_seq, done_seq = self.dataset[idx]
        num_seq = obs_seq["numbers"]
        text_seq = obs_seq["text"]
        act_seq = move_seq["chosen"]
        legal_moves = move_seq["legal"]
        

        move_options = []
        switch_options = []
        switch_move_options = []
        legal_seq = []

        tokenized_seqs = []
        for turn in text_seq:
            tokenized_seqs.append(self.turn_to_tokens(turn))
            # moves, switches, movesets = turn_to_actions(turn)
            # move_options.append([self.vocab[m] for m in moves])
            # switch_options.append([self.vocab[s] for s in switches])
            # tok_movesets = []
            # for sw in movesets:
            #     turn_movesets = []
            #     for m in sw:
            #         turn_movesets.append(self.vocab[m])
            #     tok_movesets.append(turn_movesets)
            # assert len(tok_movesets) == len(switches)
            # switch_move_options.append(tok_movesets)
        text_seq = tokenized_seqs
        
        act_seq = [move_to_opts(self.vocab, m) for m in act_seq]
        for turn in legal_moves:
            legal_seq.append([move_to_opts(self.vocab, m) for m in turn])

        return (np.array(num_seq), np.array(text_seq)), (act_seq, legal_seq), reward_seq, done_seq
            
    def move_to_repr(self, move):
        move_token, move_auxs, move_nums = m
        move = move_to_opts(self.vocab, (move_token,move_auxs))
        move_nums = np.array(move_nums)


    def turn_to_tokens(self, turn):
        return [self.vocab[t] for t in turn.item().split(" ")]

    # inside PokeDataset
    def _create_vocab(self, cache_path="vocab.json"):
        if os.path.exists(cache_path):
            with open(cache_path, "r") as f:
                self.vocab = json.load(f)
        else:
            from torch.utils.data import DataLoader
            counter = collections.Counter()
            loader = DataLoader(self.dataset, batch_size=256, num_workers=64, persistent_workers=True, collate_fn = collate_fn, prefetch_factor = 1)
            for i, sample in enumerate(tqdm(loader)):
                (_, text_seq), _, _, _ = sample
                texts = [word for text in text_seq for t in text for word in t.item().split(" ") ]
                counter.update(texts)
            words = list(counter.keys())
            self.vocab = {w: idx for idx, w in enumerate(words, start=1)}
            self.vocab["<PAD>"] = 0
            with open(cache_path, "w") as f:
                json.dump(self.vocab, f)

        self.pad_token = self.vocab["<PAD>"]
        self.vocab_size = len(self.vocab)


class PokeDatasetSingle(PokeDataset):
    def __init__(self, formats: list, max_size: int = None):
        super().__init__(formats, max_size)

    def process_turn(self, num, text, legal):
        text_obs = self.turn_to_tokens(text)
        moves, switches, movesets = turn_to_actions(text)
        move_options = [self.vocab[m] for m in moves]
        switch_options = [self.vocab[s] for s in switches]
        turn_movesets = []
        for m in movesets:
            turn_movesets.append([self.vocab[p] for p in m])

        
        # mask = np.zeros(self.act_num)
        # for m in legal:
        #     mask[m] = 1

        return torch.Tensor(num), torch.Tensor(text_obs).long(), torch.Tensor(move_options).long(), torch.Tensor(switch_options).long(), torch.Tensor(turn_movesets)#, torch.Tensor(mask).bool()


    def __getitem__(self, idx):
        obs_seq, move_seq, reward_seq, done_seq = self.dataset[idx]
        num_seq = obs_seq["numbers"]
        text_seq = obs_seq["text"]
        act_seq = move_seq["chosen"]
        mask_seq = move_seq["legal"]
        
        chosen_index = np.random.randint(0, len(num_seq)-1)
        turn = self.process_turn(num_seq[chosen_index], text_seq[chosen_index], mask_seq[chosen_index])
        next_turn = self.process_turn(num_seq[chosen_index+1], text_seq[chosen_index+1], act_seq[chosen_index+1], mask_seq[chosen_index+1])
        return turn, next_turn, act_seq[chosen_index], reward_seq[-1]

    def __len__(self):
        return [len(s["obs_seq"]) for s in self.dataset.filenames].sum()

class TimePositionalEncoding(nn.Module):
    def __init__(self, hidden_dim: int, max_len: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.pe = nn.Embedding(max_len, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, E = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        x = x + self.pe(pos)
        return self.dropout(x)

class PokeEncoder(nn.Module):
    def __init__(self, 
                        device,
                        num_input_dim: int, 
                        vocab: dict,
                        vocab_size: int,
                        hidden_dim: int, 
                        dropout,
                        n_head,
                        n_transformer_layers,
                        transformer_hidden_dim_mult,
                        token_layers,
                        turn_dropout = 0.0,
                        text_dropout = 0.0):
        super(PokeEncoder, self).__init__()

        # per step features
        self.num_fc = nn.Sequential(
            nn.LayerNorm(num_input_dim),
            nn.Linear(num_input_dim, hidden_dim),
            ResidualBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        
        self.text_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx = 0)

        text_encoder_layer = nn.TransformerEncoderLayer(
            d_model = hidden_dim,
            nhead = n_head,
            dim_feedforward = hidden_dim * transformer_hidden_dim_mult,
            dropout = dropout,
            batch_first = True,
            activation = "gelu",
            norm_first = True,
        )
        self.text_attention = nn.TransformerEncoder(text_encoder_layer, num_layers = token_layers)
        self.text_cls_token = nn.Parameter(torch.zeros(1,1,hidden_dim))
        self.text_norm = nn.LayerNorm(hidden_dim)

        # fuse numeric and text features
        self.cross_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=n_head,
            dim_feedforward=hidden_dim * transformer_hidden_dim_mult,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )

        
        self.pre_block = nn.Sequential(
                        ResidualBlock(hidden_dim),
                        ResidualBlock(hidden_dim),
        )

        self.turn_pos_enc = TimePositionalEncoding(hidden_dim)
        self.word_pos_enc = TimePositionalEncoding(hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model = hidden_dim,
            nhead = n_head,
            dim_feedforward = hidden_dim * transformer_hidden_dim_mult,
            dropout = dropout,
            batch_first = True,
            activation = "gelu",
            norm_first = True,
        )

        self.main_block = nn.TransformerEncoder(encoder_layer, num_layers = n_transformer_layers)
        
        self.device = device
        self.turn_dropout = turn_dropout
        self.text_dropout = text_dropout

    def forward(self, inputs):
        num_seq, text_seq = inputs

        turn_mask = text_seq.sum(dim = 2) == 0
        word_mask = (text_seq == 0)

        if self.turn_dropout > 0:
            drop_mask = torch.rand(turn_mask.shape, device=text_seq.device) < self.turn_dropout
            turn_mask = turn_mask | drop_mask

        if self.text_dropout > 0:
            drop_mask = torch.rand(word_mask.shape, device=text_seq.device) < self.text_dropout
            word_mask = word_mask | drop_mask


        # numerical features
        num_features = self.num_fc(num_seq)

        # text features
        if text_seq.dtype != torch.int64:
            print(text_seq)
        text_features = self.text_embedding(text_seq)
        B, T, W, E = text_features.shape

        # add cls token and build masks
        text_cls_token = self.text_cls_token.expand(B,T,1,-1)
        text_features = torch.cat([text_cls_token, text_features], dim = 2)
        cls_mask = torch.zeros((B, T, 1), dtype = torch.bool, device = num_seq.device)
        kpm_mask = torch.cat([cls_mask, word_mask], dim = 2)

        # flatten turn and get embedding
        text_features = text_features.reshape(B*T, W+1, E)
        text_features = self.word_pos_enc(text_features)
        text_out = self.text_attention(text_features,src_key_padding_mask = kpm_mask.view(B*T, W+1))
        text_out = text_out.reshape(B, T, W+1, E)
        kpm_mask = kpm_mask[..., 1:]  # remove cls token
        text_out = text_out[:, :, 1:, :] 
        text_out = text_out.reshape(B*T, W, E)

        num_sq = num_features.unsqueeze(2).reshape(B*T, 1, E)
        fused = self.cross_layer(num_sq, text_out, tgt_key_padding_mask = turn_mask.view(B*T, 1), memory_key_padding_mask = kpm_mask.view(B*T, W))
        fused = fused.reshape(B, T, E)

        if self.turn_dropout > 0:
            keep_t = 1.0 - self.turn_dropout
            fused[~turn_mask] = fused[~turn_mask] / keep_t

        fused[turn_mask] = 0.0
        #proj_features = self.pre_block(fused)

        # pos enc and build causal mask
        proj_features = self.turn_pos_enc(fused)
        causal_mask =  torch.triu(torch.ones(T, T, device=num_seq.device, dtype=torch.bool), diagonal=1)

        out = self.main_block(proj_features, src_key_padding_mask = turn_mask, mask = causal_mask)
        out = out.masked_fill(turn_mask.unsqueeze(-1), 0.0)
        return out

class ValueHead(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()

        self.move_transform = nn.Sequential(
                        ResidualBlock(hidden_dim),
                        ResidualBlock(hidden_dim),
        )
        self.state_transform = nn.Sequential(
                        ResidualBlock(hidden_dim),
                        ResidualBlock(hidden_dim),
        )

        self.total_transform = nn.Sequential(
            nn.LayerNorm(hidden_dim*2),
            nn.Linear(hidden_dim*2, hidden_dim),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
        )

        self.output = nn.Linear(hidden_dim, 1)

        self.hidden_dim = hidden_dim

    def forward(self, h: torch.Tensor, embedded_move, unpadded_legal):
        m = self.move_transform(embedded_move)
        h = self.state_transform(h) 

        total = torch.cat((h.unsqueeze(dim=2).repeat(1,1,m.size(2),1), m), dim = -1)
        total = self.total_transform(total)
        return self.output(total)



class PokeModel(nn.Module):
    def __init__(self, num_input_dim: int, 
                        vocab: dict,
                        vocab_size: int,
                        hidden_dim: int, 
                        dropout,
                        n_head,
                        n_transformer_layers,
                        transformer_hidden_dim_mult,
                        predictor_heads,
                        token_layers,
                        turn_dropout,
                        text_dropout, 
                        device = None):
        super(PokeModel, self).__init__()

        self.encoder = PokeEncoder(
                        num_input_dim = num_input_dim, 
                        vocab = vocab,
                        vocab_size = vocab_size,
                        hidden_dim = hidden_dim, 
                        device = device,
                        dropout = dropout, 
                        n_head = n_head,
                        n_transformer_layers = n_transformer_layers,
                        transformer_hidden_dim_mult = transformer_hidden_dim_mult,
                        token_layers = token_layers,
                        turn_dropout = turn_dropout,
                        text_dropout = text_dropout
                        )

        
        self.action_embed = nn.Embedding(vocab_size+1, hidden_dim, padding_idx = 0)
        num_nums = 7

        self.num_embed = nn.Sequential(
            nn.LayerNorm(num_nums),
            nn.Linear(num_nums, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.fuse_embedding = nn.Sequential(
            nn.LayerNorm(hidden_dim*2),
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.policy_head = ActionHead(
                                    hidden_dim = hidden_dim, 
                                    vocab_size = vocab_size)

        self.value_head = ValueHead(hidden_dim = hidden_dim)
        self.value_ema = copy.deepcopy(self.value_head).eval()
        
        for p in self.value_ema.parameters():
            p.requires_grad_(False)


        self.device = device
        self.to(device)

        self.action_loss_scale = 1.0
        self.value_loss_scale = 1.0
        self.encoding_transform = nn.Identity()

    
    def set_dropout(self, turn_dropout, text_dropout):
        self.encoder.turn_dropout = turn_dropout
        self.encoder.text_dropout = text_dropout
        if self.use_ema:
            self.ema_encoder.turn_dropout = turn_dropout
            self.ema_encoder.text_dropout = text_dropout

    def embed_actions(self, actions):
        legal_moves, legal_auxs, legal_nums = actions

        move_embed = self.action_embed(legal_moves)
        embedded_aux = self.action_embed(legal_auxs)
        non_padded_aux = (embedded_aux.sum(dim = 4) != 0).sum(dim=3, keepdim = True)

        embedded_aux = embedded_aux.sum(dim=3)/non_padded_aux.clamp(min=1)
        
        action_embed = move_embed + embedded_aux
        num_embed = self.num_embed(legal_nums.float())

        fused = torch.cat((action_embed, num_embed), dim = -1)
        fused = self.fuse_embedding(fused)

        return fused
        

    def forward(self, turns, actions, unpadded_legal, act_indizes):
        encoding = self.encoder(turns)
        action_embed = self.embed_actions(actions)
        
        
        policy = self.policy_head(encoding, action_embed, unpadded_legal)
        value = self.value_head(encoding, action_embed, unpadded_legal).squeeze()
        ema_value = self.value_ema(encoding, action_embed, unpadded_legal).squeeze()
        B,S,A = value.shape
        value = value.reshape(B*S,A)
        act_indizes = act_indizes.reshape(B*S)

        value_played = value[torch.arange(B*S),act_indizes].reshape(B,S)
        value = value.reshape(B,S,A)

        pi = torch.softmax(policy, dim = 2)
        pi = pi*unpadded_legal
        row_sum = pi.sum(dim = -1, keepdim = True)
        pi = torch.where(row_sum > 0, pi/row_sum, torch.zeros_like(pi))
        avg_value = (ema_value.detach() * pi).sum(dim=-1)


        return (policy, avg_value, value_played), self.encoding_transform(encoding), encoding

    def compute_loss(self, inputs):
        num_seq, text_seq, act_seq, act_mask, reward_seq, known, next_num_seq, next_text_seq = inputs
        (actions, values), encoding = self.forward((inputs), act_mask)
        act_loss = compute_action_loss(actions, act_seq, known)
        value_loss = compute_value_loss(values, reward_seq, known)
        loss = self.action_loss_scale * act_loss + self.value_loss_scale * value_loss
        return loss

    def ema_step(self, enc, target):
        decay = 0.98
        enc_sd = enc.state_dict()
        ema_sd = target.state_dict()
        for k, v_ema in ema_sd.items():
            v = enc_sd[k]
            if v_ema.dtype.is_floating_point:
                v_ema.mul_(decay).add_(v, alpha=1.0 - decay)
            else:
                v_ema.copy_(v)  # e.g., buffer counters
        target.load_state_dict(ema_sd, strict=True)


class PokeJEPA(PokeModel):
    def __init__(self, num_input_dim: int, 
                        vocab: dict,
                        vocab_size: int,
                        hidden_dim: int, 
                        dropout,
                        n_head,
                        n_transformer_layers,
                        predictor_heads,
                        transformer_hidden_dim_mult,
                        token_layers,
                        use_jepa_loss,
                        use_ema,
                        use_advantage_weight,
                        binary_weight,
                        expectile_loss,
                        turn_dropout,
                        text_dropout,
                        device = None,
                        *args,
                        **kwargs):

        super(PokeJEPA, self).__init__(
                        num_input_dim = num_input_dim, 
                        vocab = vocab,
                        vocab_size = vocab_size,
                        hidden_dim = hidden_dim, 
                        device = device,
                        dropout = dropout, 
                        n_head = n_head,
                        predictor_heads = predictor_heads,
                        n_transformer_layers = n_transformer_layers,
                        transformer_hidden_dim_mult = transformer_hidden_dim_mult,
                        token_layers = token_layers,
                        turn_dropout = turn_dropout,
                        text_dropout = text_dropout,
                        )

        self.encoding_transform = nn.Sequential(
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            nn.LayerNorm(hidden_dim, elementwise_affine=False),
        )

        
        self.predictor = Predictor(vocab_size = vocab_size, hidden_dim = hidden_dim, predictor_heads = predictor_heads)
        self.invariance_weight = 25.0
        self.variance_weight = 25.0
        self.covariance_weight = 1.0

        
        self.jepa_loss_scale = 1/(self.invariance_weight + self.variance_weight + self.covariance_weight)
        self.jepa_loss_scale /= 0.5


        self.use_jepa_loss = use_jepa_loss
        self.use_ema = use_ema
        self.use_advantage_weight = use_advantage_weight
        self.binary_weight = binary_weight
        self.expectile_loss = expectile_loss
        if self.use_ema:
            self.ema_encoder = copy.deepcopy(self.encoder).eval()
            for p in self.ema_encoder.parameters():
                p.requires_grad_(False)
            self.ema_encoding_transform = copy.deepcopy(self.encoding_transform).eval()
            for p in self.ema_encoding_transform.parameters():
                p.requires_grad_(False)
        self.device = device
        self.to(device)

    def full_encoding(self, input):
        if self.use_ema:
            enc = self.ema_encoder(input)
            enc = self.ema_encoding_transform(enc)
        else:
            enc = self.encoder(input)
            enc = self.encoding_transform(enc)
        return enc

    def next_step(self):
        if self.use_ema:
            self.ema_step(self.encoder, self.ema_encoder)
            self.ema_step(self.encoding_transform, self.ema_encoding_transform)
        self.ema_step(self.value_head, self.value_ema)

    def compute_jepa_loss(self, state, action, next_state,
                        gamma: float = 1.0,
                        eps: float = 1e-4):
        valid = (next_state[0].sum(dim=2) != 0).flatten()

        prediction, prediction_logvar = self.predictor(state, action)

        with torch.no_grad():
            target = self.full_encoding(next_state)
        target = target.detach()

        B, S, H, D = prediction.shape
        state = state.reshape(B*S, D)
        prediction = prediction.reshape(B*S, H, D)
        prediction_logvar = prediction_logvar.reshape(B*S, H, D)
        target = target.reshape(B*S, D)


        state = state[valid]
        prediction = prediction[valid]
        prediction_logvar = prediction_logvar[valid]
        target = target[valid]

        prediction_var = prediction_logvar.exp() 

        target_expanded = target[:, None, :].expand_as(prediction)
        head_losses = gaussian_nll_loss(prediction, target_expanded, prediction_var, reduction='none', full = True)
        nll_per_head = head_losses.mean(dim=-1) 
        best_loss, best_idx = torch.min(nll_per_head, dim=1)

        inv = best_loss.mean()

        # head diversity losses
        head_var = torch.sqrt(prediction.var(dim=1, unbiased=False) +eps)
        lam_var = 1
        head_var = relu(gamma - head_var).mean()

        #state = state[torch.arange(state.size(0)), best_idx]  # [N, D]
        state_c = state  - state .mean(dim=0, keepdim=True)
        target_c = target     - target.mean(dim=0,     keepdim=True)

        std_state = torch.sqrt(state_c.var(dim=0, unbiased=False) + eps)
        std_tgt  = torch.sqrt(target_c.var(dim=0, unbiased=False) + eps)
        var = relu(gamma - std_state).mean() #+ relu(gamma - std_tgt).mean()


        # covariance 
        N = state_c.size(0)
        #D = state_c.size(1)
        if N > 1:
            cov_pred = (state_c.T @ state_c) / (N - 1)   # [D, D]
            cov_tgt  = (target_c.T  @ target_c)  / (N - 1)
            cov_sum_pred = self._off_diagonal(cov_pred).pow(2).mean()
            cov_sum_tgt  = self._off_diagonal(cov_tgt).pow(2).sum()
            cov = cov_sum_pred
        else:
            cov = prediction.new_tensor(0.0)

        loss = (self.invariance_weight * inv +
                self.variance_weight   * var +
                self.covariance_weight * cov +
                lam_var * head_var)

        stats = {
            "inv": inv.detach(),
            "var": var.detach(),
            "cov": cov.detach(),
            "head_var": head_var.detach(),
            "std_enc": std_state.mean().detach(),
            "std_tgt": std_tgt.mean().detach(),
            "num_valid": torch.tensor(N),
        }
        return loss, stats

    @torch.no_grad()
    def _off_diagonal(self, x: torch.Tensor) -> torch.Tensor:
        # returns a flat view of off-diagonal elements of a square matrix
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def forward(self, turns, actions, unpadded_legal, act_indizes):
        encoding = self.encoder(turns)
        ema_encoding = self.ema_encoder(turns)
        
        action_embed = self.embed_actions(actions)
        
        
        policy = self.policy_head(encoding, action_embed, unpadded_legal)
        value = self.value_head(encoding, action_embed, unpadded_legal).squeeze()
        ema_value = self.value_ema(ema_encoding, action_embed, unpadded_legal).squeeze()
        B,S,A = value.shape
        value = value.reshape(B*S,A)
        act_indizes = act_indizes.reshape(B*S)

        value_played = value[torch.arange(B*S),act_indizes].reshape(B,S)
        value = value.reshape(B,S,A)

        pi = torch.softmax(policy, dim = 2)
        pi = pi*unpadded_legal
        row_sum = pi.sum(dim = -1, keepdim = True)
        pi = torch.where(row_sum > 0, pi/row_sum, torch.zeros_like(pi))
        avg_value = (ema_value.detach() * pi).sum(dim=-1)


        return (policy, avg_value, value_played), self.encoding_transform(encoding), encoding

    def get_next_q_values(self, turns, actions, unpadded_legal):
        with torch.no_grad():
            if self.use_ema:
                encoding = self.ema_encoder(turns)
            else:
                encoding = self.encoder(turns)
            
            action_embed = self.embed_actions(actions)

            policy = self.policy_head(encoding, action_embed, unpadded_legal)
            pi = torch.softmax(policy, dim = 2)
            pi = pi*unpadded_legal
            row_sum = pi.sum(dim = -1, keepdim = True)
            pi = torch.where(row_sum > 0, pi/row_sum, torch.zeros_like(pi))
            value = self.value_ema(encoding, action_embed, unpadded_legal).squeeze()
            avg_value = (value * pi).sum(dim=-1)
        return avg_value[:,1:]

    def compute_q_loss(self, 
                        q_values, 
                        reward_seq,
                        next_q_values,
                        unpadded_turns, 
                        gamma = 0.99):
        q_next = torch.zeros_like(q_values)
        q_next[:,:-1] = next_q_values
        done = unpadded_turns.sum(dim=1)-1
        q_next[torch.arange(q_next.size(0)), done] = 0
                    

        q_targets = reward_seq + gamma*q_next


        q_values = q_values.view(-1)
        q_targets = q_targets.view(-1)
        unpadded_turns = unpadded_turns.view(-1)

        q_values = q_values[unpadded_turns]
        q_targets = q_targets[unpadded_turns]
        loss = mse_loss(q_values, q_targets)
        return loss
        
    def compute_loss(self, turn, action_inputs, reward_seq, known, next_turn, l = 10):
        action, legal, act_indizes = action_inputs
        unpadded_legal = legal[0] != 0
        unpadded_turns = (unpadded_legal.sum(dim=-1) != 0)

        # get predictions
        (action_logits, avg_values, value_played), jepa_encoding, encoding = self.forward(turn, legal, unpadded_legal, act_indizes)
        next_q_values = self.get_next_q_values(turn, legal, unpadded_legal)

        q_bonus = avg_values[unpadded_turns].mean()

        # compute value loss
       # value_loss, values = compute_value_loss(values, reward_seq, known, use_expectile_loss = self.expectile_loss)

        value_loss = self.compute_q_loss(value_played, 
                                        reward_seq,
                                        next_q_values,
                                        unpadded_turns)
        
        # compute action loss
        if self.use_advantage_weight:
            with torch.no_grad():
                advantages = value_played.detach() - avg_values.detach()
                if self.binary_weight:
                    weights = (advantages >= 0).float()
                else:
                    advantages = (advantages - advantages.mean())/(advantages.std()+1e-6)
                    weights = torch.exp(advantages)
            ce_loss, top_1, top_2 = compute_action_loss(action_logits, act_indizes, known, weights = weights)

        else:
            ce_loss, top_1, top_2 = compute_action_loss(action_logits, act_indizes, known)

        act_loss = ce_loss - l*q_bonus


        # compute jepa loss
        jepa_loss, stats = self.compute_jepa_loss(jepa_encoding, action, next_turn)


        loss = self.action_loss_scale * act_loss + self.value_loss_scale * value_loss 
        if self.use_jepa_loss:
            loss = loss +  self.jepa_loss_scale * jepa_loss

        stats["act"] = act_loss
        stats["val"] = value_loss
        stats["jepa"] = jepa_loss
        return loss, stats, top_1, top_2

    def get_next_states(self, state = None, encoded_state = None):
        assert (state != None or encoded_state != None)
        actions = torch.arange(9, device = self.device, dtype = torch.long)

        if encoded_state is None:
            encoded_state = self.full_encoding(state)
            encoded_state = encoded_state[:,-1,:]
            encoded_state = encoded_state.repeat(1,9,1)
        next_states = self.predict(encoded_state, actions.view(1,-1).repeat(encoded_state.size(0),1))
        next_values = self.value_head(next_states)
        return next_states, next_values.squeeze(-1)


class PokeJEPASingle(PokeJEPA):
    def __init__(self, num_input_dim: int, 
                        vocab: dict,
                        vocab_size: int,
                        hidden_dim: int, 
                        dropout,
                        n_head,
                        n_transformer_layers,
                        transformer_hidden_dim_mult,
                        token_layers,
                        use_jepa_loss,
                        use_ema,
                        use_advantage_weight,
                        binary_weight,
                        expectile_loss,
                        turn_dropout,
                        text_dropout,
                        device = None,
                        *args,
                        **kwargs):

        super(PokeJEPASingle, self).__init__(
                        num_input_dim = num_input_dim, 
                        vocab = vocab,
                        vocab_size = vocab_size,
                        hidden_dim = hidden_dim, 
                        device = device,
                        dropout = dropout, 
                        n_head = n_head,
                        n_transformer_layers = n_transformer_layers,
                        transformer_hidden_dim_mult = transformer_hidden_dim_mult,
                        token_layers = token_layers,
                        use_jepa_loss = use_jepa_loss,
                        use_ema = use_ema,
                        use_advantage_weight = use_advantage_weight,
                        binary_weight = binary_weight,
                        expectile_loss = expectile_loss,
                        turn_dropout = turn_dropout,
                        text_dropout = text_dropout,
                        *args,
                        **kwargs
                        )




    def compute_loss(self, turn, next_turn, actions, rewards):
        nums, texts, move_opts, switch_opts, switch_move_opts, act_mask = turn
        next_nums, next_texts, next_move_opts, next_switch_opts, next_switch_move_opts, next_act_mask = next_turn

