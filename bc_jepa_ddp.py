import os
os.environ["METAMON_CACHE_DIR"] = "data/"

import torch
import torch.nn.functional as F

import torch.distributed as dist
from contextlib import nullcontext
from torch.utils.data.distributed import DistributedSampler
from contextlib import contextmanager
from torch.utils.data import DataLoader
from bc_models import PokeDataset, PokeModel, PokeJEPA
import numpy as np
from torch.nn.utils.rnn import pad_sequence
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from datetime import datetime
import json
from collections import defaultdict
from torchinfo import summary

def setup_dist():
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def cleanup_dist():
    if dist.is_initialized():
        dist.destroy_process_group()

def is_main():
    return (not dist.is_initialized()) or dist.get_rank() == 0


@contextmanager
def maybe_distributed():
    try:
        setup_dist()
        yield
    finally:
        cleanup_dist()

def all_reduce_mean(t: torch.Tensor):
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= dist.get_world_size()
    return t



def collate_fn(batch):
    max_len = 300
    batch_size = len(batch)
    num_seqs = []
    text_seqs = []
    next_num_seqs = []
    next_text_seqs = []
    move_seqs = []
    move_aux_seqs = []
    move_num_seqs = []
    # move_opt_seqs = []
    # switch_opt_seqs = []
    # switch_move_options_seqs = []
    # mask_seqs = []
    legal_seqs = []
    legal_aux_seqs = []
    legal_num_seqs = []
    move_indizes = []
    rewards_seqs = []
    done_seqs = []
    known = []
    gamma = 1
    max_legal_moves = 13


    for (num_seq, text_seq), (move_seq, legal_moves), reward_seq, done_seq in batch:
        # if max([len(l) for l in move_opts]) < 4:
        #     continue
        
        #shift for next state
        next_num_seq = torch.from_numpy(num_seq[1:,:]).float()
        next_text_seq = torch.from_numpy(text_seq[1:,:])
        num_seq = torch.from_numpy(num_seq[:-1,:])
        text_seq = torch.from_numpy(text_seq[:-1,:])


        moves, move_auxs, move_nums = zip(*move_seq)
        move_seq = torch.Tensor(moves).long()
        move_aux_seq = pad_sequence([torch.Tensor(a).long() for a in move_auxs], batch_first = True, padding_value = 0)
        if move_aux_seq.size(1) < 7:
            move_aux_seq = torch.concat((move_aux_seq, torch.zeros(move_aux_seq.size(0),7-move_aux_seq.size(1))), dim = 1).long()
        move_num_seq = pad_sequence([torch.from_numpy(n) for n in move_nums], batch_first = True, padding_value = 0)
        if move_num_seq.size(1) < 7:
            move_num_seq = torch.concat((move_num_seq, torch.zeros(move_num_seq.size(0),7-move_num_seq.size(1))), dim = 1).long()
        
           
        # move_opts = move_opts[:-1]
        # switch_opts = switch_opts[:-1]
        # switch_move_options = switch_move_options[:-1]

        assert num_seq.size(0) == text_seq.size(0) == move_seq.size(0) == len(legal_moves) == reward_seq.size
        
        # ret = 0.0
        # disc = np.zeros_like(reward_seq, dtype=np.float32)
        # for t in range(len(reward_seq)-1, -1, -1):
        #     ret = max(reward_seq[t],0) + gamma * ret
        #     disc[t] = ret
        # reward_seq = torch.from_numpy(disc)
        reward_seq = torch.Tensor(reward_seq)/100

        played_move = move_seq != 0
        
        legal_seq = []
        legal_aux_seq = []
        legal_num_seq = []
        for turn in legal_moves:
            if not turn:
                legal_seq.append(torch.zeros(1))
                legal_aux_seq.append(torch.zeros(7))
                legal_num_seq.append(torch.zeros(7))
                continue
            try:
                legal, legal_move_auxs, turn_nums = zip(*turn)
            except:
                legal, legal_move_auxs, turn_nums = [0], [0], np.array([0])
            legal_seq.append(torch.Tensor(legal).long())

            legal_aux_turn = pad_sequence([torch.Tensor(m).long() for m in legal_move_auxs], batch_first = True, padding_value = 0)
            if legal_aux_turn.size(1) < 7:
                legal_aux_turn = torch.concat((legal_aux_turn, torch.zeros(legal_aux_turn.size(0),7-legal_aux_turn.size(1))), dim = 1).long()
            legal_aux_seq.append(legal_aux_turn)

            legal_aux_num = pad_sequence([torch.from_numpy(n) for n in turn_nums], batch_first = True, padding_value = 0)
            if legal_aux_num.size(1) < 7:
                legal_aux_num = torch.concat((legal_aux_num, torch.zeros(legal_aux_num.size(0),7-legal_aux_num.size(1))), dim = 1).long()
            legal_num_seq.append(legal_aux_num)

        turn_legal_moves = pad_sequence(legal_seq, batch_first = True, padding_value = 0)
        turn_legal_aux = pad_sequence(legal_aux_seq, batch_first = True, padding_value = 0)
        turn_legal_nums = pad_sequence(legal_num_seq, batch_first = True, padding_value = 0)
        
        if turn_legal_moves.size(1) < max_legal_moves:
            turn_legal_moves = torch.concat((turn_legal_moves, torch.zeros(turn_legal_moves.size(0),max_legal_moves-turn_legal_moves.size(1))), dim = 1).long()
        if turn_legal_aux.size(1) < max_legal_moves:
            turn_legal_aux = torch.concat((turn_legal_aux, torch.zeros(turn_legal_aux.size(0),max_legal_moves-turn_legal_aux.size(1),turn_legal_aux.size(2))), dim = 1).long()
        if turn_legal_nums.size(1) < max_legal_moves:
            turn_legal_nums = torch.concat((turn_legal_nums, torch.zeros(turn_legal_nums.size(0),max_legal_moves-turn_legal_nums.size(1),turn_legal_nums.size(2))), dim = 1)
        legal_seqs.append(turn_legal_moves)
        legal_aux_seqs.append(turn_legal_aux)
        legal_num_seqs.append(turn_legal_nums)

        # get index of played action for later CE
        move_matches = (turn_legal_moves == move_seq[:, None])
        aux_matches = (turn_legal_aux == move_aux_seq[:,None,:]).all(dim=-1)
        matches = move_matches & aux_matches
        assert (matches.sum(dim=1)[played_move] == 1).all()
        col_idx = torch.where(
            played_move,
            matches.float().argmax(dim=1),              
            torch.full((matches.size(0),), -1, dtype=torch.long)
        )

        #mask_seq = torch.from_numpy(mask_seq[:-1,:]).long()
        done_seq = torch.from_numpy(done_seq).bool()

        # move_opt_seqs.append(pad_sequence([torch.Tensor(mo).long() for mo in move_opts], batch_first = True, padding_value = 0))
        # switch_opt_seqs.append(pad_sequence([torch.Tensor(so).long() for so in switch_opts], batch_first = True, padding_value = 0))
        # switch_move_tensor = [torch.Tensor(smo).long() if smo else torch.zeros((1,4)) for smo in switch_move_options]
        # switch_move_options_seqs.append(pad_sequence(switch_move_tensor, batch_first = True, padding_value = 0))
        
        num_seqs.append(num_seq)
        text_seqs.append(text_seq)
        next_num_seqs.append(next_num_seq)
        next_text_seqs.append(next_text_seq)

        move_seqs.append(move_seq)
        move_aux_seqs.append(move_aux_seq)
        move_num_seqs.append(move_num_seq)
        move_indizes.append(col_idx)
        #mask_seqs.append(mask_seq)
        rewards_seqs.append(reward_seq)
        done_seqs.append(done_seq)



    num_seqs = pad_sequence(num_seqs, batch_first = True)[:,:max_len]
    next_num_seqs = pad_sequence(next_num_seqs, batch_first = True)[:,:max_len]
    text_seqs = pad_sequence(text_seqs, batch_first = True)[:,:max_len]
    next_text_seqs = pad_sequence(next_text_seqs, batch_first = True)[:,:max_len]
    move_seqs = pad_sequence(move_seqs, batch_first = True, padding_value = 0)[:,:max_len]
    move_aux_seqs = pad_sequence(move_aux_seqs, batch_first = True, padding_value = 0)[:,:max_len]
    move_num_seqs = pad_sequence(move_num_seqs, batch_first = True, padding_value = 0)[:,:max_len]
    move_indizes = pad_sequence(move_indizes, batch_first = True, padding_value = -1)[:,:max_len]
    # move_opt_seqs = pad_sequence(move_opt_seqs, batch_first = True, padding_value = 0)[:,:max_len]
    # switch_opt_seqs = pad_sequence(switch_opt_seqs, batch_first = True, padding_value = 0)[:,:max_len]
    # switch_move_options_seqs = pad_sequence(switch_move_options_seqs, batch_first = True, padding_value = 0)[:,:max_len]
    #mask_seqs = pad_sequence(mask_seqs, batch_first = True)[:,:max_len]
    legal_seqs = pad_sequence(legal_seqs, batch_first = True, padding_value = 0)[:, :max_len]
    legal_aux_seqs = pad_sequence(legal_aux_seqs, batch_first = True, padding_value = 0)[:, :max_len]
    legal_num_seqs = pad_sequence(legal_num_seqs, batch_first = True, padding_value = 0)[:, :max_len]
    rewards_seqs = pad_sequence(rewards_seqs, batch_first = True)[:,:max_len]
    done_seqs = pad_sequence(done_seqs, batch_first = True)[:,:max_len]

    known = move_seqs != 0

    return (num_seqs, text_seqs), ((move_seqs, move_aux_seqs, move_num_seqs), (legal_seqs, legal_aux_seqs, legal_num_seqs), move_indizes), rewards_seqs, done_seqs, known, (next_num_seqs, next_text_seqs)


class BCTrainer:
    def __init__(self, formats: list, max_size = None):
        full_dataset = PokeDataset(formats, max_size = max_size)
        full_dataset._create_vocab()
        self.num_features = full_dataset.num_features
        self.vocab = full_dataset.vocab
        self.vocab_size = full_dataset.vocab_size


        train_dataset, test_dataset = torch.utils.data.random_split(full_dataset, [0.9, 0.1])
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.model = None
        self.optimizer = None



    def _core(self):
        # unwrap DDP (and keep plain model unchanged)
        return getattr(self.model, "module", self.model)

    def set_model(self, model: PokeModel):
        self.model = model
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=(3e-4)/3)
    
    def get_datasets(self):
        return self.train_dataset, self.test_dataset

    def get_dataloaders(self, batch_size: int):
        train, test = self.get_datasets()
        num_workers = 1
        prefetch_factor = 2
        pin_memory = True
        persistent_workers = True

        if dist.is_initialized():
            train_sampler = DistributedSampler(train, shuffle=True, drop_last=False)
            test_sampler  = DistributedSampler(test,  shuffle=False, drop_last=False)
            shuffle_train = False
            shuffle_test  = False

        else:
            train_sampler = None
            test_sampler  = None
            shuffle_train = True
            shuffle_test  = False

        train_loader =  DataLoader(train, 
                            batch_size=batch_size, 
                            shuffle=shuffle_train, 
                            sampler = train_sampler,
                            collate_fn = collate_fn,
                            num_workers = num_workers,
                            persistent_workers = persistent_workers,
                            pin_memory = pin_memory,
                            prefetch_factor = prefetch_factor,
                            drop_last = True)
        test_loader =  DataLoader(test, 
                            batch_size=batch_size, 
                            shuffle=shuffle_test, 
                            sampler = test_sampler,
                            collate_fn = collate_fn,
                            num_workers = num_workers,
                            persistent_workers = persistent_workers,
                            pin_memory = pin_memory,
                            prefetch_factor = prefetch_factor,
                            drop_last = True)
        return train_loader, test_loader

    def train(self, epochs: int, batch_size: int):
        lowest_test_loss = 100
        best_epoch = None
        early_stopping = 5
        no_improvement = 0
        core = self._core()

        
        with open(f"{run_dir}/stats.txt", "a") as f:
            f.write(f"Epoch | full | top1 | top2| act | val | jepa | inv | head_var | cov | var | std_tgt | str_pred \n")
        
        for epoch in range(epochs):
            train_loader, test_loader = self.get_dataloaders(batch_size)
            if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            self.model.train()
            train_losses = []
            train_partial_losses = defaultdict(list)
            test_losses = []
            test_partial_losses = defaultdict(list)
            i = 0
            for (num_seq, text_seq), ((act_seq, act_aux_seq, act_num_seq), (legal_seqs, legal_aux_seqs, legal_num_seqs), act_indizes), reward_seq, done_seq, known, (next_num_seq, next_text_seq) in tqdm(train_loader, disable = not is_main()):
                num_seq       = num_seq.to(device, non_blocking=True)
                text_seq      = text_seq.to(device, non_blocking=True)
                act_seq       = act_seq.to(device, non_blocking=True)
                act_aux_seq       = act_aux_seq.to(device, non_blocking=True)
                act_num_seq       = act_num_seq.to(device, non_blocking=True)
                legal_seqs    = legal_seqs.to(device, non_blocking = True)
                legal_aux_seqs    = legal_aux_seqs.to(device, non_blocking = True)
                legal_num_seqs    = legal_num_seqs.to(device, non_blocking = True)
                act_indizes   = act_indizes.to(device, non_blocking = True)
                reward_seq    = reward_seq.to(device, non_blocking=True)
                known         = known.to(device, non_blocking=True)
                next_num_seq  = next_num_seq.to(device, non_blocking=True)
                next_text_seq = next_text_seq.to(device, non_blocking=True)

                is_update = ((i + 1) % accumulation_steps) == 0
                sync_ctx = self.model.no_sync() if not is_update and dist.is_initialized() else nullcontext()
                with sync_ctx:
                    loss, stats, top_1, top_2 = core.compute_loss((num_seq, text_seq), ((act_seq, act_aux_seq, act_num_seq), (legal_seqs, legal_aux_seqs, legal_num_seqs), act_indizes), reward_seq, known, (next_num_seq, next_text_seq))
                    scaled_loss = loss / accumulation_steps
                    scaled_loss.backward()

                if is_update:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    core.next_step()
                    self.optimizer.zero_grad()
                
                train_losses.append(loss.item())
                train_partial_losses["top1"].append(top_1.item())
                train_partial_losses["top2"].append(top_2.item())
                for k,v in stats.items():
                    train_partial_losses[k].append(v.item())

                if i % 100 == 0 and is_main():
                    print(f"[Epoch {epoch}] last 100 loss: {np.mean(train_losses[-100:]):.4f}")
                    for k,v in train_partial_losses.items():
                        print(f"[Epoch {epoch}] last 100 {k}: {np.mean(v[-100:]):.4f}")
                    
                if i % 10000 == 0 and is_main():
                    self.save(f"{run_dir}/{file_name}_wip.pt")
                i += 1

            
            if (i % accumulation_steps) != 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                core.next_step()
                self.optimizer.zero_grad()
            if is_main():
                print(f"Epoch {epoch}/{epochs}, Train loss: {np.mean(train_losses):.4f}")
                with open(f"{run_dir}/stats.txt", "a") as f:
                    f.write(f"{epoch} train | {np.mean(train_losses):.4f} | {np.mean(train_partial_losses['top1']):.3f} | {np.mean(train_partial_losses['top2']):.3f} | {np.mean(train_partial_losses['act']):.3f} | {np.mean(train_partial_losses['val']):.3f} | {np.mean(train_partial_losses['jepa']):.3f} | {np.mean(train_partial_losses['inv']):.3f} | {np.mean(train_partial_losses['head_var']):.3f} | {np.mean(train_partial_losses['cov']):.3f} | {np.mean(train_partial_losses['var']):.3f} | {np.mean(train_partial_losses['std_tgt']):.3f} | {np.mean(train_partial_losses['std_enc']):.3f} \n")

            self.model.eval()
            prev_turn_dropout = core.encoder.turn_dropout
            prev_text_dropout = core.encoder.text_dropout
            core.set_dropout(0.0, 0.0)
            with torch.no_grad():
                for (num_seq, text_seq), ((act_seq, act_aux_seq, act_num_seq), (legal_seqs, legal_aux_seqs, legal_num_seqs), act_indizes), reward_seq, done_seq, known, (next_num_seq, next_text_seq) in tqdm(test_loader, disable = not is_main()):
                    num_seq       = num_seq.to(device, non_blocking=True)
                    text_seq      = text_seq.to(device, non_blocking=True)
                    act_seq       = act_seq.to(device, non_blocking=True)
                    act_aux_seq       = act_aux_seq.to(device, non_blocking=True)
                    
                    act_num_seq       = act_num_seq.to(device, non_blocking=True)
                    legal_seqs    = legal_seqs.to(device, non_blocking = True)
                    legal_aux_seqs    = legal_aux_seqs.to(device, non_blocking = True)
                    legal_num_seqs = legal_num_seqs.to(device, non_blocking = True)
                    act_indizes   = act_indizes.to(device, non_blocking = True)
                    reward_seq    = reward_seq.to(device, non_blocking=True)
                    known         = known.to(device, non_blocking=True)
                    next_num_seq  = next_num_seq.to(device, non_blocking=True)
                    next_text_seq = next_text_seq.to(device, non_blocking=True)

                    loss, stats, top_1, top_2 = core.compute_loss((num_seq, text_seq), ((act_seq, act_aux_seq, act_num_seq), (legal_seqs, legal_aux_seqs, legal_num_seqs), act_indizes), reward_seq, known, (next_num_seq, next_text_seq))
                    
                    test_losses.append(loss.item())
                    test_partial_losses["top1"].append(top_1.item())
                    test_partial_losses["top2"].append(top_2.item())
                    for s, v in stats.items():
                        test_partial_losses[s].append(v.item())
            new_loss_local = np.mean(test_losses)
            new_act_loss_local = np.mean(test_partial_losses["act"])

            loss_t = torch.tensor(new_loss_local, device=device, dtype=torch.float32)
            act_t  = torch.tensor(new_act_loss_local, device=device, dtype=torch.float32)
            loss_g = all_reduce_mean(loss_t).item()
            act_g  = all_reduce_mean(act_t).item()

            if is_main():
                print(f"Epoch {epoch}/{epochs}, Test loss: {loss_g:.4f}")
                for k,v in test_partial_losses.items():
                        print(f"[Epoch {epoch}] test {k}: {np.mean(v[-100:]):.4f}")
                with open(f"{run_dir}/stats.txt", "a") as f:
                    f.write(f"{epoch} test | {np.mean(test_losses):.4f} | {np.mean(test_partial_losses['top1']):.3f} | {np.mean(train_partial_losses['top2']):.3f} |{np.mean(test_partial_losses['act']):.3f} | {np.mean(test_partial_losses['val']):.3f} | {np.mean(test_partial_losses['jepa']):.3f} | {np.mean(test_partial_losses['inv']):.3f} | {np.mean(test_partial_losses['head_var']):.3f} |{np.mean(test_partial_losses['cov']):.3f} | {np.mean(test_partial_losses['var']):.3f} | {np.mean(test_partial_losses['std_tgt']):.3f} | {np.mean(test_partial_losses['std_enc']):.3f} \n")
            stop = torch.tensor(0, device=device)
            if is_main():
                if act_g < lowest_test_loss:
                    lowest_test_loss = act_g
                    best_epoch = epoch
                    no_improvement = 0
                    self.save(f"{run_dir}/{file_name}.pt")
                else:
                    no_improvement += 1
                    if no_improvement == early_stopping:
                        stop = torch.tensor(1, device=device)
            dist.broadcast(stop, src=0)
            if stop.item() == 1:
                break
            
            core.set_dropout(prev_turn_dropout, prev_text_dropout)
            dist.barrier(device_ids=[int(os.environ["LOCAL_RANK"])])
            if is_main():
                self.save(f"{run_dir}/{file_name}_{epoch}.pt")

    
    def save(self, name):
        if not is_main():  # prevent multiple ranks clobbering
            return
        mod = getattr(self.model, "module", self.model)  # unwrap DDP if present
        orig = getattr(mod, "_orig_mod", mod)            # unwrap torch.compile if present
        torch.save(orig.state_dict(), name)


file_name = "bc_model"
run_name = "found_large"
max_size = None
if not run_name:
    cur_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"runs/{cur_time}/"
else:
    run_dir = f"runs/{run_name}"
os.makedirs(run_dir, exist_ok = True)
resume_training = "runs/found_large/bc_model_wip.pt"
#resume_training = None



if __name__ == "__main__":
    with maybe_distributed():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        all_formats = ["gen1nu", "gen1ubers", "gen1uu",  "gen1ou",
                    "gen2nu", "gen2ubers", "gen2uu",  "gen2ou",
                    "gen3nu", "gen3ubers", "gen3uu",  "gen3ou",
                    "gen4nu", "gen4ubers", "gen4uu",  "gen4ou",
                    "gen9ou"
                    ]
        gen_1_all = ["gen1ou", "gen1ubers", "gen1uu", "gen1nu"]
        gen_1_ou = ["gen1ou"]
        trainer = BCTrainer(formats=all_formats, max_size = max_size) 

        
        target_batch_size = 128
        per_gpu_batch_size = 8
        num_gpus = dist.get_world_size()

        accumulation_steps = max(int(target_batch_size/(per_gpu_batch_size * num_gpus)),1)

        config = {
            "num_input_dim" : trainer.num_features,
            "vocab_size": trainer.vocab_size,
            "hidden_dim": 512,
            "dropout" : 0.1,
            "batch_size": per_gpu_batch_size,
            "n_transformer_layers" : 12,
            "transformer_hidden_dim_mult" : 4,
            "predictor_heads": 8,
            "token_layers": 3,
            "use_jepa_loss": True,
            "use_ema": True,
            "use_advantage_weight": True,
            "binary_weight": True,
            "expectile_loss": False,
            "turn_dropout" : 0.0,
            "text_dropout" : 0.0,
        }
        config["n_head"] = int(config["hidden_dim"]/64)
        
        
        plain_model = PokeJEPA(
            **config, 
            vocab=trainer.vocab,
            device = device
        )
        if resume_training:
            plain_model.load_state_dict(torch.load(resume_training, map_location="cpu"))
        if is_main():
            summary(model = plain_model)
            print(f"Using {accumulation_steps} gradient accumualtions")
            
            with open(f"{run_dir}/config.json", "w") as f:
                json.dump(config, f)


        plain_model = torch.compile(plain_model)
        model = DDP(plain_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        trainer.set_model(model)
        trainer.train(epochs=1000, batch_size=config["batch_size"])

                    