
import os
os.environ["METAMON_CACHE_DIR"] = "data/"
from metamon.env import  PokeAgentLadder, get_metamon_teams, BattleAgainstBaseline, TeamSet
from metamon.baselines import get_baseline
from collections import defaultdict

import torch
from torch.nn.utils.rnn import pad_sequence

from bc_models import obs_space, reward_fn, action_space, PokeModel, PokeJEPA
from bc_jepa import BCTrainer
from bc_utils import turn_to_actions, move_to_opts
import json
import random
import numpy as np

class WeightedTeamSet(TeamSet):
    def __init__(self, team_file_dir: str, battle_format: str):
        super().__init__(team_file_dir = team_file_dir, battle_format=battle_format)

    def set_stats(self, stats):
        self.stats = stats

    def yield_team(self):
        team_probs = {f"data/teams/competitive/{gen}/{k}": np.mean(v+[1]) for k, v in sorted(self.stats.items(), key=lambda item: np.mean(item[1]))}
        team_probs = {k:v**5 for k,v in team_probs.items()}

        for attempt in range(100):
            file = random.choices(population = list(team_probs.keys()), weights = list(team_probs.values()), k = 1)[0]
            #file = max(team_probs, key=team_probs.get)
            self._most_recent_team_file = file
            with open(file, "r") as f:
                team_data = f.read()
            # check team
            candidate_team = self.join_team(self.parse_showdown_team(team_data))
            if not self.block_team(candidate_team):
                return candidate_team
            if attempt % 10 == 0:
                warnings.warn(f"Failed to find valid team after {attempt + 1} attempts")
        raise RuntimeError(f"Could not find valid team after 100 attempts")


def load_team_stats(gen):
    filename = f"team_stats_{gen}.json"
    if os.path.exists(filename):
        with open(filename, "r") as f:
            data = json.load(f)
            return defaultdict(list, data)
    return defaultdict(list)

def save_team_stats(stats, gen):
    filename = f"team_stats_{gen}.json"
    with open(filename, "w") as f:
        json.dump(stats, f)

def process_obs(vocab, obs, moves):
    num_obs = obs["numbers"]
    text_obs = obs["text"]

    text_obs = [vocab[t] for t in text_obs.item().split(" ")]


    legal_moves = []
    legal_auxs = []
    legal_nums = []
    move_indizes = []

    for m in moves:
        move_tokens, aux_tokens, nums, index = move_to_opts(vocab, m, return_index = True)
        legal_moves.append(move_tokens)
        legal_auxs.append(torch.Tensor(aux_tokens))
        padded_nums = torch.zeros(7)
        nums = torch.Tensor(nums)
        padded_nums[:nums.size(0)] = nums
        legal_nums.append(padded_nums)
        move_indizes.append(index)

    return (torch.Tensor(num_obs), torch.Tensor(text_obs).long()), (torch.Tensor(legal_moves).long(), pad_sequence(legal_auxs, batch_first = True).long(), pad_sequence(legal_nums, batch_first = True)), [m[0][0] for m in moves], move_indizes



def select_move(state_seq, act_opts, alpha = 0.3, temp = 0.1, sample = True):
    num_seq = torch.stack(state_seq[0]).unsqueeze(0).to(model.device)
    text_seq = torch.stack(state_seq[1]).unsqueeze(0).to(model.device)

    H = model.encoder((num_seq, text_seq))
    h_last = H[0,-1,:].unsqueeze(0).unsqueeze(0)

    full_moves, full_auxs, full_move_nums = act_opts
    last_moves = full_moves[-1].view(1,1,-1).to(model.device)
    last_auxs = full_auxs[-1].unsqueeze(0).unsqueeze(0).to(model.device)
    last_move_nums = full_move_nums[-1].unsqueeze(0).unsqueeze(0).to(model.device)
    unpadded_legal = (last_moves != 0)
    move_embed = model.embed_actions((last_moves, last_auxs, last_move_nums))

    

    policy = model.policy_head(h_last, move_embed, unpadded_legal)
    value = model.value_head(h_last, move_embed, unpadded_legal).squeeze(-1)
    logits = policy[0,-1,:]
    q_values = value[0,-1,:]


    combined_score = (1-alpha)*logits + (alpha)*q_values


    if sample:
        probs = torch.softmax(combined_score/temp, dim=-1)
        action = torch.multinomial(probs, 1)
    else:
        action = torch.argmax(combined_score)
    return action

def make_local_env():
    return BattleAgainstBaseline(
        battle_format=gen,
        opponent_type = get_baseline("BaseRNN"),
        team_set = team_set,
        observation_space=obs_space,
        action_space=action_space,
        reward_function=reward_fn,
        battle_backend="metamon",
    )

def make_ladder_env(num_games):
    return PokeAgentLadder(
        battle_format=gen,
        player_username ="PAC-GCOGS",
        player_password ="?gcog-2025?",
        num_battles=num_games,
        player_team_set=team_set,
        observation_space=obs_space,
        action_space=action_space,
        reward_function=reward_fn,
    )

def main(alpha = 0.5, temp = 0.2, verbose = False, num_games = 10):
    obs, info = env.reset()
    wins = 0
    for _ in range(num_games):
        try:
            chosen_team = team_set.most_recent_team_file.split('/')[-1]
            done = False
            full_num_seq = []
            full_text_seq = []
            full_moves = []
            full_auxs = []
            full_move_nums = []
            while not done:
                (num_seq, text_seq), (moves, auxs, move_nums), text_moves, move_indizes = process_obs(vocab, obs, info["legal_actions"])
                full_num_seq.append(num_seq)
                full_text_seq.append(text_seq)
                full_moves.append(moves)
                full_auxs.append(auxs)
                full_move_nums.append(move_nums)

                logit_argmax = select_move((full_num_seq, full_text_seq), (full_moves, full_auxs, full_move_nums), alpha = alpha, temp = temp)
                if verbose:
                    print(f"Played {text_moves[logit_argmax]}")
                env_action = move_indizes[logit_argmax]
                obs, reward, done, _, info = env.step(env_action)
        except Exception as e:
            print(e)
        if info.get("won", False):
            wins += 1            
            team_stats[chosen_team].append(1)
        else:
            team_stats[chosen_team].append(0)
        
        if log_stats:
            save_team_stats(team_stats)
        obs, info = env.reset()

    wr = wins/num_games
    print(f"Eval WR over {num_games} ladder games: {wr:.3f}")
    return wr

    

def optimise_temp(num_games = 100):
    results = {}
    for alpha in np.linspace(0.01,0.3,10):
        res = main(temp = alpha, num_games = num_games)
        results[alpha] = res
    print(results)

def optimise_alpha(num_games = 100):
    results = {}
    for alpha in np.linspace(0.0,0.5,10):
        res = main(alpha = alpha, temp = temp, num_games = num_games)
        results[alpha] = res
    print(results)


gen = "gen1ou"
path = "runs/bigbiggen1"
model_path = f"{path}/bc_model_wip.pt"
config = json.load(open(f"{path}/config.json"))
device = "cuda:0" if torch.cuda.is_available() else "cpu"


team_set = get_metamon_teams(gen, "competitive", set_type = WeightedTeamSet)
team_stats = load_team_stats(gen)
team_set.set_stats(team_stats)



trainer = BCTrainer(formats=[gen])
vocab = trainer.vocab

model = PokeJEPA(**config,
    vocab = vocab,
    device = device,
)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.to(device)
model.eval()
model.encoder.turn_dropout = 0.0
model.encoder.text_dropout = 0.0

temp = 0.01
alpha = 0.0

if False:
    env = make_local_env()
    log_stats = False
    optimise_alpha(num_games = 200)
    #optimise_temp(num_games = 25)
else:
    games = 100
    env = make_ladder_env(num_games = games)
    log_stats = True
    main(alpha = alpha, temp = temp, num_games = games)



