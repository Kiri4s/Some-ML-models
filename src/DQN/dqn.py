import time
import random
from pathlib import Path
from base64 import b64encode

import fire
from ale_py import ALEInterface
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import trange
from IPython.display import clear_output
from moviepy import VideoFileClip, concatenate_videoclips
from torch.utils.tensorboard import SummaryWriter
from typing import Protocol, Optional, Tuple, Union

from replay_buffer import ReplayBuffer
from atari_wrappers import FireResetEnv, EpisodicLifeEnv
from utils import linear_decay, is_enough_ram


ENV_NAME = "ALE/Breakout-v5"
MAX_UINT_8 = 2 ** 8 - 1
N_FRAMES_STACKED = 4

def wait_for_keyboard_interrupt() -> None:
    """
    Waits for a keyboard interrupt (Ctrl+C) to stop execution.
    """
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass

def make_basic_env() -> gym.Env:
    """
    Creates the basic Atari environment without any wrappers.

    Returns:
        gym.Env: The basic Atari environment.
    """
    return gym.make(ENV_NAME, render_mode="rgb_array")

def apply_gray_scale_wrap(env: gym.Env) -> gym.Env:
    """
    Applies grayscale preprocessing to the environment.

    Args:
        env (gym.Env): The environment to wrap.

    Returns:
        gym.Env: The wrapped environment with grayscale preprocessing.
    """
    env = gym.wrappers.AtariPreprocessing(
        env,
        noop_max=0,
        frame_skip=1,
        terminal_on_life_loss=False,
        screen_size=84
    )
    return env

def apply_atary_specific_wrap(env: gym.Env) -> gym.Env:
    """
    Applies Atari-specific wrappers to the environment, such as EpisodicLifeEnv and FireResetEnv.

    Args:
        env (gym.Env): The environment to wrap.

    Returns:
        gym.Env: The wrapped environment with Atari-specific wrappers.
    """
    env = EpisodicLifeEnv(env)
    env = FireResetEnv(env)
    return env

def make_final_env(apply_frame_stack: bool = True) -> gym.Env:
    """
    Builds the final environment with all wrappers applied.

    Args:
        apply_frame_stack (bool): Whether to apply frame stacking. Defaults to True.

    Returns:
        gym.Env: The fully wrapped environment.
    """
    env = make_basic_env()
    env = apply_gray_scale_wrap(env)
    env = apply_atary_specific_wrap(env)
    if apply_frame_stack:
        env = gym.wrappers.FrameStackObservation(env, N_FRAMES_STACKED)
    return env

class ConvBackbone(nn.Sequential):
    """
    The convolutional backbone of the DQN model.

    Args:
        c_in (int): Number of input channels. Defaults to N_FRAMES_STACKED.
    """
    def __init__(self, c_in: int = N_FRAMES_STACKED) -> None:
        super().__init__(
            nn.Conv2d(4, 8, 3, padding=1),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3),
            nn.Flatten(),
        )

class DuelingDqnHead(nn.Module):
    """
    Implements the Dueling DQN architecture.

    Args:
        n_actions (int): Number of actions.
        inp_size (int): Input size. Defaults to 64 * 7 * 7.
        hidden_size (int): Hidden layer size. Defaults to 512.
    """
    def __init__(self, n_actions, inp_size=64 * 7 * 7, hidden_size=512) -> None:
        super().__init__()
        self.n_actions = n_actions
        self.adv_stream = nn.Sequential(
            nn.Linear(inp_size, inp_size),
            nn.ReLU(),
            nn.Linear(inp_size, n_actions)
        )
        self.value_stream = nn.Sequential(
            nn.Linear(inp_size, inp_size),
            nn.ReLU(),
            nn.Linear(inp_size, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the Dueling DQN head.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, n_features).

        Returns:
            torch.Tensor: Output tensor of Q-values.
        """
        assert x.ndim == 2, x.shape  # (batch_size, n_features)
                
        return self.adv_stream(x) + self.value_stream(x) - (1/self.n_actions)*(torch.sum(self.adv_stream(x), dim=1)).unsqueeze(1)

class InputScaler(nn.Module):
    """
    Scales the input tensor by a constant multiplier.

    Args:
        mult (float): Scaling multiplier. Defaults to 1 / MAX_UINT_8.
    """
    def __init__(self, mult=1 / MAX_UINT_8):
        super().__init__()
        self.mult = mult

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for input scaling.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Scaled tensor.
        """
        return x * self.mult

class GradScalerFunctional(torch.autograd.Function):
    """
    A custom autograd function that scales gradients during the backward pass.

    Args:
        input (torch.Tensor): Input tensor.
        scale_factor (float): Scaling factor for gradients.
    """
    @staticmethod
    def forward(ctx, input, scale_factor):
        ctx.scale_factor = scale_factor
        return input

    @staticmethod
    def backward(ctx, grad_output):
        scale_factor = ctx.scale_factor
        grad_input = grad_output * scale_factor
        return grad_input, None

class GradScaler(nn.Module):
    """
    A module that encapsulates GradScalerFunctional.

    Args:
        scale_factor (float): Scaling factor for gradients.
    """
    def __init__(self, scale_factor: float):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        """
        Forward pass for gradient scaling.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor with scaled gradients.
        """
        return GradScalerFunctional.apply(x, self.scale_factor)

class DQNetworkDueling(nn.Sequential):
    """
    The full Dueling DQN network, including input scaling, convolutional backbone, gradient scaling, and dueling head.

    Args:
        c_in (int): Number of input channels.
        n_actions (int): Number of actions.
    """
    def __init__(self, c_in: int, n_actions: int) -> None:
        input_scaler = InputScaler()
        backbone = ConvBackbone(c_in=c_in)
        grad_scaler = GradScaler(1 / 2**0.5)
        head = DuelingDqnHead(n_actions=n_actions)
        super().__init__(input_scaler, backbone, grad_scaler, head)

class DQNAgent(nn.Module):
    """
    Epsilon-greedy policy with a Q-value estimator.

    Args:
        q_network (nn.Module): The Q-value network.
        epsilon (float): Initial epsilon for exploration. Defaults to 1.
    """
    def __init__(self, q_network: nn.Module, epsilon=1) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.q_network = q_network

    def forward(self, state_t):
        """
        Forward pass for the agent.

        Args:
            state_t (torch.Tensor): A batch of 4-frame buffers, shape = [batch_size, 4, h, w].

        Returns:
            torch.Tensor: Q-values for the given states.
        """
        
        qvalues =  self.q_network(state_t)
        return qvalues

    @torch.no_grad()
    def get_qvalues(self, states: np.ndarray) -> np.ndarray:
        """
        Computes Q-values for a batch of states.

        Args:
            states (np.ndarray): A batch of states.

        Returns:
            np.ndarray: Q-values for the given states.
        """
        model_device = next(self.parameters()).device
        states_pt = torch.tensor(
            np.array(states), device=model_device, dtype=torch.float32
        )
        
        qvalues_pt = self.q_network(states_pt)
        qvalues = qvalues_pt.data.cpu().numpy()
        return qvalues

    def sample_actions_by_qvalues(self, qvalues: np.ndarray, greedy: bool = False) -> np.ndarray:
        """
        Samples actions based on Q-values using epsilon-greedy exploration.

        Args:
            qvalues (np.ndarray): Q-values for the batch of states.
            greedy (bool): Whether to use greedy actions. Defaults to False.

        Returns:
            np.ndarray: Sampled actions.
        """
        batch_size, n_actions = qvalues.shape
        greedy_actions = qvalues.argmax(axis=-1)
        if greedy:
            return greedy_actions

        random_actions = np.random.choice(n_actions, size=batch_size)
        should_explore = np.random.choice([0, 1], batch_size, p=[1-self.epsilon, self.epsilon])
        epsilon_greedy_actions = np.where(should_explore, random_actions, greedy_actions)
        return epsilon_greedy_actions

    def sample_actions(self, states: np.ndarray, greedy: bool = False) -> np.ndarray:
        """
        Samples actions for a batch of states.

        Args:
            states (np.ndarray): A batch of states.
            greedy (bool): Whether to use greedy actions. Defaults to False.

        Returns:
            np.ndarray: Sampled actions.
        """
        qvalues = self.get_qvalues(states)
        actions = self.sample_actions_by_qvalues(qvalues, greedy=greedy)
        return actions

class ActionSampler(Protocol):
    """
    A protocol which defines an Callable which samples actions from states
    """
    def __call__(self, state: gym.wrappers.FrameStackObservation) -> int: ...

class RandomActionSampler:
    """
    We will need this guy to fill the buffer with initial 50-200K observations from a random policy.
    """

    def __init__(self, action_space) -> None:
        self.action_space = action_space

    def __call__(self, state: gym.wrappers.FrameStackObservation) -> int:
        action = self.action_space.sample()
        return action

class DqnActionSampler:
    """
    DQNAgent works on batched np.ndarray inputs.
    This class uses a DQNAgent to sample actions from single LazyFrames observations.

    This will be an epsilon-greedy sampler.
    A greedy sampler can be defined as well, but we won't need it.
    """
    def __init__(self, agent: DQNAgent):
        self.agent = agent

    def __call__(self, state: gym.wrappers.FrameStackObservation) -> int:
        state_batched = np.array(state)[None]
        action_batched = self.agent.sample_actions(state_batched)
        action = action_batched.item()
        return action

def evaluate(
    env: gym.Env,
    agent: nn.Module,
    n_games: int = 1,
    greedy: bool = False,
    t_max: int = 10000,
    seed: Optional[int] = None
) -> float:
    """
    Plays n_games full games. If greedy, picks actions as argmax(qvalues). Returns mean reward.

    Args:
        env (gym.Env): The environment to evaluate the agent in.
        agent (nn.Module): The agent to evaluate.
        n_games (int): Number of games to play. Defaults to 1.
        greedy (bool): Whether to use greedy actions. Defaults to False.
        t_max (int): Maximum number of steps per game. Defaults to 10000.
        seed (Optional[int]): Random seed for reproducibility. Defaults to None.

    Returns:
        float: Mean reward over the games.
    """
    rewards = []
    for _ in range(n_games):
        s, _ = env.reset(seed=seed)
        reward = 0
        for _ in range(t_max):
            action = agent.sample_actions(np.array(s)[None], greedy=greedy)[0]
            s, r, terminated, truncated, _ = env.step(action)
            reward += r
            if terminated or truncated:
                break

        rewards.append(reward)
    return np.mean(rewards)

@torch.no_grad()
def play_and_record(
    initial_state: gym.wrappers.FrameStackObservation,
    action_sampler: ActionSampler,
    env: gym.Env,
    exp_replay: ReplayBuffer,
    n_steps: int = 1
) -> Tuple[float, gym.wrappers.FrameStackObservation]:
    """
    Play the game for exactly n_steps, record every (s,a,r,s', done) to replay buffer.
    Whenever game ends due to termination or truncation, add record with done=terminated and reset the game.
    It is guaranteed that env has terminated=False when passed to this function.

    Args:
        initial_state (gym.wrappers.FrameStackObservation): Initial state of the environment.
        action_sampler (ActionSampler): Callable to sample actions.
        env (gym.Env): The environment to interact with.
        exp_replay (ReplayBuffer): Replay buffer to store transitions.
        n_steps (int): Number of steps to play. Defaults to 1.

    Returns:
        Tuple[float, gym.wrappers.FrameStackObservation]: Sum of rewards and the final state.
    """
    s = initial_state
    sum_rewards = 0

    for _ in range(n_steps):
        a = action_sampler(s)
        s_new, rw, term, trunk, _ = env.step(a)
        exp_replay.add(s, a, rw, s_new, done=(term or trunk))
        sum_rewards += rw
        if term or trunk:
            s, _ = env.reset()
        else:
            s = s_new

    return sum_rewards, s

def compute_td_loss_on_tensors(
    states: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    is_done: torch.Tensor,
    agent: nn.Module,
    target_network: nn.Module,
    gamma: float = 0.99,
    check_shapes: bool = False
) -> torch.Tensor:
    """
    Computes the Temporal Difference (TD) loss for a batch of transitions.

    Args:
        states (torch.Tensor): Batch of states.
        actions (torch.Tensor): Batch of actions.
        rewards (torch.Tensor): Batch of rewards.
        next_states (torch.Tensor): Batch of next states.
        is_done (torch.Tensor): Batch of done flags.
        agent (nn.Module): The agent network.
        target_network (nn.Module): The target network.
        gamma (float): Discount factor. Defaults to 0.99.
        check_shapes (bool): Whether to check tensor shapes. Defaults to False.

    Returns:
        torch.Tensor: The computed TD loss.
    """
    predicted_qvalues = agent(states)
    assert is_done.dtype is torch.bool

    with torch.no_grad():
        predicted_next_qvalues_target = target_network(next_states)

    predicted_qvalues_for_actions = predicted_qvalues[
        range(len(actions)), actions
    ]

    next_state_values = predicted_next_qvalues_target.amax(dim=1)

    if check_shapes:
        assert (
            next_state_values.dim() == 1
            and next_state_values.shape[0] == states.shape[0]
        ), "must predict one value per state"
        assert not next_state_values.requires_grad

    is_not_done = 1 - is_done.to(torch.int8)
    target_qvalues_for_actions = rewards + gamma * next_state_values * is_not_done

    loss = torch.mean((predicted_qvalues_for_actions - target_qvalues_for_actions) ** 2)

    return loss

def compute_td_loss_on_tensors_double(
    states: torch.Tensor,  # (batch_size, *state_shape)
    actions: torch.Tensor,  # (batch_size,)
    rewards: torch.Tensor,  # (batch_size,)
    next_states: torch.Tensor,  # (batch_size, *state_shape)
    is_done: torch.Tensor,  # (batch_size,), torch.bool
    agent: nn.Module,
    target_network: nn.Module,
    gamma: float = 0.99,
    check_shapes: bool = False,
) -> torch.Tensor:
    """
    Computes the Temporal Difference (TD) loss using Double DQN.

    Args:
        states (torch.Tensor): Batch of states.
        actions (torch.Tensor): Batch of actions.
        rewards (torch.Tensor): Batch of rewards.
        next_states (torch.Tensor): Batch of next states.
        is_done (torch.Tensor): Batch of done flags.
        agent (nn.Module): The agent network.
        target_network (nn.Module): The target network.
        gamma (float): Discount factor. Defaults to 0.99.
        check_shapes (bool): Whether to check tensor shapes. Defaults to False.

    Returns:
        torch.Tensor: The computed TD loss.
    """
    predicted_qvalues = agent(states)  # shape: [batch_size, n_actions]
    assert is_done.dtype is torch.bool

    # Compute q-values for all actions in next states
    with torch.no_grad():
        predicted_next_qvalues_target = target_network(next_states)  # shape: [batch_size, n_actions]

    # Select q-values for chosen actions
    predicted_qvalues_for_actions = predicted_qvalues[
        range(len(actions)), actions
    ]  # shape: [batch_size]

    # Compute V*(next_states) using predicted next q-values
    idx = torch.argmax(predicted_qvalues, dim=1)
    next_state_values = predicted_next_qvalues_target[range(idx.shape[0]), idx]

    if check_shapes:
        assert (
            next_state_values.dim() == 1
            and next_state_values.shape[0] == states.shape[0]
        ), "must predict one value per state"
        assert not next_state_values.requires_grad

    # Compute "target q-values" for loss
    is_not_done = 1 - is_done.to(torch.int8)
    target_qvalues_for_actions = rewards + gamma * next_state_values * is_not_done

    # Mean squared error loss to minimize
    loss = torch.mean((predicted_qvalues_for_actions - target_qvalues_for_actions) ** 2)

    if check_shapes:
        assert (
            predicted_next_qvalues_target.data.dim() == 2
        ), "make sure you predicted q-values for all actions in next state"
        assert (
            next_state_values.data.dim() == 1
        ), "make sure you computed V(s') as maximum over just the actions axis and not all axes"
        assert (
            target_qvalues_for_actions.data.dim() == 1
        ), "there's something wrong with target q-values, they must be a vector"

    return loss

def compute_td_loss(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    next_states: np.ndarray,
    is_done: np.ndarray,
    agent: nn.Module,
    target_network: nn.Module,
    gamma: float = 0.99,
    check_shapes: bool = False,
    device: Optional[torch.device] = None,
    tensor_loss_evaluator: callable = compute_td_loss_on_tensors_double,
) -> torch.Tensor:
    """
    Computes the Temporal Difference (TD) loss using numpy arrays as input.

    Args:
        states (np.ndarray): Batch of states.
        actions (np.ndarray): Batch of actions.
        rewards (np.ndarray): Batch of rewards.
        next_states (np.ndarray): Batch of next states.
        is_done (np.ndarray): Batch of done flags.
        agent (nn.Module): The agent network.
        target_network (nn.Module): The target network.
        gamma (float): Discount factor. Defaults to 0.99.
        check_shapes (bool): Whether to check tensor shapes. Defaults to False.
        device (Optional[torch.device]): Device to use for computation. Defaults to None.
        tensor_loss_evaluator (callable): Function to compute TD loss on tensors. Defaults to `compute_td_loss_on_tensors_double`.

    Returns:
        torch.Tensor: The computed TD loss.
    """
    if device is None:
        device = next(agent.parameters()).device

    states = torch.tensor(states, device=device, dtype=torch.float32)  # shape: [batch_size, *state_shape]
    actions = torch.tensor(actions, device=device, dtype=torch.int64)  # shape: [batch_size]
    rewards = torch.tensor(rewards, device=device, dtype=torch.float32)  # shape: [batch_size]
    next_states = torch.tensor(next_states, device=device, dtype=torch.float32)  # shape: [batch_size, *state_shape]
    is_done = torch.tensor(is_done, device=device, dtype=torch.bool)  # shape: [batch_size]

    return tensor_loss_evaluator(
        states=states,
        actions=actions,
        rewards=rewards,
        next_states=next_states,
        is_done=is_done,
        agent=agent,
        target_network=target_network,
        gamma=gamma,
        check_shapes=check_shapes,
    )

def main(
    path_to_state_dict: str = "",
    save_state_dict_dir: str = "./",
    init_state_dict_with: str = "",
    init_epsilon: float = 1.0,
    record_video: bool = False,
    is_enough_ram_check: bool = True
) -> None:
    """
    Main function to train or evaluate the DQN agent.

    Args:
        path_to_state_dict (str): Path to the saved model state dictionary. Defaults to "".
        save_state_dict_dir (str): Directory to save the model state dictionary. Defaults to "./".
        init_state_dict_with (str): Path to initialize the model with a pre-trained state dictionary. Defaults to "".
        init_epsilon (float): Initial epsilon value for exploration. Defaults to 1.
        record_video (bool): Whether to record gameplay videos. Defaults to False.
        is_enough_ram_check (bool): Whether to check for sufficient RAM before training. Defaults to True.
    """
    device = torch.device('mps' if torch.mps.is_available() else 'cpu')
    env = make_final_env()
    N_ACTIONS = env.action_space.n
    STATE_SHAPE = env.observation_space.shape
    n_lives = 5
    if path_to_state_dict=="":
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        state, _ = env.reset(seed=seed)
        agent = DQNAgent(
            DQNetworkDueling(N_FRAMES_STACKED, N_ACTIONS),
            epsilon=1
        ).to(device)
        target_network = DQNetworkDueling(N_FRAMES_STACKED, N_ACTIONS).to(device)
        target_network.load_state_dict(agent.q_network.state_dict())

        action_sampler = DqnActionSampler(agent)
        action_sampler_random = RandomActionSampler(env.action_space)

        REPLAY_BUFFER_SIZE = 10**6
        # INITIAL_BUFFER_FILL = 50_000  # Nature DQN Extended Data Table 1
        INITIAL_BUFFER_FILL = 200_000  # Rainbow without prioritization
        _n_steps = 100

        exp_replay = ReplayBuffer(REPLAY_BUFFER_SIZE)
        if is_enough_ram_check:
            for i in trange(INITIAL_BUFFER_FILL // _n_steps):
                if not is_enough_ram(min_available_gb=0.1):
                    print("""
                        Less than 100 Mb RAM available.
                        Make sure the buffer size in not too huge.
                        Also check, maybe other processes consume RAM heavily.
                        """
                        )
                    break
                play_and_record(state, action_sampler_random, env, exp_replay, n_steps=_n_steps)
                if len(exp_replay) >= INITIAL_BUFFER_FILL:
                    break
            print(len(exp_replay))

        update_frequency = 4
        batch_size = 32
        total_steps = 10 * 10**6
        decay_steps = 10**6

        opt = torch.optim.Adam(agent.parameters(), lr=6.25e-05, eps=1.4e-4)

        #init_epsilon = 1  
        final_epsilon = 0.1 
        loss_freq = 100
        refresh_target_network_freq = 10_000  
        eval_freq = 10_000
        max_grad_norm = 10
        step = 0

        writer = SummaryWriter()

        if init_state_dict_with != "":
            agent.load_state_dict(torch.load(init_state_dict_with, map_location=device))
            target_network.load_state_dict(agent.q_network.state_dict())
        
        env = make_final_env()
        state, _ = env.reset()
        with trange(step, total_steps + 1) as progress_bar:
            for step in progress_bar:
                    if not is_enough_ram():
                        print('less that 100 Mb RAM available, freezing')
                        print('make sure everything is ok and use KeyboardInterrupt to continue')
                        wait_for_keyboard_interrupt()

                    agent.epsilon = linear_decay(init_epsilon, final_epsilon, step, decay_steps)

                    # play
                    _, state = play_and_record(state, action_sampler, env, exp_replay, n_steps=update_frequency)

                    # train
                    s, a, r, s_next, done = exp_replay.sample(batch_size)
                    loss = compute_td_loss(s, a, r, s_next, done, agent, target_network, device=device)
                    loss.backward()
                    grad_norm = nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                    opt.step()
                    opt.zero_grad()
                    
                    if step % loss_freq == 0:
                        pass
                        writer.add_scalar("loss", loss.data.cpu().item(), step)
                        writer.add_scalar("grad_norm", grad_norm.cpu().item(), step)

                    if step % refresh_target_network_freq == 0:
                        # Load agent weights into target_network
                        target_network.load_state_dict(agent.q_network.state_dict())
                        torch.save(agent.state_dict(), save_state_dict_dir+"last_state_dict.pt")

                    if step % eval_freq == 0:
                        mean_reward = evaluate(
                            make_final_env(), agent, n_games=3 * n_lives, greedy=True, seed=step
                        )
                        writer.add_scalar("mean_reward_per_life", mean_reward, step)

                        initial_state_q_values = agent.get_qvalues(
                            [make_final_env().reset(seed=step)[0]]
                        )
                        writer.add_scalar("initial_state_v", np.max(initial_state_q_values).item(), step)

                        clear_output(True)
                        print("buffer size = %i, epsilon = %.5f" %
                            (len(exp_replay), agent.epsilon))

    else:
        agent = DQNAgent(
        DQNetworkDueling(N_FRAMES_STACKED, N_ACTIONS),
            epsilon=1
        ).to(device)
        agent.load_state_dict(torch.load(path_to_state_dict, map_location=device))
        final_score = evaluate(
            make_final_env(),
            agent, n_games=30, greedy=True, t_max=10 * 1000, seed=9
        )
        print('final score:', final_score)

        if record_video:
            with make_final_env() as env, RecordVideo(
                env=env, video_folder="./videos", episode_trigger=lambda episode_number: True
            ) as env_monitor:
                sessions = [
                    evaluate(env_monitor, agent, n_games=n_lives, greedy=True) for _ in range(1)
                ]

            video_paths = sorted([s for s in Path('videos').iterdir() if s.suffix == '.mp4'])
            clips = [VideoFileClip(str(video)) for video in video_paths]
            final_clip = concatenate_videoclips(clips, method="compose")
            final_clip.write_videofile("./videos/final.mp4", codec="libx264", audio_codec="aac")
    
if __name__ == "__main__":
    fire.Fire(main)
