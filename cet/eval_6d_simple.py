import torch
import yaml
import numpy as np
import h5py
import cv2
from tqdm import tqdm
import argparse
import hdt.constants
import sys
import os

# Add the hdt directory to the path
sys.path.append('../hdt')

from hdt.modeling.utils import make_visual_encoder

def get_norm_stats(data_path, embodiment_name="h1_inspire_sim"):
    import pickle
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    return data[embodiment_name]

def make_policy(policy_class, policy_config, visual_encoder):
    if policy_class == 'ACT':
        from policy import ACTPolicy
        policy = ACTPolicy(policy_config)
    elif policy_class == 'CNNMLP':
        from policy import CNNMLPPolicy
        policy = CNNMLPPolicy(policy_config)
    elif policy_class == 'RDT':
        from modeling.modeling_hdt import HumanDiffusionTransformer
        policy = HumanDiffusionTransformer(
            action_dim=policy_config["common"]["state_dim"],
            pred_horizon=policy_config["common"]["action_chunk_size"],
            config=policy_config,
            lang_token_dim=policy_config["model"]["lang_token_dim"],
            img_token_dim=policy_config["model"]["img_token_dim"],
            state_token_dim=policy_config["model"]["state_token_dim"],
            max_lang_cond_len=policy_config["dataset"]["tokenizer_max_length"],
            visual_encoder=visual_encoder,
            lang_pos_embed_config=[
                ("lang", -policy_config["dataset"]["tokenizer_max_length"]),
            ],
            dtype=torch.float32,
        )
    else:
        raise NotImplementedError
    return policy

def load_policy_regular(policy_path, policy_config_path, device):
    with open(policy_config_path, "r") as fp:
        trainer_config = yaml.safe_load(fp)
    
    policy_class = trainer_config["common"]["policy_class"]
    camera_names = trainer_config['common']['camera_names']
    
    # Create policy config similar to training
    state_dim = 128
    action_dim = 128
    
    if policy_class == 'ACT':
        policy_config = {
            'lr': 1e-4,
            'num_queries': 100,  # chunk_size
            'kl_weight': trainer_config['model']['kl_weight'],
            'hidden_dim': trainer_config['model']['hidden_dim'],
            'chunk_size': 100,
            'dim_feedforward': trainer_config['model']['dim_feedforward'],
            'lr_backbone': float(trainer_config['model']['lr_backbone']),
            'backbone': trainer_config['model']['backbone'],
            'enc_layers': trainer_config['model']['enc_layers'],
            'dec_layers': trainer_config['model']['dec_layers'],
            'nheads': trainer_config['model']['nheads'],
            'camera_names': camera_names,
            'state_dim': state_dim,
            'action_dim': action_dim,
            'image_feature_strategy': trainer_config['model']['image_feature_strategy'],
            'use_language_conditioning': trainer_config['model']['use_language_conditioning'],
        }
    else:
        raise NotImplementedError
    
    visual_encoder, visual_preprocessor = make_visual_encoder(policy_class, policy_config)
    policy = make_policy(policy_class, policy_config, visual_encoder)
    
    # Load checkpoint
    checkpoint = torch.load(policy_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
        
    # Remove module prefix if present
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    policy.load_state_dict(new_state_dict, strict=True)
    policy.eval().to(device)

    class policy_wrapper(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.policy = policy

        @torch.no_grad()
        def forward(self, image, qpos):
            return self.policy(image, qpos, conditioning_dict={})
        
    my_policy_wrapper = policy_wrapper(policy)
    my_policy_wrapper.eval().to(device)

    return my_policy_wrapper, visual_preprocessor

def normalize_input(state, left_img_chw, right_img_chw, norm_stats, visual_preprocessor, match_human = False):
    """
    Args
        - state: np.array of shape (N,) e.g., 26 in qpos-only H1 data
        - left_img_chw: np.array of shape (3, H, W) in uint8 [0, 255]
        - right_img_chw: np.array of shape (3, H, W) in uint8 [0, 255]
        - norm_stats: dict with keys "qpos_mean", "qpos_std", "action_mean", "action_std"
        - visual_preprocessor: function that takes in BCHW UINT8 image and returns processed BCHW image
    """
    image_data = np.stack([left_img_chw, right_img_chw], axis=0)
    image_data = visual_preprocessor(image_data).float()
    B, C, H, W = image_data.shape
    image_data = image_data.view((1, B, C, H, W)).to(device='cuda')

    qpos_data = torch.zeros(128, dtype=torch.float32)
    if match_human:
        qpos_data = torch.from_numpy(state).float()
    else:
        qpos_data[hdt.constants.QPOS_INDICES] = torch.from_numpy(state).float()
    qpos_data = (qpos_data - norm_stats["qpos_mean"]) / (norm_stats["qpos_std"] + 1e-6)
    qpos_data = qpos_data.view((1, -1)).to(device='cuda')

    return (qpos_data, image_data)

if __name__ == '__main__':
    parser = argparse.ArgumentParser('Eval HDT policy on figures w/ optional sim visualization', add_help=False)
    parser.add_argument('--hdf_file_path', type=str, help='hdf file path', required=True)
    parser.add_argument('--norm_stats_path', type=str, help='norm stats path', required=True)
    parser.add_argument('--model_path', type=str, help='model path', required=True)
    parser.add_argument('--chunk_size', type=int, help='chunk size', default=64)
    parser.add_argument('--policy_config_path', type=str, help='path to model cfg yaml', required=True)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--tasktype', type=str, help='task type', default='pepsi')

    args = vars(parser.parse_args())

    chunk_size = args['chunk_size']
    device = "cuda"

    with h5py.File(args['hdf_file_path'], 'r') as data:
        actions = np.array(data['action'])
        left_imgs = np.array(data['observation.image.left'])
        right_imgs = np.array(data['observation.image.right'])
        states = np.array(data['observation.state'])

        if len(left_imgs.shape) == 2:
            # compressed images
            assert len(right_imgs.shape) == 2
            assert left_imgs.shape[0] == right_imgs.shape[0]
            # Decompress
            left_img_list = []
            right_img_list = []
            for i in range(left_imgs.shape[0]):
                left_img = cv2.imdecode(left_imgs[i], cv2.IMREAD_COLOR)
                right_img = cv2.imdecode(right_imgs[i], cv2.IMREAD_COLOR)
                left_img_list.append(left_img.transpose((2, 0, 1)))
                right_img_list.append(right_img.transpose((2, 0, 1)))
            # BCHW format
            left_imgs = np.stack(left_img_list, axis=0)
            right_imgs = np.stack(right_img_list, axis=0)

        init_action = actions[0]
        init_left_img = left_imgs[0]
        init_right_img = right_imgs[0]

    norm_stats = get_norm_stats(args['norm_stats_path'])

    policy, visual_preprocessor = load_policy_regular(args['model_path'], args['policy_config_path'], device)

    # Reset robot and the environment
    output = None
    act = None
    act_index = 0

    if args['plot']:
        predicted_list = []
        gt_list = []
        record_list = []

    for t in tqdm(range(states.shape[0])):
            print("step", t)
            t_start = t

            # Select offseted episodes
            cur_action = actions[t_start]
            cur_left_img = left_imgs[t_start]
            cur_right_img = right_imgs[t_start]
            cur_state = states[t_start]

            qpos_data, image_data = normalize_input(cur_state, cur_left_img, cur_right_img, norm_stats, visual_preprocessor, match_human = True)

            # Mask data
            qpos_data[:, hdt.constants.OUTPUT_HEAD_EEF] = 0

            if output is None or act_index == chunk_size - 10:
                output = policy(image_data, qpos_data)[0].detach().cpu().numpy() # (chuck_size,action_dim)
                output = output * norm_stats["action_std"] + norm_stats["action_mean"]
                act_index = 0
            act = output[act_index]
            act_index += 1

            if args['plot']:
                predicted_list.append(act[hdt.constants.OUTPUT_RIGHT_EEF[:3]])
                gt_list.append(cur_action[hdt.constants.OUTPUT_RIGHT_EEF[:3]])
                
                record_list.append(cur_action)

    if args['plot']:
        predicted_list = np.array(predicted_list)
        gt_list = np.array(gt_list)
        record_list = np.array(record_list)
        
        print("Predicted shape:", predicted_list.shape)
        print("GT shape:", gt_list.shape)
        
        # Calculate error
        error = np.linalg.norm(predicted_list - gt_list, axis=1)
        print("Mean error:", np.mean(error))
        print("Std error:", np.std(error))
        
        # Plot if matplotlib is available
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(15, 5))
            
            plt.subplot(1, 3, 1)
            plt.plot(predicted_list[:, 0], label='Predicted X')
            plt.plot(gt_list[:, 0], label='GT X')
            plt.title('X Position')
            plt.legend()
            
            plt.subplot(1, 3, 2)
            plt.plot(predicted_list[:, 1], label='Predicted Y')
            plt.plot(gt_list[:, 1], label='GT Y')
            plt.title('Y Position')
            plt.legend()
            
            plt.subplot(1, 3, 3)
            plt.plot(predicted_list[:, 2], label='Predicted Z')
            plt.plot(gt_list[:, 2], label='GT Z')
            plt.title('Z Position')
            plt.legend()
            
            plt.tight_layout()
            plt.savefig(f'rollout_results_{args["tasktype"]}.png', dpi=150, bbox_inches='tight')
            plt.show()
            print(f"Plot saved as rollout_results_{args['tasktype']}.png")
        except ImportError:
            print("Matplotlib not available, skipping plot generation") 