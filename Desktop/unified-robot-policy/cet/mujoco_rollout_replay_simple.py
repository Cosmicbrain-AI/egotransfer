import mujoco as mj
import mujoco.viewer as mjv
from cet.sim_mujoco import MujocoSim

import cv2
import yaml
import h5py
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import sys
import torch

import hdt.constants
from cet.utils_fk import FKCmdDictGenerator, target_task_link_names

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

def _load_hdf5(hdf5_path):
    """ Load hdf5 file """
    with h5py.File(hdf5_path, 'r') as data:
        actions_gt = np.array(data['action'])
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

        init_action = actions_gt[0]
        init_left_img = left_imgs[0]
        init_right_img = right_imgs[0]

        return actions_gt, left_imgs, right_imgs, states, init_action, init_left_img, init_right_img

def process_image(img, original_res=(1280, 720), offset_w=0, resize_width=320, resize_height=240, sbs=True):
    original_width = original_res[0]
    original_height = original_res[1]
    original_aspect_ratio = original_width / original_height
    target_aspect_ratio = resize_width / resize_height

    if target_aspect_ratio > original_aspect_ratio:
        new_height = int(original_width / target_aspect_ratio)
        crop_size_h = (original_height - new_height) // 2
        crop_size_w = 0
    else:
        new_width = int(original_height * target_aspect_ratio)
        crop_size_w = (original_width - new_width) // 2
        crop_size_h = 0

    cropped_img_shape = (original_height - 2 * crop_size_h, original_width - 2 * crop_size_w)

    img_cropped = img[crop_size_h:original_height-crop_size_h, crop_size_w+offset_w:original_width-crop_size_w+offset_w]
    img_resized = cv2.resize(img_cropped, (resize_width, resize_height), interpolation=cv2.INTER_AREA)
    img_resized = img_resized.transpose(2, 0, 1)
    
    return img_resized   

def main(args, player, policy_rollout):
    """ Main function to evaluate the policy in the simulator """
    device = args['device']
    
    # Load initial dataset and model
    actions_gt, left_imgs, right_imgs, states, init_action, init_left_img, init_right_img = _load_hdf5(args['hdf_file_path'])
    if policy_rollout:
        norm_stats = get_norm_stats(args['norm_stats_path'], embodiment_name="h1_inspire_sim")
        policy, visual_preprocessor = load_policy_regular(args['model_path'], args['policy_config_path'], device)
    
    # Constants
    # By default, robot URDF starts with both arms laid down
    # The zeroing phase is to bring the arms to the front with preset qpos
    ZEROING_LENGTH = 50
    INIT_FIRST_ACTION_LENGTH = 180
    assert INIT_FIRST_ACTION_LENGTH > ZEROING_LENGTH + 10
        
    GT_TIME_FIX = False
    output, act = None, None
    act_index = 0
    chunk_size = args['chunk_size']
    
    predicted_list, gt_list, record_list = [], [], []
        
    # urdf_path = str(Path(__file__).resolve().parent.parent / "assets" / "h1_inspire" / "urdf" / "h1_inspire.urdf")
    urdf_path = str(Path(__file__).resolve().parent.parent / "assets" / "h1_inspire_sim" / "urdf" / "h1_inspire.urdf")
    # urdf_path = "/home/tairanh/Workspace/cross-embodiment-transformer/assets/h1_inspire/urdf/h1_inspire.urdf"
    generator = FKCmdDictGenerator(
        urdf_path, 
        hdt.constants.H1_LEFT_ARM_INDICES, 
        hdt.constants.H1_RIGHT_ARM_INDICES, 
        "L_hand_base_link", 
        "R_hand_base_link", 
        target_task_link_names
    )
    
    # Launch simulator viewer
    with mj.viewer.launch_passive(player.model, player.data) as viewer:
        player.setup_viewer(viewer)

        end_time = states.shape[0] + INIT_FIRST_ACTION_LENGTH
        if policy_rollout:
            # 600 extra steps because policy predictions don't match ground truth
            end_time += 600
            
        # Main simulation loop
        for t in tqdm(range(end_time)):
            # Fetch images from simulator and process them
            cur_left_img = process_image(player.get_camera_image(0))
            cur_right_img = process_image(player.get_camera_image(1))
                                
            if t < ZEROING_LENGTH:
                print("Initializing: Zeroing position")
                player.step_init(actions_gt[0], viewer, init_state=True)
                continue
            elif t < INIT_FIRST_ACTION_LENGTH:
                print("Initializing: Mimicking actions")
                player.step_init(actions_gt[0], viewer)
                continue
                
            # Inference phase: 
            t_start = t - INIT_FIRST_ACTION_LENGTH

            # Fix GT_TIME to complete the rollout trajectory
            t_gt = min(t_start, len(actions_gt) - 1)  # Ensures valid index
            GT_TIME_FIX = GT_TIME_FIX or (t_start >= len(actions_gt))
                
            # Extract ground truth data
            cur_action_gt = actions_gt[t_gt] 
            cur_left_img_gt = left_imgs[t_gt]
            cur_right_img_gt  = right_imgs[t_gt]
            cur_state_gt = states[t_gt]
            
            # Fetch qpos from sim and generate FK observations
            cur_state = np.array(player.data.qpos[hdt.constants.H1_ALL_INDICES][13:]) #  38-dim: 7*2 arms, 12*2 fingers
            # NOTE: head_mat is simply masked from training for now.
            fk_cmd_dict, _, _, _, _, _, _, _ = generator.generate_fk_obs(qpos=cur_state, head_mat=np.zeros((4, 4)), norm_qpos_to_urdf=False)

            if policy_rollout:
                qpos_data, image_data = normalize_input(fk_cmd_dict[0], cur_left_img, cur_right_img, 
                                                        norm_stats, visual_preprocessor, match_human=True)
            
                # If output is exhausted, generate new predictions
                if output is None or act_index == chunk_size - 0:
                    print("Predicted Chunk exhausted at", t_start)
                    output = policy(image_data, qpos_data)[0].detach().cpu().numpy() # (chuck_size,action_dim)
                    output = output * norm_stats["action_std"] + norm_stats["action_mean"]
                    act_index = 0
                    
                # Select current action
                act = output[act_index]
                act_index += 1
            else:
                act = cur_action_gt
            
            if args['plot']:
                predicted_list.append(act[hdt.constants.OUTPUT_RIGHT_EEF[3:6]])
                gt_list.append(cur_action_gt[hdt.constants.OUTPUT_RIGHT_EEF[3:6]])
                
            # Step the simulator
            player.step_init(act, viewer)  
            record_list.append(act)
        
        # Plot the predicted and ground truth actions
        if args['plot']:
            plt.figure()
            for i in range(3):
                plt.plot([x[i] for x in predicted_list], label=f'pred_{i}')
            for i in range(3):
                plt.plot([x[i] for x in gt_list], label=f'gt_{i}')
            plt.legend()
            plt.show()

    player.end()
    
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser('Eval HDT policy on figures w/ optional sim visualization', add_help=False)
    parser.add_argument('--hdf_file_path', type=str, help='hdf file path', required=True)
    parser.add_argument('--norm_stats_path', type=str, help='norm stats path', required=False)
    parser.add_argument('--model_path', type=str, help='model path', required=False)
    parser.add_argument('--chunk_size', type=int, help='chunk size', default=64)
    parser.add_argument('--policy_config_path', type=str, help='policy config path', required=False)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--tasktype', type=str, help='Scene setup', required=True, choices=['microwave', 'tap', 'pour', 'pickplace', 'wiping', 'pepsi', 'h1_only'])
    parser.add_argument('--device', type=str, help='Device', default="cuda")
    args = vars(parser.parse_args())

    if args['model_path'] is not None:
        assert args['norm_stats_path'] is not None
        assert args['policy_config_path'] is not None
        policy_rollout = True
    else:
        policy_rollout = False

    # Setup Mujoco simulation
    config_files = ["h1_inspire_sim.yml"]
    root_path = str(Path(__file__).resolve().parent.parent / "assets" / "h1_inspire_sim")
    
    player = MujocoSim(config_files, root_path=root_path, task_id=0, tasktype=args['tasktype'], cfgs=None)
    
    main(args, player, policy_rollout) 