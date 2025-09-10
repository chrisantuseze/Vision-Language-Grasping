import argparse
import time
from matplotlib import pyplot as plt
import numpy as np
import random
import datetime
import torch
import cv2
import yaml

# import utils
import scripts.utils as utils
from env.constants import WORKSPACE_LIMITS
from env.environment_sim import Environment
# from logger import Logger
# from grasp_detetor import Graspnet

from scripts.logger import Logger
from scripts.grasp_detetor import Graspnet
from models.replay_memory import ReplayMemory
from models.vilg_sac import ViLG
from unveiler.env.environment import UnveilerEnvironment
from unveiler.utils import general_utils

from models.graspnet.models.graspnet import GraspNet


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--device', action='store', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=1234, metavar='N',
                    help='random seed (default: 1234)')
    parser.add_argument('--batch_size', type=int, default=1, metavar='N',
                    help='batch size (default: 1)')
    parser.add_argument('--evaluate', dest='evaluate', action='store_true', default=False)
    parser.add_argument('--load_model', dest='load_model', action='store_true', default=False)
    parser.add_argument('--model_path', action='store', type=str, default='')
    parser.add_argument('--save_model_interval', type=int, default=100, metavar='N',
                        help='episode interval to save model')

    parser.add_argument('--num_obj', action='store', type=int, default=15)
    parser.add_argument('--num_episode', action='store', type=int, default=5000)
    parser.add_argument('--max_episode_step', type=int, default=4)

    # Transformer paras
    parser.add_argument('--patch_size', type=int, default=32)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--layers', type=int, default=1) # cross attention layer
    parser.add_argument('--heads', type=int, default=8)

    # SAC parameters
    # default parameters of SAC
    parser.add_argument('--gamma', type=float, default=0.99, metavar='G',
                        help='discount factor for reward (default: 0.99)')
    parser.add_argument('--tau', type=float, default=0.005, metavar='G',
                        help='target smoothing coefficient(τ) (default: 0.005)')
    parser.add_argument('--lr', type=float, default=0.0003, metavar='G',
                        help='learning rate (default: 0.0003)')
    parser.add_argument('--alpha', type=float, default=0.2, metavar='G',
                        help='Temperature parameter α determines the relative importance of the entropy\
                                term against the reward (default: 0.2)')
    parser.add_argument('--automatic_entropy_tuning', type=bool, default=True, metavar='G',
                        help='Automaically adjust α (default: False)')
    parser.add_argument('--hidden_size', type=int, default=256, metavar='N',
                        help='hidden size (default: 256)')
    parser.add_argument('--updates_per_step', type=int, default=1, metavar='N',
                        help='model updates per simulator step (default: 1)')
    parser.add_argument('--target_update_interval', type=int, default=1, metavar='N',
                        help='Value target update per no. of updates per step (default: 1)')
    parser.add_argument('--replay_size', type=int, default=512, metavar='N',
                        help='size of replay buffer (default: 512)')

    args = parser.parse_args()
    return args


# if __name__ == "__main__":
def train():

    args = parse_args()
    
    # set device and seed
    args.device = torch.device("cpu") #torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # parameters
    num_obj = args.num_obj
    num_episode = args.num_episode

    # load environment
    # env = Environment(gui=False)

    with open('unveiler/yaml/bhand.yml', 'r') as stream:
        params = yaml.safe_load(stream)

    env = UnveilerEnvironment(params, gui=False)

    env.seed(args.seed)
    # env_sim = Environment(gui=False)
    # load logger
    logger = Logger()
    # load graspnet
    graspnet = Graspnet()
    # load vision-language-action model

    agent = ViLG(grasp_dim=7, args=args)
    # agent = ViLG(grasp_dim=4, args=args)
    if args.load_model:
        logger.load_checkpoint(agent, args.model_path, args.evaluate)

    latest_ckpt = logger.find_latest_checkpoint()
    if latest_ckpt:
        logger.load_checkpoint(agent, latest_ckpt)
    else:
        print("\033[031m No previous checkpoint found, starting fresh...\033[0m")

    # gnet = GraspNet()
    # n_parameters = sum(p.numel() for p in gnet.parameters())
    # print("gnet - number of parameters: %.2fM" % (n_parameters/1e6,)) #1.03M

    # n_parameters = sum(p.numel() for p in agent.vilg_fusion.parameters())
    # print("agent.vilg_fusion - number of parameters: %.2fM" % (n_parameters/1e6,)) #155.23M
        
    # Memory
    memory = ReplayMemory(args.replay_size, args.seed)

    # training
    iteration = 0
    updates = 0

    count_stable = 0

    for episode in range(num_episode):
        episode_reward = 0
        episode_steps = 0
        done = False
        reset = False
        target_bbox_image = None
        episilo = min(0.6 * np.power(1.0002, episode), 0.99)

        print(f"\033[032m Reset environment of episode {episode}\033[0m")
        obs = env.reset()

        times = []

        while not done:
            if episode_steps == 0:
                # color_image, depth_image, mask_image = utils.get_true_heightmap(env) #color_image - (224, 224, 3) depth_image - (224, 224) mask_image - (224, 224)
                color_image, depth_image, mask_image = obs['color'][1], obs['depth'][1], obs['seg'][1]
                # print("Color image shape", color_image.shape, "Depth image shape", depth_image.shape, "Mask image shape", mask_image.shape)
                
                bbox_images, bbox_positions, \
                target_bbox_image, target_bbox_position = utils.get_true_bboxs(env, color_image, depth_image, mask_image, target_bbox_image) # bbox_images[0].shape (35, 27, 3)
                if target_bbox_image is None:
                    break

                # fig, ax = plt.subplots(1, 2)

                # ax[0].imshow(color_image)
                # ax[0].set_title("Scene - Color")
                # ax[0].axis("off")

                # ax[1].imshow(target_bbox_image)
                # ax[1].set_title("Target")
                # ax[1].axis("off")

                # plt.show()

                # print("Number of objects in the scene", len(bbox_images), "Number of target objects", len(env.target_obj_ids))

                # cv2.imwrite('z_bbox_image_0.png', bbox_images[0])
                # cv2.imwrite('z_initial_target_image.png', target_bbox_image)
                # cv2.imwrite('z_color_image.png', color_image)

                # graspnet
                # pcd = utils.get_fuse_pointcloud(env)
                pcd = general_utils.get_fuse_pointcloud(obs)

                start = time.time()

                # Note that the object poses here can be replaced by the bbox 3D positions with identity rotations
                with torch.no_grad():
                    print("Detecting grasp poses...")
                    grasp_pose_set, _, _ = graspnet.grasp_detection(pcd, env.get_true_object_poses())
                    # print(f"grasp pose set: {grasp_pose_set}")

                    # np.save('grasp_pose_set.npy', grasp_pose_set)
                    # print("grasp_pose_set saved")
                    # grasp_pose_set = np.load('grasp_pose_set.npy')
                    
                # print("Number of grasping poses", len(grasp_pose_set))
                if len(grasp_pose_set) == 0:
                    break
                # preprocess
                remain_bbox_images, bboxes, pos_bboxes, grasps, target_bbox, target_pos_bbox = utils.preprocess(
                    bbox_images, bbox_positions, 
                    grasp_pose_set, (args.patch_size, args.patch_size), 
                    target_bbox_image, target_bbox_position)
                    
                if bboxes == None:
                    break

            # strictly for reward generation
            state, depth_heightmap = general_utils.get_state_representation(obs)
            _grasps, _grasp_pose_set = general_utils.get_actions(depth_heightmap, bbox_images)

            if len(grasp_pose_set) == 1:
                action_idx = 0
            else:
                if np.random.randn () <= episilo: # greedy policy 
                    with torch.no_grad():
                        logits, action_idx, clip_probs, vig_attn = agent.select_action(bboxes, pos_bboxes, target_bbox, target_pos_bbox, grasps)
                else:
                    action_idx = np.random.randint(0, len(grasp_pose_set))

            action = grasp_pose_set[action_idx]

            times.append(time.time() - start)

            if len(memory) >= args.batch_size:
                # Number of updates per step in environment
                print("\033[32mUpdating parameters...\033[0m")
                for i in range(args.updates_per_step):
                    # Update parameters of all the networks
                    critic_1_loss, critic_2_loss, policy_loss, ent_loss, alpha, feature_loss = agent.update_parameters(memory, args.batch_size, updates)
                    updates += 1

            # reward, done = env.step(action)
            next_obs, grasp_info = env.step(action)
            # print(grasp_info)
            print('---------')
            
            # next state
            # next_color_image, next_depth_image, next_mask_image = utils.get_true_heightmap(env)
            next_color_image, next_depth_image, next_mask_image = next_obs['color'][1], next_obs['depth'][1], next_obs['seg'][1]

            next_bbox_images, next_bbox_positions, \
            next_target_bbox_image, next_target_bbox_position = utils.get_true_bboxs(env, next_color_image, next_depth_image, next_mask_image, target_bbox_image)
            if next_target_bbox_image is None:
                break
            
            # print("Next bbox images shape", [img.shape for img in next_bbox_images], "Next target bbox image shape", next_target_bbox_image.shape)
            # cv2.imwrite('z_next_target_bbox_image.png', next_target_bbox_image)
            # cv2.imwrite('z_next_color_image.png', next_color_image)

            ############# Reward calculation #############            
            # done = grasp_info['stable']

            gt_action = general_utils.guided_exploration_old(depth_heightmap, target_bbox_image)
            gt_action = general_utils.action3d(gt_action)
            grasp_info['gt_action'] = gt_action
            
            # action_diff = utils.get_action_diff(grasp_info['action'], grasp_info['gt_action'])
            # done = action_diff <= 0.35

            reward, new_target_id = utils.get_reward(grasp_info, next_bbox_images, target_bbox_image)
            done = new_target_id == -1

            episode_steps += 1
            iteration += 1
            episode_reward += reward

            count_stable += 1 if grasp_info['stable'] else 0
            print("\033[034mEpisode: {}, total numsteps: {}, stable: {}, count_stable: {}, reward: {}\033[0m".format(episode, iteration, grasp_info['stable'], count_stable, round(reward, 2)))

            # next_pcd = utils.get_fuse_pointcloud(env)
            next_pcd = general_utils.get_fuse_pointcloud(next_obs)
            with torch.no_grad():
                next_grasp_pose_set, _, _ = graspnet.grasp_detection(next_pcd, env.get_true_object_poses())
                # next_grasp_pose_set = np.load('grasp_pose_set.npy')
            if len(next_grasp_pose_set) == 0:
                break

            # preprocess
            next_remain_bbox_images, next_bboxes, next_pos_bboxes, next_grasps, next_target_bbox, next_target_pos_bbox = utils.preprocess(
                next_bbox_images, next_bbox_positions, 
                next_grasp_pose_set, (args.patch_size, args.patch_size), 
                next_target_bbox_image, next_target_bbox_position)
            if next_bboxes == None:
                break

            # print("Next bboxes shape", next_bboxes.shape, "Next target bbox shape", next_target_bbox.shape, "Next grasps shape", next_grasps.shape)

            # Ignore the "done" signal if it comes from hitting the max step horizon.
            # (https://github.com/openai/spinningup/blob/master/spinup/algos/sac/sac.py)
            mask = 1 if episode_steps == args.max_episode_step else float(not done)

            # strictly for reward generation
            # state, depth_heightmap = general_utils.get_state_representation(next_obs)
            # _next_grasps, _next_grasp_pose_set = general_utils.get_actions(depth_heightmap, next_bbox_images)

            memory.push(
                bboxes.detach().cpu().numpy()[0], pos_bboxes.detach().cpu().numpy()[0], grasps.detach().cpu().numpy()[0], 
                target_bbox.detach().cpu().numpy()[0], target_pos_bbox.detach().cpu().numpy()[0], action_idx, reward, 
                next_bboxes.detach().cpu().numpy()[0], next_pos_bboxes.detach().cpu().numpy()[0], next_grasps.detach().cpu().numpy()[0], 
                next_target_bbox.detach().cpu().numpy()[0], next_target_pos_bbox.detach().cpu().numpy()[0], mask
            ) # Append transition to memory
            
            # record
            logger.save_heightmaps(iteration, color_image, depth_image)
            logger.save_bbox_images(iteration, remain_bbox_images)
            logger.reward_logs.append(reward)
            logger.executed_action_logs.append(action)
            logger.write_to_log('reward', logger.reward_logs)
            logger.write_to_log('executed_action', logger.executed_action_logs)
            
            if done or episode_steps == args.max_episode_step:
                break

            color_image = next_color_image
            depth_image = next_depth_image
            mask_image = next_mask_image
            remain_bbox_images = next_remain_bbox_images
            bboxes = next_bboxes
            pos_bboxes = next_pos_bboxes
            grasps = next_grasps
            grasp_pose_set = next_grasp_pose_set

            target_bbox = next_target_bbox
            target_pos_bbox = next_target_pos_bbox
            obs = next_obs
            target_bbox_image = next_target_bbox_image

        # print(f"Average time for grasp detection and action selection: {np.mean(np.array(times))}")
        
        if (episode + 1) % args.save_model_interval == 0:
            print("\033[32m Saving checkpoint...\033[0m")
            logger.save_checkpoint(agent, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"), str(episode))
        logger.episode_reward_logs.append(episode_reward)
        logger.episode_step_logs.append(episode_steps)
        logger.episode_success_logs.append(done)
        logger.write_to_log('episode_reward', logger.episode_reward_logs)
        logger.write_to_log('episode_step', logger.episode_step_logs)
        logger.write_to_log('episode_success', logger.episode_success_logs)
        print("\033[034mEpisode: {}, total numsteps: {}, episode steps: {}, episode reward: {}, success: {}\033[0m".format(episode, iteration, episode_steps, round(episode_reward, 2), done))


# python -c "import torch, gc; gc.collect(); torch.cuda.empty_cache()"