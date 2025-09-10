import os
import math
import time
import cv2

import pybullet as p
import numpy as np
import random

from unveiler.utils.constants import TRAIN_DIR
from unveiler.utils.orientation import Affine3, Quaternion, rot_x, rot_y, rot_z
import unveiler.utils.pybullet_utils as p_utils
import unveiler.utils.general_utils as general_utils
import unveiler.env.env_components as env_components
from unveiler.env.env_components import ActionState, AdaptiveActionState
import unveiler.env.cameras as cameras
import unveiler.utils.logger as logging
import unveiler.utils.orientation as ori

UR5_URDF_PATH = 'ur5e_bhand.urdf'
UR5_WORKSPACE_URDF_PATH = 'table/table.urdf'
PLANE_URDF_PATH = "plane/plane.urdf"
  

class Simulation:
    def __init__(self, objects):
        self.names_button = None #NamesButton('Show names') TODO: Uncomment
        self.objects = objects

    def step(self):
        p.stepSimulation()
        # self.names_button.show_names(self.objects) TODO: Uncomment

class UnveilerEnvironment:
    def __init__(self, params, gui=True, assets_root = "unveiler/assets/", objects_set="seen") -> None:
        self.objects = []
        self.gui = gui

        self.assets_root = assets_root
        self.objects_set = objects_set
        self.rng = np.random.RandomState()
        self.workspace_pos = np.array([0.0, 0.0, 0.0])
        hz = 240

        self.rotations = params['agent']['fcn']['rotations']
        self.aperture_limits = params['agent']['regressor']['aperture_limits']
        self.pxl_size = params['env']['pixel_size']
        self.bounds = np.array(params['env']['workspace']['bounds'])
        self.push_distance = 0.10

        # self.nr_objects = [2, 3]

        self.nr_objects = [2, 6]
        # self.nr_objects = [6, 9]
        # self.nr_objects = [9, 12]


        # Setup cameras.
        self.agent_cams = []
        for config in cameras.RealSense.CONFIG:
            config_world = config.copy()
            config_world['pos'] = self.workspace2world(config['pos'])[0]
            config_world['target_pos'] = self.workspace2world(config['target_pos'])[0]
            self.agent_cams.append(cameras.SimCamera(config_world))

        self.bhand = None

        self.obj_files = []

        objects_path = os.path.join('objects', self.objects_set)
        objects_files = os.listdir(os.path.join(self.assets_root, objects_path))
        for obj_file in objects_files:
            if not obj_file.endswith('.obj'):
                continue
            self.obj_files.append(os.path.join(self.assets_root, objects_path, obj_file))

        self.rng = np.random.RandomState()

        if self.gui:
            p.connect(p.GUI)
        else:
            p.connect(p.DIRECT)
        # Move default camera closer to the scene.
        self.target = np.array(self.workspace_pos)
        p.resetDebugVisualizerCamera(
            cameraDistance=0.75,
            cameraYaw=180,
            cameraPitch=-45,
            cameraTargetPosition=self.target)
        
        p.setAdditionalSearchPath(self.assets_root)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.setTimeStep(1.0 / hz)
        p.setGravity(0, 0, -9.8)
        p.setPhysicsEngineParameter(numSolverIterations=10)
        p.setRealTimeSimulation(0)  # we want to be faster than real time : #@Chris


        self.simulation = Simulation(self.objects)
        self.singulation_condition = False

        # self.current_state = ActionState.MOVE_ABOVE_PREGRASP
        self.current_state = AdaptiveActionState.MOVE_ABOVE_PREGRASP
        self.state_start_time = time.time()
        self.elapsed_time = self.interval = 0
        self.trajectories = []

    def reset(self):
        try:
            p.resetSimulation()
            p.setGravity(0, 0, -9.8)

            # Temporarily disable rendering to load scene faster.
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)

            # Load UR5 robot arm equipped with Barrett hand.
            self.bhand = env_components.FloatingBHand('unveiler/assets/robot_hands/barrett/bh_282.urdf',
                                        home_position=np.array([0.7, 0.0, 0.2]),
                                        simulation=self.simulation)
            
            p_utils.load_urdf(p, PLANE_URDF_PATH, [0, 0, -0.7])
            table_id = p_utils.load_urdf(p, UR5_WORKSPACE_URDF_PATH, self.workspace_pos)
            p.changeDynamics(table_id, -1, lateralFriction=0.1)


            # Re-enable rendering.
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)

            # Generate a scene with randomly placed objects.
            try:
                self.objects = []
                self.add_objects()
            except Exception as ex:
                print(f"Error adding objects: {ex}")
                # Clean up objects but don't disconnect
                self.objects = []
                return None  # Return early instead of continuing

            self.simulation.objects = self.objects

            t = 0
            while t < 100: # TODO why is it 100?
                self.simulation.step()
                t += 1

            # remove flat objects
            self.remove_flat_objs()

            # pack objects closer to the middle
            # self.centralize_objs(force_magnitude=1)#2)

            # remove flat objects
            self.remove_flat_objs()

            while not self.is_moving():
                time.sleep(0.001)
                self.simulation.step()

            logging.info(">>>>>>>>>> Scene building complete >>>>>>>>>>")

            obs = self.get_observation()
            images = {'color': []}
            for cam in self.agent_cams:
                color, depth, seg = cam.get_data() 
                images['color'].append(color)
            obs['traj_data'] = [([random.random() for _ in range(8)], images)]

            # print("Done resetting environment")
            return obs
    
        except Exception as e:
            print(f"Fatal error in reset: {e}")
            return None

    def get_observation(self):
        obs = {'color': [], 'depth': [], 'seg': [], 'full_state': [], 'traj_data': []}

        # Add safety check for camera access
        try:
            for cam in self.agent_cams:
                try:
                    color, depth, seg = cam.get_data() 
                    obs['color'].append(color)
                    obs['depth'].append(depth)
                    obs['seg'].append(seg)
                except Exception as e:
                    print(f"Camera error: {e}")
                    # Return dummy data or skip this camera
                    continue

        except Exception as e:
            print(f"Critical camera error: {e}")
            return obs  # Return empty observation

        # print("Gotten image observations.")

        # update the objects' pos and orient
        tmp_objs = []
        # Check if bodies are still valid before accessing them
        for obj in self.objects:
            try:
                pos, quat = p.getBasePositionAndOrientation(bodyUniqueId=obj.body_id)            
                obj.pos, obj.quat = self.workspace2world(np.array(pos), Quaternion(x=quat[0], 
                                                                                y=quat[1], z=quat[2], w=quat[3]), inv=True)
                
                if obj.pos[2] > 0:
                    tmp_objs.append(obj)

            except:
                # Body no longer exists, skip it
                continue

        self.objects = tmp_objs.copy()
        obs['full_state'] = self.objects

        return obs
    
    def get_hand_finger_pose(self):
        finger_current_pos = []
        for i in self.bhand.indices:
            finger_current_pos.append(p.getJointState(0, i)[0])

        hand_current_pos = []
        for i in self.bhand.joint_ids_act:
            hand_current_pos.append(p.getJointState(0, i)[0])

        return hand_current_pos, finger_current_pos
    
    def calculate_position_error(self, current_positions, target_positions):
        """Calculate the euclidean distance between current and target positions"""
        # If dealing with joint positions
        if isinstance(current_positions, list) and isinstance(target_positions, list):
            return np.sqrt(np.sum([(current_positions[i] - target_positions[i])**2 
                                for i in range(len(current_positions))]))
        
        # If dealing with 3D cartesian positions
        return np.linalg.norm(np.array(current_positions) - np.array(target_positions))
    
    def step(self, action):
        # self.bhand.compute_sim_pts()

        # action = general_utils.action3d(action)

        pose = np.array(action, dtype=np.float32)
        quat = pose[-4:]
        quat = Quaternion(w=quat[3], x=quat[0], y=quat[1], z=quat[2])
        aperture = self.rng.uniform(self.aperture_limits[0], self.aperture_limits[1])
        action = {'pos': pose[:3],
                'quat': quat,
                'aperture': aperture,
                'push_distance': self.push_distance}

        trajectories = []
            
        # move hand above the pre-grasp position
        pre_grasp_pos = action['pos'].copy()
        pre_grasp_pos[2] += 0.3

        _ = self.bhand.move(pre_grasp_pos, action['quat'], duration=0.1)

        # set finger configuration
        theta = action['aperture']
        self.bhand.move_fingers([0.0, theta, theta, theta], duration=0.1, force=5)

        # move to the pre-grasp position
        is_in_contact = self.bhand.move(action['pos'], action['quat'], duration=0.5, stop_at_contact=True)
        
        # check if during reaching the pre-grasp position, the hand collides with some objects
        if not is_in_contact:
            
            # compute the distances of each object from other objects
            obs = self.get_observation()
            distances = p_utils.get_distances_from_target(obs)

            # push the hand forward
            rot = action['quat'].rotation_matrix()
            grasp_pos = action['pos'] + rot[0:3, 2] * action['push_distance']

            # if grasping only (without power push), comment out
            # self.bhand.move(grasp_pos, action['quat'], duration=2)

            # compute the distances of each object from other objects after pushing
            next_obs = self.get_observation()
            next_distances = p_utils.get_distances_from_target(next_obs)

            # compute the difference between the distances (singulation distance, see paper)
            diffs = {}
            for obj_id in distances:
                if obj_id in next_distances and obj_id in distances:
                    diffs[obj_id] = next_distances[obj_id] - distances[obj_id]

            
            # close the fingers
            self.bhand.close()
        else:
            grasp_pos = action['pos']

        # move up when the object is picked
        final_pos = grasp_pos.copy()
        final_pos[2] += 0.4
        _ = self.bhand.move(final_pos, action['quat'], duration=0.1)

        # check grasp stability
        _ = self.bhand.move(final_pos, action['quat'], duration=0.05)

        stable_grasp, num_contacts = self.bhand.is_grasp_stable()

        # check the validity of the grasp
        grasp_label = stable_grasp

        # Filter stable grasps. Keep the ones that created space around the grasped object.
        # If there is an object above the table (grasped and remained in the hand) and the push-grasping
        # increased the distance of the grasped objects from others, then count it as a successful

        self.singulation_condition = False  # I do not want the singulation condition to hold
        if self.singulation_condition and stable_grasp:
            for obj in self.objects:
                pos, _ = p.getBasePositionAndOrientation(bodyUniqueId=obj.body_id)
                if pos[2] > 0.25 and diffs[obj.body_id] > 0.015:
                    grasp_label = True
                    break
                else:
                    grasp_label = False

        # move home
        _ = self.bhand.move(self.bhand.home_position, action['quat'], duration=0.1)

        # open fingers to drop grasped object
        self.bhand.open()

        self.remove_flat_objs()

        obs = self.get_observation()
        obs['traj_data'] = trajectories

        return obs, {
            'collision': is_in_contact, 
            'stable': grasp_label, 
            'num_contacts': num_contacts, 
            'action': action,
            }

    def validate_obj_file(self, obj_path):
        """Validate OBJ file before loading"""
        try:
            if not os.path.exists(obj_path):
                return False
            
            # Check file size (empty files cause crashes)
            if os.path.getsize(obj_path) < 100:  # Very small files are suspicious
                return False
                
            # Basic OBJ format validation
            with open(obj_path, 'r') as f:
                content = f.read()
                if 'v ' not in content or 'f ' not in content:  # No vertices or faces
                    return False
                    
            return True
        except:
            return False

    def add_single_object(self, obj_path, pos, quat, size):
        """
        Adds an object to the scene
        """

        base_pos, base_orient = self.workspace2world(pos, quat)
        body_id = p_utils.load_obj(obj_path, scaling=1.0, position=base_pos, orientation=base_orient.as_vector("xyzw"))

        return env_components.Objects(name=obj_path.split('/')[-1].split('.')[0],
                                pos=base_pos, quat=base_orient, size=size, body_id=body_id)
    
    def add_objects(self):
        
        def get_pxl_distance(meters):
            return meters/self.pxl_size
        
        def get_xyz(pxl, obj_size):
            x = -(self.pxl_size * pxl[0] - self.bounds[0, 1])
            y = self.pxl_size * pxl[1] - self.bounds[1, 1]
            z = obj_size[2]
            return np.array([x, y, z])
        
        # Filter valid OBJ files first
        valid_obj_files = [f for f in self.obj_files if self.validate_obj_file(f)]
        if not valid_obj_files:
            print("No valid OBJ files found!")
            return
        
        nr_objs = self.rng.randint(low=self.nr_objects[0], high=self.nr_objects[1])

        obj_paths = self.rng.choice(valid_obj_files, min(nr_objs, len(valid_obj_files)))

        self.scene_nr_objs = nr_objs

        for i, obj_path in enumerate(obj_paths):
            # obj_paths_item = obj_paths[i]

            # temp_pos = np.array([1.0, 1.0, 0.0])  # temp position
            # base_pos, base_orient = self.workspace2world(temp_pos, Quaternion())
            # temp_body = p_utils.load_obj(obj_path=obj_paths_item, scaling=1.0, position=base_pos, orientation=base_orient.as_vector("xyzw"))
            # print(f"Added object {obj_paths_item} with body id {temp_body}")

            # size = (np.array(p.getAABB(temp_body)[1]) - np.array(p.getAABB(temp_body)[0])) / 2.0

            # # Remove temp body immediately
            # p.removeBody(temp_body)

            # Calculate size using a temporary collision shape (safer than loading full object)
            collision_shape = p.createCollisionShape(p.GEOM_MESH, fileName=obj_path)
            
            # Get AABB from collision shape
            temp_body = p.createMultiBody(0, collision_shape, -1)
            size = (np.array(p.getAABB(temp_body)[1]) - np.array(p.getAABB(temp_body)[0])) / 2.0
            p.removeBody(temp_body)

            max_size = np.sqrt(size[0] **2 + size[1] **2)
            erode_size = int(np.round(get_pxl_distance(meters=max_size)))

            # print("Retrieving observation for object placement")
            obs = self.get_observation()

            # print("Retrieving fused heightmap for object placement")
            state = general_utils.get_fused_heightmap(obs, cameras.RealSense.CONFIG, self.bounds, self.pxl_size)

            free = np.zeros(state.shape, dtype=np.uint8)
            free[state == 0] = 1
            free[0, :], free[:, 0], free[-1, :], free[:, -1] = 0, 0, 0, 0
            free[0:10] = 0
            free[90:100] = 0
            free[:, 0:10] = 0
            free[:, 90:100] = 0
            free = cv2.erode(free, np.ones((erode_size, erode_size), np.uint8))
            # print("Eroded free space for object placement")

            if np.sum(free) == 0:
                return
            
            pixx = general_utils.sample_distribution(np.float32(free), self.rng)
            pix = np.array([pixx[1], pixx[0]])

            if i == 0:
                pix = np.array([50, 50])

            pos = get_xyz(pix, size)
            theta = self.rng.rand() * 2 * np.pi
            quat = Quaternion().from_rotation_matrix(rot_z(theta))

            # Create final object in correct position
            self.objects.append(self.add_single_object(obj_path, pos, quat, size))
            # print("Single object added to the scene:", obj_paths[i])

    def get_true_object_pose(self, obj_id):
        pos, ort = p.getBasePositionAndOrientation(obj_id)
        position = np.array(pos).reshape(3, 1)
        rotation = p.getMatrixFromQuaternion(ort)
        rotation = np.array(rotation).reshape(3, 3)
        transform = np.eye(4)
        transform[:3, :] = np.hstack((rotation, position))
        return transform   

    def get_true_object_poses(self):
        transforms = dict()
        for objects in self.objects:
            obj_id = objects.body_id
            transform = self.get_true_object_pose(obj_id)
            transforms[obj_id] = transform
        return transforms

    def seed(self, seed):
        self.session_seed = seed        
        self.rng.seed(seed)
        
    def workspace2world(self, pos=None, quat=None, inv=False):
        """
        Transforms a pose in workspace coordinates to world coordinates

        Parameters
        ----------
        pos: list
            The position in workspace coordinates

        quat: Quaternion
            The quaternion in workspace coordinates

        Returns
        -------

        list: position in worldcreate_scene coordinates
        Quaternion: quaternion in world coordinates
        """

        world_pos, world_quat = None, None
        tran = Affine3.from_vec_quat(self.workspace_pos, Quaternion()).matrix()

        if inv:
            tran = Affine3.from_matrix(np.linalg.inv(tran)).matrix()

        if pos is not None:
            world_pos = np.matmul(tran, np.append(pos, 1))[:3]
        
        if quat is not None:
            world_rot = np.matmul(tran[0:3, 0:3], quat.rotation_matrix())
            world_quat = Quaternion.from_rotation_matrix(world_rot)

        return world_pos, world_quat
    
    def remove_flat_objs(self):
        non_flats = []

        for obj in self.objects:
            obj_pos, obj_quat = p.getBasePositionAndOrientation(obj.body_id)

            rot_mat = Quaternion(x=obj_quat[0], y=obj_quat[1], z=obj_quat[2], w=obj_quat[3]).rotation_matrix()
            angle_z = np.arccos(np.dot(np.array([0, 0, 1]), rot_mat[0:3, 2]))

            # check if obj is flat and skip it.
            if obj_pos[2] < 0 or np.abs(angle_z) > 0.3:
                p.removeBody(obj.body_id)
                continue

            non_flats.append(obj)

        self.objects = non_flats

    def centralize_objs(self, force_magnitude=10, duration=2000):
        """
        Move objects towards the center of the workspace by applying constant force
        """

        count = 0
        while count < duration:
            for obj in self.objects:
                pos, quat = p.getBasePositionAndOrientation(obj.body_id)

                # ignore objects that have fallen off the table
                if pos[2] < 0:
                    continue 

                error = self.workspace2world(np.array([0.0, 0.0, 0.0]))[0] - pos
                error[2] = 0.0
                force_direction = error/np.linalg.norm(error)
                p.applyExternalForce(obj.body_id, -1, force_magnitude * force_direction,
                                     np.array([pos[0], pos[1], 0.0]), p.WORLD_FRAME)
                
            p.stepSimulation()
            count += 1

        for obj in self.objects:
            pos, quat = p.getBasePositionAndOrientation(obj.body_id)
            obj.pos, obj.quat = self.workspace2world(pos=np.array(pos),
                                                     quat=Quaternion(x=quat[0], y=quat[1], z=quat[2], w=quat[3]),
                                                     inv=True)
        
    def is_moving(self):
        '''
        Checks if the objects are still moving
        '''
        for obj in self.objects:
            pos, quaternion = p.getBasePositionAndOrientation(bodyUniqueId=obj.body_id)
            if pos[2] < 0:
                continue
          
            vel, rot_vel = p.getBaseVelocity(bodyUniqueId=obj.body_id)
            norm1 = np.linalg.norm(vel)
            norm2 = np.linalg.norm(rot_vel)
            if norm1 > 0.001 or norm2 > 0.1:
                return False
          
        return True
