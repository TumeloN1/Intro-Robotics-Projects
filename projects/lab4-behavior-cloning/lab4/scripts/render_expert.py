import os
import pickle
import gymnasium as gym

os.environ.setdefault("MUJOCO_GL", "glfw")

expert_data = "lab4/expert_data/expert_data_Ant-v2.pkl"
output_dir = "data/expert_ant_video"

with open(expert_data, "rb") as f:
    paths = pickle.load(f)

env = gym.make(
    "Ant-v4",
    use_contact_forces=True,
    render_mode="rgb_array",
)

env = gym.wrappers.RecordVideo(
    env,
    video_folder=output_dir,
    episode_trigger=lambda episode_id: True,
    name_prefix="expert_ant",
)

obs, _ = env.reset(seed=0)
episode_return = 0.0

for action in paths[0]["action"]:
    obs, reward, terminated, truncated, _ = env.step(action)
    episode_return += reward
    if terminated or truncated:
        break

env.close()
print(f"Saved expert video to: {output_dir}")
print(f"Replay return: {episode_return:.2f}")
