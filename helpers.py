import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from tqdm import tqdm

import os
import json
import argparse
from datetime import datetime


DEFAULT_CONFIG_PATH = "config.json"


def command_line_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default=DEFAULT_CONFIG_PATH,
        help="path to config file that defines the whole simulation")
    return parser.parse_args()


def load_config(fp=DEFAULT_CONFIG_PATH):
    with open(fp, "r") as f:
        return json.load(f)


def animation_wrapper(sim, config):
    fig, ax = plt.subplots()
    ax.set_axis_off()
    def update(frame):
        ax.clear()
        sim.env.run(until=sim.env.now + 1)
        sim.render(ax)
        part_count = len([p for p in sim.particles if p.active])
        ax.set_title(f'Time: {sim.env.now:.2f} Particles: {part_count:.2f}')
        ax.set_axis_off()
    anim = FuncAnimation(fig, update, frames=100, interval=20)
    plt.show()

def animation_wrap_filesave(
        sim,
        config,
        save_path="animation",
        ext="mp4",
        video_duration=120,
        fps=30,
        sim_duration=36000,
        bitrate=200,
        dpi=120
):
    # anim params
    frames = round(video_duration * fps)
    simulation_step_count = sim_duration / frames
    # plot params
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_axis_off()
    def update(frame):
        ax.clear()
        sim.env.run(until=sim.env.now + simulation_step_count)
        sim.render(ax)
        part_count = len([p for p in sim.particles if p.active])
        ax.set_title(f'Time: {sim.env.now:.2f} Particles: {part_count:.2f}')
        ax.set_axis_off()
    anim = FuncAnimation(fig, update, frames=frames)
    writer = FFMpegWriter(fps=fps, bitrate=bitrate)
    with tqdm(total=frames, desc="rendering model", unit="frame") as pbar:
        def progress_update(current_frame, total_frames):
            pbar.update(1)
        anim.save(
            filepath_gen(save_path, ext=ext),
            writer=writer,
            dpi=dpi,
            progress_callback=progress_update
        )
    plt.close(fig)

def filepath_gen(filetag, ext="mp4"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{filetag}_{timestamp}.{ext}"
    return os.path.join(os.getcwd(), filename)