import simpy

from simulation import Simulation
from helpers import animation_wrapper as animate
from helpers import animation_wrap_filesave as animate_filesave
from helpers import load_config, command_line_args


def main():
    args = command_line_args()
    cfg = load_config(fp=args.config)
    env = simpy.Environment()
    sim = Simulation(env, cfg)
    sim.init()
    save_anim = cfg["animation"]["save"]
    if save_anim:
        animate_filesave(
            sim,
            cfg,
            video_duration=cfg["animation"]["video_duration"],
            sim_duration=cfg["animation"]["sim_duration"],
            dpi=cfg["animation"]["dpi"],
            fps=cfg["animation"]["fps"],
            bitrate=cfg["animation"]["bitrate"],
            save_path=cfg['animation']['save_path_tag'],
            ext=cfg['animation']['extension']
        )
    else:
        animate(sim, cfg)


if __name__ == "__main__":
    main()