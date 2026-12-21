"""
Simulation module for particle simulations

The config options for Simulation are as follows:
    - grid_height: height of the simulation grid

    - grid_width: width of the simulation grid

    - seed_point_type: type of seed points
        - currently the options are: ("centre", "random" and "border")
        - to implement: annulus, random_cluster, grid_based, corner

    - seed_point_count: number of initial seed points

    - edge_radius: radius for edge seed points and particle management later
        - currently unimplemented

    - seed_point_radius: radius for centre seed points
        - this is redundant if the seed type is not "centre" so should be changed in the future

    - colourmap: colormap for visualization

    - grid_null_value: value to fill empty grid cells

    - grid_null_colour: colour for null grid cells

    - border: which border to consider for empty points
        - currently the options are: ("top", "bottom", "left", "right", "all")
        - not relevant if the border type isn't used

    - particle_add_condition: condition for adding particles
        - currently the options are: ("full", "incremental")
        - "full" adds all particles at once, "incremental" adds them one by one

    - particle_count: number of particles to initialise

"""
import numpy as np
import matplotlib.pyplot as plt

from particle import Particle


class Grid:
    def __init__(self, env, config):
        "Initialise the simulation grid pulling from the config file"
        # this is the simpy environment instance
        self.env = env
        # this should be a dict taken from the config JSON file
        self.config = config
        # put seed points down before starting the simulation
        # the seed type can be "centre" which drops points within a radius of the centre
        # or "random" which drops points anywhere on the grid
        self.seed_point_type = self.config["grid"].get("seed_point_type", "random")
        # this is only relevant if the seed type is "centre" - redundant
        self.seed_point_radius = self.config["grid"].get("seed_point_radius", 1)
        # pull the colormap from the config file and default to viridis if not specified
        self.cmap = plt.colormaps[self.config["grid"].get("colourmap", "viridis")].copy()
        # pull the null value from config, this is for filling the init grid and will default to 0
        self.grid_null_value = self.config["grid"].get("grid_null_value", 0)
        # set the colormap bad colour for the null value from the config, default to black
        self.cmap.set_bad(color=self.config["grid"].get("grid_null_colour", "black"))
        # initialise the grid with null values based on the config
        self._init_grid()
        # this method actually puts the seeds points on the grid
        self._init_seed_points()


    def _init_grid(self):
        "create a grid of null values based on the config"
        # init all the grid params for brevity
        grid_h = self.config["grid"]["grid_height"]
        grid_w = self.config["grid"]["grid_width"]
        grid_null = self.config["grid"].get("grid_null_value", 0)

        # NaN type is not a number, so handle it separately
        if grid_null == "NaN":
            self.grid = np.full((grid_h, grid_w), np.nan)

        # elif grid_null_value is an integer or float, use it to fill the grid
        elif isinstance(grid_null, (int, float)):
            self.grid = np.full((grid_h, grid_w), grid_null)

        # all other cases fill with zeros
        else:
            self.grid = np.zeros((grid_h, grid_w))
        # edge radius is AS YET UNIMPLEMENTED


    def _empty_border_points(self):
        "specify a border, or borders, and return the empty points along those borders"
        # init grid config values for brevity
        grid_w = self.config["grid"]["grid_width"]
        grid_h = self.config["grid"]["grid_height"]
        grid_null = self.grid_null_value

        # pull border type from config, default to "all"
        border = self.config["grid"].get("border", "all")

        # init empty points list
        empty_points = []

        # choose empty points along the borders
        if border in ["top", "all"]:
            empty_points.extend([(x, 0) for x in range(grid_w) if self._check_null(x, 0)])
        if border in ["bottom", "all"]:
            empty_points.extend([(x, grid_h-1) for x in range(grid_w) if self._check_null(x, grid_h-1)])
        if border in ["left", "all"]:
            empty_points.extend([(0, y) for y in range(grid_h) if self._check_null(0, y)])
        if border in ["right", "all"]:
            empty_points.extend([(grid_w-1, y) for y in range(grid_h) if self._check_null(grid_w-1, y)])
        return empty_points


    def _check_null(self, x, y):
        "check if a point (x, y) is null according to the grid null value"
        if self.grid_null_value == "NaN":
            return np.isnan(self.grid[y, x])
        return self.grid[y, x] == self.grid_null_value


    def _point_in_grid(self):
        "this method is general enough to drop points on the grid, but is specifically for seed points"
        # put points within a radius of the centre of the grid
        if self.seed_point_type == "centre":

            # half the grid width
            x = self.config["grid"]["grid_width"] // 2

            # half the grid height
            y = self.config["grid"]["grid_height"] // 2

            # push the point out from the centre by a random amount within the seed point radius
            if self.seed_point_radius > 0:
                x += np.random.randint(-self.seed_point_radius, self.seed_point_radius + 1)
                y += np.random.randint(-self.seed_point_radius, self.seed_point_radius + 1)

        # put points along a border - config specifies which border
        elif self.seed_point_type == "border":
            # find the empty points based on the border in the config
            empty_border_points = self._empty_border_points()

            # use the points if they are well defined
            if empty_border_points:
                x, y = empty_border_points[np.random.randint(len(empty_border_points))]

            # otherwise just choose random points
            else:
                x = np.random.randint(0, self.config["grid"]["grid_width"])
                y = np.random.randint(0, self.config["grid"]["grid_height"])

        # annulus depends on an inner and outer radius from the config
        elif self.seed_point_type == "annulus":

            # middle points of the grid (no arbitrary centrepoint)
            centre_x = self.config["grid"]["grid_width"]//2
            centre_y = self.config["grid"]["grid_height"]//2

            # grab inner and outer radii from config
            inner_radius = self.config["grid"].get("seed_point_inner_radius", 0)
            outer_radius = self.config["grid"].get("seed_point_outer_radius", min(centre_x, centre_y))

            # get a random radius within the annulus
            r = np.random.randint(inner_radius, outer_radius)

            # polar coords
            angle = np.random.uniform(0, 2*np.pi)
            x, y = int(centre_x+r*np.cos(angle)), int(centre_y+r*np.sin(angle))

        # default to random points in the grid
        else:
            x = np.random.randint(0, self.config["grid"]["grid_width"])
            y = np.random.randint(0, self.config["grid"]["grid_height"])
        return (x, y)


    def _init_seed_points(self):
        # how many seed points to drop
        seed_point_count = self.config["grid"].get("seed_point_count", 0)

        # find where to drop the points based on the config options
        self.seed_points = [self._point_in_grid() for _ in range(seed_point_count)]

        # drop the seed points (mark them as +1)
        for x, y in self.seed_points:

            # this value could be changed in the future but 1 is fine for now
            self.grid[y, x] = 1


class Simulation:
    def __init__(self, env, config):
        "Initialise the simulation from the config file"
        # this is the simpy environment instance
        self.env = env
        # this should be a dict taken from the config JSON file
        self.config = config
        # initialise the simulation grid
        self.grid = Grid(env, config)
        # initialise a list to hold the particles
        self.particles = []


    def init(self):
        # this method is here for convenience
        # thin wrapper around the simpy 'process' method
        self.env.process(self.particle_drop_process())


    def particle_drop_process(self):
        # how to add particles, in one go, or incrementally
        particle_add_condition = self.config["simulation"].get("particle_add_condition", "incremental")

        # this process continues indefinitely, dropping particles according to the simulation rules
        while True:
            # a pause interval is necessary to enable simpy to schedule the process
            pause_interval = 1

            # schedule the timeout
            yield self.env.timeout(pause_interval)

            # maximum number of active particles allowed
            # -1 for unlimited
            max_part = self.config["simulation"].get("max_particle_count", -1)
            if particle_add_condition == "full":
                # default to 1 if max_part is erroneously set to -1
                if max_part == -1:
                    max_part = 1

                # add however many particles are needed to reach the maximum count
                for _ in range(max_part - len([p for p in self.particles if p.active])):

                    # init a particle - the particle properties are all set in the config
                    particle = Particle(self.env, self.grid.grid, self.config)

                    # keep track of the particles in the simulation
                    self.particles.append(particle)

                    # enter the particle process into the simpy DES
                    self.env.process(particle.run())

            elif particle_add_condition == "incremental":
                if len([p for p in self.particles if p.active]) < max_part or max_part == -1:

                    # init a particle - the particle properties are all set in the config
                    particle = Particle(self.env, self.grid.grid, self.config)

                    # keep track of the particles in the simulation
                    self.particles.append(particle)

                    # enter the particle process into the simpy DES
                    self.env.process(particle.run())


    def render(self, ax):
        # this method is called from within the animation method
        # bear in mind any changes here will impact the animation rendering
        ax.imshow(
            self.grid.grid,
            # cmap=self.cmap, origin="lower", interpolation="nearest",
            cmap=self.grid.cmap, interpolation="nearest",
            vmin=0,
            # this changes the plot scaling every time the grid is updated
            # eventually a more direct control over the color scaling might be more convenient
            # sometimes setting max to the simulation step count is best
            vmax=max(1, np.nanmax(self.grid.grid))
        )