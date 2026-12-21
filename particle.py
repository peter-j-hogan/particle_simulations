"""
Particle module for simulations

Available config options:
    - type: particle type
        - available: ["brownian", random_walk, "dla"]
    - boundary: boundary condition for particles
        - available boundaries are:
            - "reflect": particles are reflected when they reach the boundaries
            - "absorb" or "kill": particles are killed when they reach the boundaries
            - "wrap": particles wrap around to the opposite side when they reach the boundaries
    - polarity: particle polarity
        - available: [true, false]
    - step_distribution: distribution for step sizes
        - available: ["identity", "normal", "exponential", "uniform", "pareto"]
    - move_set: set of possible moves
        - available: ["NESW", "8-cell", "diagonal", "all", "stationary", "gravity-2"]

"""
import numpy as np


DISTRIBUTIONS = {
    "identity": lambda: 1,
    "normal": lambda: np.random.normal(loc=1.0, scale=0.5),
    "exponential": lambda: np.random.exponential(scale=15.0),
    "uniform": lambda: np.random.uniform(low=1.0, high=10.0),
    "pareto": lambda: np.random.pareto(a=2.0) + 1
}

MOVE_SETS = {
    "NESW": [(1, 0), (-1, 0), (0, 1), (0, -1)],
    "8-cell": [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)],
    "diagonal": [(1, 1), (-1, -1), (1, -1), (-1, 1)],
    "all": [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1), (0, 0)],
    "stationary": [(0, 0)],
    "gravity": [(1, 0), (-1, 0), (0, 1), (0, -1)]+8*[(-1, 0)],
    "falling": [(1, 0), (1, 1), (1, -1)],
    "falling_diagonal": [(1, 0), (0, 1), (0, -1), (1, 1), (1, -1)]
}

CRYSTAL_HABIT = {
    "below": [(1, 0), (0, 1), (0, -1)],
    "below_diagonal": [(1, 0), (0, 1), (0, -1), (1, 1), (1, -1)],
    "below_diagonal_only": [(1, 1), (1, -1)],
    "4-cell": [(1, 0), (-1, 0), (0, 1), (0, -1)],
    "8-cell": [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)],
    "diagonal": [(1, 1), (-1, -1), (1, -1), (-1, 1)]
}


class StepDistribution:
    def __init__(self, distribution, direction_set, forcing_term=None, env=None):
        self.distribution = distribution
        self.direction_set = direction_set
        self.forcing_term = forcing_term
        self.env = env

    def generate(self):
        if self.forcing_term is None:
            distance = int(self.distribution())
        else:
            distance = int(abs(self.forcing_term(self.env))*self.distribution())
        directions = self.direction_set
        direction_choice = np.random.choice(len(directions))
        direction = directions[direction_choice]
        return [direction] * max(1, distance)


class Particle:
    def __init__(self, env, grid, config):
        self.env = env
        self.grid = grid
        self.config = config
        self.grid_h = self.config["grid"]["grid_height"]
        self.grid_w = self.config["grid"]["grid_width"]
        self.step_count = 0
        self.position = self.init_position()
        self.step_queue = []
        self.polarity = self.config["particles"].get("polarity", False)
        self.polarity_value = np.random.choice([-1, 1])
        self.boundary = self.config["particles"].get("boundary", "reflect")
        self.forced = self.config["particles"].get("forced", False)
        if self.forced: 
            self.amp = 10
            self.ang_f = 0.002
            self.phase = 0
            self.forcing_term = lambda e: self.amp*np.sin(self.ang_f*e.now + self.phase)
        self.step_distribution = StepDistribution(
            DISTRIBUTIONS[self.config["particles"].get("step_distribution", "identity")],
            MOVE_SETS[self.config["particles"].get("move_set", "NESW")],
            forcing_term=self.forcing_term if self.forced else None,
            env=self.env if self.forced else None
        )
        self.active = True
        self.crystalise = self.config["particles"].get("crystalise", False)
        if self.crystalise:
            self.crystal_habit = CRYSTAL_HABIT[self.config["particles"].get("crystal_habit", "below")]


    def init_position(self):
        seed_point_type = self.config["particles"].get("seed_point_type", "random")
        if seed_point_type == "random":
            seed_point_distribution = self.config["particles"].get("seed_point_distribution", "uniform")
            return self._point_in_grid(distribution=seed_point_distribution)
        elif seed_point_type == "border":
            seed_point_border = self.config["particles"].get("seed_point_border", "top")
            seed_point_distribution = self.config["particles"].get("seed_point_distribution", "uniform")
            return self._point_on_border(border=seed_point_border, distr=seed_point_distribution)
        else:
            return self._point_in_grid()

    def _distr_sampler(self, distribution, lo, hi):
        if distribution == "uniform":
            return np.random.uniform(lo, hi)
        elif distribution == "normal":
            val = np.random.normal((lo + hi) / 2, (hi - lo) / 6)
            return np.clip(val, min=lo, max=hi)
        elif distribution == "exponential":
            scale = (hi - lo)
            val = np.random.exponential(scale)
            return np.clip(val, min=lo, max=hi)
        else:
            raise ValueError(f"No such distribution: {distribution}")

    def _point_in_grid(self, distribution="uniform"):
        x = int(self._distr_sampler(distribution, 0, self.grid_h-1))
        y = int(self._distr_sampler(distribution, 0, self.grid_w-1))
        return (x, y)

    def _point_on_border(self, border="top", distr="uniform"):
        border_pts = []
        if border in ["top", "all"]:
            border_pts.append((0, int(self._distr_sampler(distr, 0, self.grid_w-1))))
        if border in ["bottom", "all"]:
            border_pts.append((self.grid_h-1, int(self._distr_sampler(distr, 0, self.grid_w-1))))
        if border in ["left", "all"]:
            border_pts.append((int(self._distr_sampler(distr, 0, self.grid_h-1)), 0))
        if border in ["right", "all"]:
            border_pts.append((int(self._distr_sampler(distr, 0, self.grid_h-1)), self.grid_w-1))
        if border_pts:
            return border_pts[np.random.randint(len(border_pts))]
        else:
            return self._point_in_grid(distribution=distr)

    def _generate_step(self):
        steps = self.step_distribution.generate()
        self.step_queue.extend(steps)
        self.step_queue.reverse()

    def _apply_boundary(self, nx, ny, dx, dy):
        if 0 <= nx < self.grid_h and 0 <= ny < self.grid_w:
            return nx, ny
        if self.boundary == "wrap":
            return nx % self.grid_h, ny % self.grid_w
        elif self.boundary == "absorb" or self.boundary == "kill":
            return None
        elif self.boundary == "reflect":
            if nx < 0 or nx >= self.grid_h:
                dx = -dx
            if ny < 0 or ny >= self.grid_w:
                dy = -dy
            return self.position[0] + dx, self.position[1] + dy

    def run(self):
        while self.active:
            x, y = self.position
            if not self.crystalise:
                if self.polarity:
                    self.grid[x, y] += self.polarity_value
                else:
                    if np.isnan(self.grid[x, y]):
                        self.grid[x, y] = 1
                    else:
                        self.grid[x, y] += 1

            # pause to display particle on grid
            yield self.env.timeout(abs(1 + np.random.normal(0, 0.1)))

            # change the position of this particle
            self.step()
            self.step_count += 1
            if self.crystalise:
                self.check_neighbours(x, y)

    def step(self):
        # take current position
        x, y = self.position

        # if the step queue is empty, generate new steps
        if not self.step_queue:
            self._generate_step()

        # determine the next displacement from the step queue
        dx, dy = self.step_queue.pop()

        # apply forcing term if it exists
        if self.forced:
            forcing_value = self.forcing_term(self.env)
            if forcing_value < 0:
                dx = -dx
            elif forcing_value == 0:
                dx = 0

        # new notional positions
        nx = x + dx
        ny = y + dy

        # apply boundary conditions
        result = self._apply_boundary(nx, ny, dx, dy)

        if result is None:
            self.active = False
            return

        self.position = result

    def check_neighbours(self, x, y):
        neighbours = [(x + dx, y + dy) for dx, dy in self.crystal_habit]
        for nx, ny in neighbours:
            if not (0 <= nx < self.grid_h and 0 <= ny < self.grid_w):
                continue
            if not np.isnan(self.grid[nx, ny]):
                self.grid[x, y] = float(self.env.now)
                self.active = False
                return