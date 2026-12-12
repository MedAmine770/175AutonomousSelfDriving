class Curriculum:

    SETUPS = {

        "fixed_hard": [
            ("D2", "A3"),
            ("D2", "A3"),
            ("D2", "A3")
        ],

        "density_only": [
            ("D0", "A0"),
            ("D1", "A0"),
            ("D2", "A0")
        ],

        "density_then_aggression": [
            ("D0", "A0"),
            ("D2", "A0"),
            ("D2", "A3")
        ],

        "aggression_then_density": [
            ("D0", "A3"),
            ("D1", "A3"),
            ("D2", "A3")
        ],

        "sanity": [
            ("D0", "A0"),
            ("D0", "A0"),
            ("D0", "A0")
        ]
    }

    def __init__(self, name, total_steps=100000):

        if name not in self.SETUPS:
            raise ValueError(name)

        if total_steps <= 0:
            raise ValueError("Invalid training budget")

        self.name = name
        self.total_steps = total_steps
        self.stages = self.SETUPS[name]

    def get_stage(self, current_step):

        return min(
            2,
            max(0, current_step * 3 // self.total_steps)
        )

    def get_conditions(self, current_step):

        return self.stages[
            self.get_stage(current_step)
        ]
