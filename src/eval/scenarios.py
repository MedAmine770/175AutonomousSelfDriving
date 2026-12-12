SCENARIOS = {
    "T1": ("D1", "A3"),
    "T2": ("D0", "A0"),
    "T3": ("D2", "A0"),
    "T4": ("D0", "A0"),
    "T5": ("D0", "A3"),
    "T6": ("D2", "A3"),
}


class FixedConditions:

    def __init__(self, scenario):
        self.scenario = scenario

    def get_conditions(self, current_step):
        return SCENARIOS[self.scenario]

    def get_stage(self, current_step):
        return 0
