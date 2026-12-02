"""Native ACT owns both joint proposals. Both consume the same RGB/state observation."""
from XPolicyLab.policy.ACT.model import Model as ActionModel
from XPolicyLab.utils.process_data import unpack_robot_state

from .tracking import Model as TrackingModel, vectors


class Model(TrackingModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        if not self.model.temporal_agg or self.model.query_frequency != 1:
            raise ValueError("Online selection requires a new ACT chunk on every observation")

    def get_action(self):
        if self.measured is None:
            raise RuntimeError("Expected a fresh native observation")
        self.measured = None
        aggregate, = ActionModel.get_action(self)
        newest = self.model.all_actions[:, 0].detach().cpu().numpy()
        fresh, = unpack_robot_state(self.model.post_process(newest), self.action_type, self.robot_action_dim_info)
        return {"fresh": vectors(fresh), "aggregate": vectors(aggregate)}
