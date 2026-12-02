import pytest
pytest.importorskip("PIL")
pytest.importorskip("numpy")

import json

import pytest
from PIL import Image

from benchmarks.robodojo_trax.stage_review import native_sheet


def make_stage(tmp_path):
    history = []
    for i, (closed, z) in enumerate([(False,.50), (True,.50), (True,.56), (False,.56), (False,.56)]):
        t = 10*i
        folder = tmp_path/"observations"/f"{i:03}"
        folder.mkdir(parents=True)
        obs = dict(episode_id="fixture", step_id=t, current_state=[0]*14,
                   current_eef={"right":{"position":[0.,0.,z]}})
        (folder/"observation.json").write_text(json.dumps(obs))
        for view in ("high","right_wrist"):
            Image.new("RGB", (32,24), color=(t,0,0)).save(folder/f"cam_{view}.png")
        if i:
            history.append(dict(decision=i-1, start_tick=t-10, end_tick=t, executed_steps=10,
                                correction_result={"final_arrival_verified":True},
                                executed_gripper_closed=[{"right":closed}]))
    (tmp_path/"history.json").write_text(json.dumps(history))
    return history


def test_review_includes_only_verified_release_and_withdrawal(tmp_path):
    history = make_stage(tmp_path)
    assert native_sheet(tmp_path,"right",tmp_path/"ok.jpg") == [0,10,20,30,40]
    history[2]["correction_result"]["final_arrival_verified"] = False
    (tmp_path/"history.json").write_text(json.dumps(history))
    assert native_sheet(tmp_path,"right",tmp_path/"partial.jpg") == [0,10,20]


def test_review_rejects_identity_drift_after_lift(tmp_path):
    make_stage(tmp_path)
    obs = tmp_path/"observations/003/observation.json"
    obs.write_text(json.dumps(dict(episode_id="stale",step_id=30)))
    with pytest.raises(ValueError, match="Unmatched"):
        native_sheet(tmp_path,"right",tmp_path/"invalid.jpg")


def test_stage_contract_is_bound_to_training_image_before_review(tmp_path):
    from benchmarks.robodojo_trax.stage_contract import compile_contract
    from benchmarks.robodojo_trax.stage_review import review

    image = tmp_path/"training.jpg"
    Image.new("RGB", (32,24), color="black").save(image)
    fields = dict(object="part", lift_evidence="part moves with the hand",
                  landmark="bin", release_relation="beside the bin")
    def worker(*args, **kwargs):
        assert kwargs["images"] == (image,)
        return dict(raw_output=json.dumps(fields))
    contract = compile_contract(image, "place the part in the bin", worker=worker)
    assert contract["postcondition"] == fields
    other = tmp_path/"other.jpg"
    Image.new("RGB",(32,24),color="white").save(other)
    with pytest.raises(ValueError, match="different training"):
        review(other, image, contract=contract)


def test_transport_requires_both_retention_and_release_relation():
    from benchmarks.robodojo_trax.stage_review import transport_verdict
    assert transport_verdict("no", "yes") == "no"
    assert transport_verdict("yes", "unclear") == "unclear"
    assert transport_verdict("yes", "yes") == "yes"
