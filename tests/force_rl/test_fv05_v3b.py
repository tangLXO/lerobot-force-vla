"""No physical data, serial transport or legacy learner required."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from lerobot.force_rl.fv05_v3b.advantage import contrasts, midrank, predict, support
from lerobot.force_rl.fv05_v3b.common import LEVELS, MS, S0
from lerobot.force_rl.fv05_v3b.data import future_targets
from lerobot.force_rl.fv05_v3b.learning import choose_condition, event_mass, optimizer
from lerobot.force_student.fv04 import RELATIVE, FeedbackNet, Scales, load_policy, specification
from lerobot.force_student.fv05_heads_v3b import JointFeedback, force_loss, value_loss
from lerobot.force_student.fv05_online_v3b import JointWindow


@pytest.fixture
def base():
    torch.manual_seed(42)
    return FeedbackNet("MLP-Summary", Scales(torch.zeros(79), torch.ones(79), 0.02, .2),
                       normalization=RELATIVE).eval().requires_grad_(False)


def test_ranks_are_not_the_condition_and_missing_normal_is_unsupported():
    q = np.array([[.75, .90, .60], [.99,.95,.03], [.3,.21,1.], [1.,1.,1.]])
    eps = np.zeros((len(q),3,3))
    counts = np.ones_like(q)
    ranks = np.stack([midrank(q,counts,eps,np.full(len(q),x)) for x in (-1,0,1)],axis=1)
    np.testing.assert_allclose(ranks[0], [.5,5/6,1/6])
    assert ranks[1,0] == ranks[2,2] == 5/6
    assert (ranks[-1] == .5).all()
    assert choose_condition(.5,True,.25)
    assert not choose_condition(.5,True,.75)
    assert not choose_condition(.75,False,.25)
    counts[:,1] = 0
    assert np.isnan(midrank(q,counts,eps,np.zeros(len(q),int))).all()
    # A state-dependent baseline cannot change relative rankings at the same query point.
    v = np.arange(len(q),dtype=float)
    a = np.array([-1,1,-1,1])
    p = np.array([[0,1],[2,3]])
    np.testing.assert_allclose(contrasts(p,q,a),contrasts(p,q-v[:,None],a))


def test_training_fold_excludes_other_rewards_and_features():
    rnd = np.random.default_rng(42)
    n = 150
    state, inter = rnd.normal(size=(n,6)), rnd.normal(size=(n,3))
    act = rnd.integers(-1,2,n)
    groups, grasp = np.arange(n)//15, np.arange(n)//5
    y = state[:,0] + act*inter[:,0]
    hold = groups == 9
    args = (act,groups,grasp,~hold,hold,25)
    before = predict(state,inter,y,*args,bootstrap=10)
    y[hold] = y[hold][::-1]+10
    after = predict(state,inter,y,*args,bootstrap=10)
    for a,b in zip(before,after,strict=True):
        np.testing.assert_array_equal(a,b)
    x = np.zeros((n,79))
    x[:,8] = 2.
    data = {"x": x, "group": groups, "grasp": grasp, "mean": np.zeros(n), "stage": np.zeros(n),
                "reward_age": np.ones(n)*2, "direction": np.zeros(n)}
    assert (support(data,np.arange(n),act,~hold,hold)>0).all()
    x[hold,8] = 3.
    assert not support(data,np.arange(n),act,~hold,hold).any()


def test_force_labels_use_successful_write_and_separate_fingers():
    ts = np.arange(200,dtype=np.int64)*2_500_000
    arr = ts+20_000
    force = np.column_stack((ts/1e9,ts/5e8))
    seq = np.arange(len(ts))
    anchor = np.array([10*MS+20_000])
    write = np.array([15*MS])
    def label(stop):
        return future_targets(ts,arr,force,seq,anchor,write,force[[4]],stop,10*MS)
    targets,mask,elapsed = label(write+125*MS)
    np.testing.assert_array_equal(mask,[[True,True,False]])
    np.testing.assert_allclose(targets[0,:2], [[.055,.11],[.105,.21]])
    np.testing.assert_array_equal(elapsed,[[50,100,200]])
    assert np.isnan(targets[0,2]).all()
    seq[40:] += 1
    assert label(write+300*MS)[1].tolist() == [[True,False,False]]
    assert not label(write+20*MS)[1].any()
    with pytest.raises(ValueError):
        future_targets(ts,arr,force,seq,anchor,anchor-1,force[[4]],write,10*MS)


def test_event_mass_five_and_nine_ticks():
    mass = event_mass({"event":np.r_[np.zeros(5),np.zeros(9),-1],"grasp":np.r_[np.zeros(5),np.ones(10)]})
    np.testing.assert_allclose([mass[:5].sum(),mass[5:14].sum(),mass[14]],[1,1,1])


@pytest.mark.parametrize(("history","local"),[(False,False),(True,False),(False,True)])
def test_initialisation_shared_gradients_and_export(base, history, local, tmp_path):
    initial = {k:v.clone() for k,v in base.state_dict().items()}
    x = torch.randn(32,79)
    model = JointFeedback(base,10,history=history,local=local)
    cfg = {"actor_lr": 1e-5,"head_lr": 3e-4,"condition_lr": 3e-4}
    opt = optimizer(model,cfg)
    for q in LEVELS:
        assert torch.equal(model(x,q),base(x))
    edited = x.clone()
    edited[:,8:10] += 50
    assert torch.equal(model.first(x,physical=True),model.first(edited,physical=True))
    action = torch.randn(32,requires_grad=True)
    pred = model.predict_force(x,action)
    valid = torch.ones(32,3,dtype=torch.bool)
    valid[:,2] = False
    labels = torch.randn_like(pred)
    labels[:,2] = torch.nan
    scale = torch.ones(3,2)
    fl = force_loss(pred,labels,valid,scale*0,scale)
    assert fl.isfinite() and force_loss(pred,labels,~torch.ones_like(valid),scale*0,scale) is None
    fl.backward()
    assert model.c.grad is None and model.actor.action[2].weight.grad is None and action.grad is None
    assert model.actor.action[0].weight.grad.norm()>0 and model.force[0].weight.grad.norm()>0
    opt.zero_grad(set_to_none=True)
    v,a = model.predict_values(x, torch.rand(32,10), torch.rand(32,2))
    with pytest.raises(ValueError):
        value_loss(v[:,None],a,torch.rand(32))
    value_loss(v,a,torch.rand(32)).backward()
    assert model.actor.action[0].weight.grad.norm()>0 and model.c.grad is None
    assert model.value[0].weight.grad.norm()>0 and model.quality[0].weight.grad.norm()>0
    assert model.force[0].weight.grad is None
    before = {k:p.clone() for k,p in model.actor.named_parameters()}
    model(x,torch.rand(len(x))*.75).square().mean().backward()
    assert model.c.grad.norm()>0
    if local:
        assert model.local.grad.norm()>0
    opt.step()
    assert all(not torch.equal(p,before[k]) for k,p in model.actor.named_parameters())
    mask = model.actor.gate == 0
    assert torch.equal(model.actor.action[0].weight[:,mask],before["action.0.weight"][:,mask])
    assert all(torch.equal(v,initial[k]) for k,v in base.state_dict().items())
    original = model.actor.action[2].bias.clone()
    for q in [*LEVELS, .75, .25, 0]:
        copy = model.deploy(q)
        assert sum(p.numel() for p in copy.parameters())==26881
        assert torch.equal(copy(x),model(x,q))
        assert torch.allclose(copy(x),model(x,torch.full((len(x),),float(q))),atol=1e-6)
        assert torch.equal(model.actor.action[2].bias,original)
        path = tmp_path/"actor.pt"
        torch.save({"model": copy.state_dict(),"specification": specification(copy.method, RELATIVE),
                        "provenance": {}},path)
        assert torch.equal(copy(x),load_policy(path)[0](x))
    with pytest.raises(ValueError):
        model.deploy(1.)


def test_explicit_one_target_window():
    w = JointWindow(5000*MS,.1,3000,"1"*64,approach_ns=6000*MS,last_slot_min_ns=10*MS,
                    parent_sha256=S0,model="S0",slot="A",goal=2.,role="screen",number=1,evidence="mock")
    assert w.stop_on_loss
    for field in ({"model": "v3b"},{"goal": 5.},{"duration_ns": 3000*MS},{"role": "learning"},{"number": 25}):
        with pytest.raises(ValueError):
            replace(w,**field)
