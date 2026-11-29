"""run19 halt (v3d, RULING-wme-c1-bank-halt addendum 18): ``serve_e2.env_for`` keyed its cached Env on
(library, dev_base, fit_sha256) but loaded the fit only when ``need_fit`` was true. The controller-side reader arms send
the full unit args (including ``fit_file`` / ``fit_sha256``) on their ``dev_eval`` / ``theta_of`` / ``describe``
sub-requests with ``need_fit=False``. After a chunk canary's ``Runtime.release()`` (v3c drops ``rt._e2``) a reader
arm could therefore be the first to rebuild the Env: it was cached under the fit key with ``fitted=None``, and the
next fit-using arm reused it. ``e2:wm_greedy:14`` failed in ``e2arms.run_greedy`` at ``env.fitted["wm"]``
("'NoneType' object is not subscriptable") after 9.4 s. The fix: the cached Env is a function of its key only (the fit
is loaded whenever its file is in the args). CPU only; stand-in objects; no study data."""

import collections
import json
import pickle
import types

import pytest

from wsp.wm.c1 import e2arms as EA
from wsp.wm.c1 import e2ops as EO
from wsp.wm.c1 import genengine as GE
from wsp.wm.c1 import serve as S
from wsp.wm.c1 import serve_e2 as SE


@pytest.fixture(autouse=True)
def _c1_clean_global_state():
    saved = GE.global_state()
    GE.restore_state(GE.BASELINE_STATE)
    yield
    GE.restore_state(saved)


class Blob:
    pass


class FakeModel:
    def __init__(self):
        self.weights, self.sess, self.rm = Blob(), Blob(), None

    def release(self, free=True):
        self.weights = self.sess = None


FIT = {
    "fitted": {"wm": "WM", "static": "ST", "base_obs": "BASE"},
    "support": "SUP",
    "q_hat": {"wm": 0.1},
    "mode": "lcb",
}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    built = []

    class Lib:
        def __init__(self, path, rm, smoke=False):
            self.index = collections.defaultdict(lambda: {"dose": 1.0})

    class World:
        def __init__(self, m, items, base, lib, check=None):
            self.m = m
            built.append(self)

        def close(self):
            pass

        def theta_hash(self, pids):
            return "th"

        def evaluate(self, pids):
            return {"records": []}

    monkeypatch.setattr(EO, "Library", Lib)
    monkeypatch.setattr(EO, "DevWorld", World)
    monkeypatch.setattr(SE, "_verified", lambda p, sha: p)
    monkeypatch.setattr(SE, "_dev_items", lambda rt: [])
    monkeypatch.setattr(SE, "_c1_manifest", lambda rt: {})
    dev = tmp_path / "dev_base.json"
    dev.write_text(json.dumps({"records": []}))
    fit = tmp_path / "fit.pkl"
    fit.write_bytes(pickle.dumps(FIT))
    rt = S.Runtime.__new__(S.Runtime)
    rt.cfg = types.SimpleNamespace(smoke=False)
    rt.m, rt._field, rt._rc, rt._bank = None, None, None, None

    def hf():
        if rt.m is None:
            rt.m = FakeModel()
        return rt.m

    rt.hf, rt.rcache = hf, lambda: Blob()
    rt.shard_items = lambda: (None, [], None)
    # the E2 unit args as the controller builds them (study.e2_inputs with the fit; study.e2_units)
    unit = {
        "library_sha256": "l",
        "dev_base_sha256": "d",
        "fit_sha256": "f",
        "library_file": tmp_path / "lib.pt",
        "dev_base_file": dev,
        "fit_file": fit,
        "B": 48,
        "pool_size": 8,
    }
    ctx = types.SimpleNamespace(check=lambda: None, tick=lambda *a, **k: None, scratch=tmp_path)
    return types.SimpleNamespace(rt=rt, unit=unit, ctx=ctx, built=built)


def e2_arm(rig, arm, episode):
    return SE.h_e2_arm(rig.rt, {"args": dict(rig.unit, arm=arm, episode=episode)}, rig.ctx)


def reader_unit(rig, arm, episode):
    """A controller-side LLM reader arm-episode: its worker sub-requests carry the unit args plus their own fields
    (``study`` ``call(kind, extra)`` sends ``dict(a, **extra)``)."""
    a = dict(rig.unit, arm=arm, episode=episode)
    SE.h_describe(rig.rt, {"args": dict(a, subsample=[])}, rig.ctx)
    SE.h_dev_eval(rig.rt, {"args": dict(a, pids=[])}, rig.ctx)
    SE.h_theta_of(rig.rt, {"args": dict(a, pids=[])}, rig.ctx)


def test_reader_subrequest_after_a_release_caches_a_full_env(rig, monkeypatch):
    """Model-using E2 unit -> chunk canary (release) -> reader-arm unit -> the Env cached for the fit key holds the fit."""
    monkeypatch.setattr(EA, "run_planner", lambda env, arm, ep, B: {"fitted": env.fitted["wm"]})
    monkeypatch.setattr(EA, "primitive_meta", lambda env, sub: {})
    e2_arm(rig, "wm_e", 14)
    rig.rt.release()
    reader_unit(rig, "fugu_team", 14)
    env = rig.rt._e2.env
    assert env.fitted == FIT["fitted"] and env.support == "SUP" and env.mode == "lcb"
    assert env.q_hats == FIT["q_hat"]


def test_the_run19_sequence_reaches_run_greedy_with_the_fit(rig, monkeypatch):
    """The exact run19 order (addendum 18): wsr_reader:14 (reader) -> chunk canary -> fugu_team:14 (reader) ->
    wm_greedy:14, with the real ``run_greedy`` up to its predictor construction (``env.fitted["wm"]``)."""
    monkeypatch.setattr(EA, "primitive_meta", lambda env, sub: {})
    seen = {}

    class Stop(Exception):
        pass

    def v0r(model, base_obs, *a, **k):
        seen["model"], seen["base_obs"] = model, base_obs
        raise Stop

    monkeypatch.setattr(EA.AD, "V0RArm", v0r)
    reader_unit(rig, "wsr_reader", 14)
    rig.rt.release()  # the chunk canary (seq 4619 in run19)
    reader_unit(rig, "fugu_team", 14)
    with pytest.raises(Stop):  # before the fix: TypeError 'NoneType' object is not subscriptable
        e2_arm(rig, "wm_greedy", 14)
    assert seen == {"model": "WM", "base_obs": "BASE"}


@pytest.mark.parametrize("arm", ["wm_e", "statnn", "field_ranked", "wm_greedy"])
def test_every_fit_using_arm_after_a_release_and_a_reader_gets_the_fit(rig, monkeypatch, arm):
    monkeypatch.setattr(EA, "primitive_meta", lambda env, sub: {})
    got = {}
    monkeypatch.setattr(
        EA, "run_planner", lambda env, a, ep, B: got.setdefault("f", env.fitted["base_obs"]) and {}
    )
    monkeypatch.setattr(
        EA, "run_greedy", lambda env, ep, B: got.setdefault("f", env.fitted["base_obs"]) and {}
    )
    rig.rt.release()
    reader_unit(rig, "wsr_reader", 3)
    e2_arm(rig, arm, 3)
    assert got == {"f": "BASE"}


def test_the_env_is_a_function_of_its_key_whatever_the_request_order(rig, monkeypatch):
    """Reader-first and planner-first orders cache equal Envs (same fit, support, q_hat, mode) and build one each."""
    monkeypatch.setattr(EA, "primitive_meta", lambda env, sub: {})
    monkeypatch.setattr(EA, "run_planner", lambda env, a, ep, B: {})
    reader_unit(rig, "fugu_team", 2)
    a = rig.rt._e2.env
    e2_arm(rig, "wm_e", 2)
    assert rig.rt._e2.env is a and len(rig.built) == 1  # no rebuild: same key, same Env
    rig.rt.release()
    e2_arm(rig, "wm_e", 2)
    b = rig.rt._e2.env
    assert (a.fitted, a.support, a.q_hats, a.mode) == (b.fitted, b.support, b.q_hats, b.mode)
    assert len(rig.built) == 2


def test_stages_without_a_fit_are_unchanged(rig, monkeypatch):
    """S-BoN, designate, sealed and gen send no fit (``e2_inputs(prep, with_fit=False)``): the Env has no fit and the
    planner mode default, before and after a release."""
    for k in ("fit_sha256", "fit_file"):
        rig.unit.pop(k)
    monkeypatch.setattr(EA, "run_sbon", lambda env, ep, b: {"fitted": env.fitted})
    out, _ = SE.h_sbon_arm(rig.rt, {"args": dict(rig.unit, episode=0, budget=1.0)}, rig.ctx)
    assert out["fitted"] is None and rig.rt._e2.env.mode == "ranks"
    rig.rt.release()
    SE.h_theta_of(rig.rt, {"args": dict(rig.unit, pids=[])}, rig.ctx)
    assert rig.rt._e2.env.fitted is None and rig.rt._e2.key == ("l", "d", None)


# ---- chair's additions (addendum 18 review)

FIT_ATTRS = ("fitted", "support", "q_hats", "mode")


class SpyEnv(EA.Env):
    """Records every read of a fit-derived attribute after construction."""

    def __getattribute__(self, name):
        if name in FIT_ATTRS and object.__getattribute__(self, "__dict__").get("_spy_on"):
            object.__getattribute__(self, "_spy").append(name)
        return object.__getattribute__(self, name)


class DetSess:
    """A deterministic stand-in model session: displacement and original tensors from the applied bundles."""

    def __init__(self):
        self.touched, self._d = [], {}

    def apply_bundle(self, b):
        import torch

        for n, v in b:
            self.touched.append(n)
            self._d[n] = self._d.get(n, 0.0) + torch.full((3,), float(v), dtype=torch.float64)

    def displacement(self, n):
        return self._d[n]

    def original(self, n):
        import torch

        return torch.arange(1, 4, dtype=torch.float64) * (1 + len(n))


class DetModel:
    def __init__(self):
        self.sess, self.base_hash, self.rm = DetSess(), "base", None

    def at_base(self):
        self.sess = DetSess()

    def restore(self):
        self.sess = DetSess()


def det_parts():
    import numpy as np

    from wsp.wm.c1 import field as F

    K = len(F.T2_OBJECTIVES)

    class Lib:
        def __init__(self):
            self.index = {
                p: {"family": f"fam{p % 3}", "layer": 10 + p, "contrast": f"c{p}", "dose": 0.5 * p}
                for p in range(8)
            }

        def bundles(self, pids):
            return [[(f"layer.{p}", 0.25 * (p + 1))] for p in pids]

    class RC:
        def r_of(self, bundles):
            s = sum(v for b in bundles for _n, v in b)
            r = np.array([s * (k + 1) for k in range(2 * K)], dtype=np.float64)
            return r, {F.T2_OBJECTIVES[0]} if len(bundles) % 2 else set()

    class World:
        def evaluate(self, pids):
            return {"records": [{"pid": p, "v": 0.1 * p} for p in pids]}

        def theta_hash(self, pids):
            return "th-" + "-".join(map(str, pids))

    return DetModel(), World(), Lib(), RC()


def make_env(m, world, lib, rc, fit):
    env = SpyEnv(m, world, lib, rc, *fit, {}, [])
    env._spy, env._spy_on = [], True
    return env


READER_CALLS = (
    ("describe", {"subsample": [0, 3, 5, 7]}),
    ("describe", {"candidates": [[1], [2, 4], [0, 6, 7]]}),
    ("dev_eval", {"pids": [2, 5]}),
    ("theta_of", {"pids": [1, 6]}),
)


def test_reader_handlers_are_bitwise_identical_on_a_fitless_and_a_fitted_env(rig, monkeypatch):
    """The eligible reader units that ran on fit-less Envs stay valid under the fix: every reader sub-request handler
    gives byte-identical payloads on a fit-less Env (the pre-fix cache: no fit, support, q_hat; mode "ranks") and on the
    fitted Env of the same key (fit, support, q_hat, mode "lcb"), and reads none of those attributes."""
    m, world, lib, rc = det_parts()
    fitless = make_env(m, world, lib, rc, (None, None, None, "ranks"))
    fitted = make_env(m, world, lib, rc, (FIT["fitted"], FIT["support"], FIT["q_hat"], FIT["mode"]))
    handlers = {"describe": SE.h_describe, "dev_eval": SE.h_dev_eval, "theta_of": SE.h_theta_of}
    outs = {}
    for name, env in (("fitless", fitless), ("fitted", fitted)):
        monkeypatch.setattr(SE, "env_for", lambda rt, a, ctx, need_fit=True, _e=env: _e)
        outs[name] = [
            pickle.dumps(
                handlers[k](rig.rt, {"args": dict(rig.unit, **extra)}, rig.ctx), protocol=4
            )
            for k, extra in READER_CALLS
        ]
    assert outs["fitless"] == outs["fitted"]
    assert fitless._spy == [] and fitted._spy == []  # no handler reads fit, support, q_hats or mode


def payload_runner(env, *a):
    return {
        "fitted": env.fitted,
        "support": env.support,
        "q_hats": env.q_hats,
        "mode": env.mode,
        "theta": env.world.theta_hash([1, 2]),
    }


@pytest.mark.parametrize("arm", ["wm_e", "statnn", "field_ranked", "wm_greedy"])
def test_fit_using_arm_payload_is_the_same_whichever_request_built_the_env(rig, monkeypatch, arm):
    monkeypatch.setattr(EA, "primitive_meta", lambda env, sub: {})
    monkeypatch.setattr(EA, "run_planner", lambda env, a, ep, B: payload_runner(env))
    monkeypatch.setattr(EA, "run_greedy", lambda env, ep, B: payload_runner(env))
    e2_arm(rig, arm, 5)  # planner-built Env
    a = e2_arm(rig, arm, 5)
    rig.rt.release()
    reader_unit(rig, "fugu_team", 5)  # reader-built Env
    b = e2_arm(rig, arm, 5)
    strip = lambda r: ({k: v for k, v in r[0].items() if k != "seconds"}, r[1])  # wall time only
    assert pickle.dumps(strip(a), protocol=4) == pickle.dumps(strip(b), protocol=4)
    assert a[0]["fitted"] == FIT["fitted"] and a[0]["mode"] == "lcb"


def test_env_for_refuses_a_fit_using_request_without_a_fit(rig):
    for k in ("fit_sha256", "fit_file"):
        rig.unit.pop(k)
    with pytest.raises(SE.E2EnvMismatch, match="carries no fit"):
        SE.env_for(rig.rt, dict(rig.unit), rig.ctx)
    with pytest.raises(SE.E2EnvMismatch):
        e2_arm(rig, "wm_greedy", 0)


def test_env_for_refuses_a_cached_env_whose_fit_state_differs_from_its_key(rig, monkeypatch):
    """The pre-fix state (a fit-less Env cached under the fit key) is refused on the next request, for every
    consumer, instead of reaching an arm."""
    monkeypatch.setattr(EA, "primitive_meta", lambda env, sub: {})
    reader_unit(rig, "fugu_team", 1)
    rig.rt._e2.env.fitted = None  # inject the pre-fix cache content
    with pytest.raises(SE.E2EnvMismatch, match="does not match its key"):
        e2_arm(rig, "wm_greedy", 1)
    with pytest.raises(SE.E2EnvMismatch):
        reader_unit(rig, "fugu_team", 1)
    # and the converse: a fitted Env cached under a key without a fit
    rig.rt.release()
    nofit = {k: v for k, v in rig.unit.items() if k not in ("fit_sha256", "fit_file")}
    SE.h_theta_of(rig.rt, {"args": dict(nofit, pids=[])}, rig.ctx)
    rig.rt._e2.env.fitted = FIT["fitted"]
    with pytest.raises(SE.E2EnvMismatch):
        SE.h_theta_of(rig.rt, {"args": dict(nofit, pids=[])}, rig.ctx)


def test_a_key_change_rebuilds_rather_than_refuses(rig):
    """A fit-less Env under the no-fit key followed by a fit request is a key change: a rebuild with the fit."""
    nofit = {k: v for k, v in rig.unit.items() if k not in ("fit_sha256", "fit_file")}
    SE.h_theta_of(rig.rt, {"args": dict(nofit, pids=[])}, rig.ctx)
    assert rig.rt._e2.env.fitted is None
    SE.h_theta_of(rig.rt, {"args": dict(rig.unit, pids=[])}, rig.ctx)
    assert rig.rt._e2.env.fitted == FIT["fitted"] and len(rig.built) == 2
