from .base import Method, MethodOutput, TrainingRound
from .baselines import ConstantMethod, KMeansRecovery, OracleRemoval, StandardMethod
from .catboost_recovery import CATBOOST_AVAILABLE, CatBoostRecovery
from .removal import ClassifierRemoval
import re

from .set_models import FEATURE_VIEWS, LOSS_VARIANTS, SetRecovery

# <arch>_<recovery|correction>[_<view>][[<loss>]]; target and view are part of the name so outputs never collide.
# recovery = absolute moments (the original models); correction = standard estimate + learned correction.
SET_NAME = re.compile(r'^(deepsets|settransformer)_(recovery|correction)'
                      r'(?:_(context|context_report|relative))?(?:\[(.+)\])?$')


class MethodUnavailable(RuntimeError):
    pass


def make_method(name: str, seed: int = 0, cfg: dict = None) -> Method:
    cfg = cfg or {}
    nn_cfg = cfg.get('neural', {})
    if name == 'standard':
        return StandardMethod()
    if name == 'constant':
        return ConstantMethod()
    if name == 'oracle_removal':
        return OracleRemoval()
    if name == 'kmeans':
        return KMeansRecovery(n_subsets=cfg.get('kmeans_subsets', 5000), seed=0)
    if name in ('mlp_removal', 'ft_removal', 'mlp_removal_mech', 'ft_removal_mech'):
        arch = name.split('_')[0]
        fs = 'mech' if name.endswith('_mech') else 'base'
        return ClassifierRemoval(arch, feature_set=fs, seed=seed, **cfg.get('classifier', {}))
    if name == 'catboost_recovery':
        if not CATBOOST_AVAILABLE:
            raise MethodUnavailable("catboost not installed (pip install catboost)")
        return CatBoostRecovery(seed=seed, **cfg.get('catboost', {}))
    m = SET_NAME.match(name)
    if m:
        arch, view, loss = m.group(1), m.group(3) or 'minimal', m.group(4) or 'utility+clean+aux'
        target = 'absolute' if m.group(2) == 'recovery' else 'correction'
        if loss not in LOSS_VARIANTS:
            raise ValueError(f"unknown loss variant in {name!r}; one of {LOSS_VARIANTS}")
        kw = dict(nn_cfg)
        cfg_view = kw.pop('feature_view', None)
        if cfg_view is not None and cfg_view != view:
            # a config-level view would write under the baseline's name and overwrite its results
            raise ValueError(f"neural.feature_view={cfg_view!r} conflicts with method {name!r}; select the view "
                             f"by method name, e.g. {arch}_recovery_{cfg_view}")
        if kw.pop('target', None) not in (None, target):
            raise ValueError(f"neural.target conflicts with method {name!r}; select the target by method name")
        return SetRecovery(arch, loss=loss, feature_view=view, seed=seed, target=target, **kw)
    raise ValueError(f"unknown method {name!r}")


ALL_METHODS = ('standard', 'constant', 'oracle_removal', 'kmeans', 'mlp_removal', 'ft_removal',
               'catboost_recovery', 'deepsets_recovery', 'settransformer_recovery')
