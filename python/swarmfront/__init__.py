"""Swarmfront simulation bindings (built by CMake with -DSF_BUILD_PYTHON=ON).

M2: BattleEnv (docs/01_milestones/02_AI_AGENTS.md §5.2). M3: BodyEnv, ego-centric body-controlled agents
(docs/01_milestones/03_EMBODIED_AGENTS.md E2), with per-agent tasks and per-task rewards (ADR 0015). `obs` arrays are views into C++ memory that reset() and
step() overwrite in place: copy what you need to keep.
"""
from ._swarmfront import (  # noqa: F401
    ACTION_KEEP,
    ACTION_TYPES,
    BattleEnv,
    BodyEnv,
    BodyEnvConfig,
    EnvConfig,
    TaskGenConfig,
    ObsConfig,
    dynamic_channel_names,
    entity_feature_names,
    body_embodiment_feature_names,
    body_entity_feature_names,
    body_static_layer_names,
    body_task_feature_names,
    load_unit_types,
    move_cell_to_world,
    proprio_feature_names,
    reward_terms,
    self_feature_names,
    static_channel_names,
    task_verbs,
    unit_type_keys,
    use_builtin_unit_types,
)
