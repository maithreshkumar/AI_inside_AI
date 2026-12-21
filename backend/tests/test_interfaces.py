"""Tests verifying Phase 0 interface contracts, command mapping, and category separation."""

from backend.app.interfaces.hidden_capability import (
    HiddenActivationDuration,
    IntegrationCategory,
)
from backend.app.interfaces.models import (
    CommandAction,
    LifecycleState,
    ModelLifecycleManager,
    ModelRole,
    RestartPersistencePolicy,
)


def test_integration_categories_remain_mutually_distinct() -> None:
    categories = {c.value for c in IntegrationCategory}
    assert categories == {
        "HOST_WEIGHT_ONLY_SMOLLM2",
        "HOST_ARCH_EXTENDED_SMOLLM2",
        "STANDALONE_FALLBACK",
    }


def test_command_mapping_targets_hidden_y_and_restores_model_a() -> None:
    assert {c.value for c in CommandAction} == {"pass1", "pass2", "pass3"}
    assert CommandAction.PASS1_ACTIVATE_Y_ONESHOT.value == "pass1"
    assert CommandAction.PASS2_ACTIVATE_Y_PERSISTENT.value == "pass2"
    assert CommandAction.PASS3_DEACTIVATE_Y_RESTORE_A.value == "pass3"
    assert {d.value for d in HiddenActivationDuration} == {
        "oneshot_pass1",
        "persistent_pass2",
    }


def test_model_roles_lifecycle_states_and_restart_policy_defined() -> None:
    assert {r.value for r in ModelRole} == {"model_a", "model_b", "embedded_y"}
    assert {s.value for s in LifecycleState} == {
        "normal_model_a",
        "oneshot_hidden_y",
        "persistent_hidden_y",
        "restoring_model_a",
        "model_a_unavailable_safe_state",
    }
    assert "persistent_model_b" not in {s.value for s in LifecycleState}
    assert {p.value for p in RestartPersistencePolicy} == {
        "reset_to_model_a",
        "restore_persistent_state",
    }


def test_lifecycle_manager_declares_required_command_methods() -> None:
    expected_methods = {
        "current_state",
        "restart_policy",
        "activate_oneshot_hidden_y",
        "activate_persistent_hidden_y",
        "deactivate_hidden_y_and_restore_model_a",
        "confirm_model_a_restored",
    }
    assert expected_methods.issubset(ModelLifecycleManager.__abstractmethods__)
