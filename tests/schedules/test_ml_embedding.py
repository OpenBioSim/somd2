import pytest
from sire.cas import LambdaSchedule

from somd2._utils._schedules import ml_embedding_stages

# lambda values at the boundaries and midpoints of the embedding stages
_LAMBDAS = (0.0, 1 / 6, 1 / 3, 2 / 3, 5 / 6, 1.0)


def test_ml_embedding_stages():
    """
    The embedding stages are added to every schedule, line up in lambda, and
    only scale the charges of the ML molecule.
    """
    q0, q1 = 0.4, -0.2

    # The ML molecule (0) has its own schedule with several stages, and an
    # alchemical ion (1) has its own schedule.
    ml_schedule = LambdaSchedule.standard_morph()
    ml_schedule.add_charge_scale_stages()

    schedule = LambdaSchedule.standard_morph()
    schedule.set_molecule_schedule(0, ml_schedule)
    schedule.set_molecule_schedule(1, LambdaSchedule.standard_morph())

    s = ml_embedding_stages(schedule, 0, 2, 1 / 3)

    # The original schedule is unchanged.
    assert schedule.get_stages() == ["morph"]

    embedding = ["embedding_off", "embedding_on"]
    assert s.get_stages() == [embedding[0], "morph", embedding[1]]
    assert s.get_molecule_schedule(0).get_stages() == [
        embedding[0],
        "decharge",
        "morph",
        "recharge",
        embedding[1],
    ]
    assert s.get_molecule_schedule(1).get_stages() == [
        embedding[0],
        "morph",
        embedding[1],
    ]

    expected_embed = (1.0, 0.5, 0.0, 0.0, 0.5, 1.0)
    expected_ml = (0.0, 0.5 * q0, q0, q1, 0.5 * q1, 0.0)
    expected_held = (q0, q0, q0, q1, q1, q1)

    for lam, embed, ml, held in zip(
        _LAMBDAS, expected_embed, expected_ml, expected_held
    ):
        assert s.morph("qmff", "embed", 1.0, 1.0, lam) == pytest.approx(embed)
        assert s.get_molecule_schedule(0).morph(
            "clj", "charge", q0, q1, lam
        ) == pytest.approx(ml)
        assert s.get_molecule_schedule(1).morph(
            "clj", "charge", q0, q1, lam
        ) == pytest.approx(held)
        assert s.morph("clj", "charge", q0, q1, lam) == pytest.approx(held)


def test_ml_embedding_stages_no_molecule_schedule():
    """The ML molecule gets its own schedule if it doesn't have one."""
    s = ml_embedding_stages(LambdaSchedule.standard_morph(), 0, 1, 1 / 3)

    assert s.has_molecule_schedule(0)
    assert s.get_molecule_schedule(0).morph("clj", "charge", 0.4, -0.2, 0.0) == 0.0
    assert s.morph("clj", "charge", 0.4, -0.2, 0.0) == pytest.approx(0.4)


def test_ml_embedding_stages_fraction():
    """Each embedding stage takes the given fraction of lambda in every schedule."""
    ml_schedule = LambdaSchedule.standard_morph()
    ml_schedule.add_charge_scale_stages()

    schedule = LambdaSchedule.standard_morph()
    schedule.set_molecule_schedule(0, ml_schedule)

    s = ml_embedding_stages(schedule, 0, 1, 0.1)

    lambdas = (0.0, 0.05, 0.1, 0.9, 0.95, 1.0)
    expected_embed = (1.0, 0.5, 0.0, 0.0, 0.5, 1.0)

    for sched in (s, s.get_molecule_schedule(0)):
        for lam, embed in zip(lambdas, expected_embed):
            assert sched.morph("qmff", "embed", 1.0, 1.0, lam) == pytest.approx(embed)


def test_ml_embedding_stages_decoupled():
    """Only the stage that switches the embedding off is added for decoupling."""
    from somd2._utils._schedules import decouple

    q0 = 0.4

    s = ml_embedding_stages(decouple(), 0, 1, 0.1, decoupled=True)

    assert s.get_stages() == ["embedding_off", "decharge", "decouple"]

    ml = s.get_molecule_schedule(0)
    lambdas = (0.0, 0.05, 0.1, 1.0)
    expected_embed = (1.0, 0.5, 0.0, 0.0)
    expected_ml = (0.0, 0.5 * q0, q0, 0.0)

    for lam, embed, charge in zip(lambdas, expected_embed, expected_ml):
        assert s.morph("qmff", "embed", 1.0, 1.0, lam) == pytest.approx(embed)
        assert ml.morph("clj", "charge", q0, 0.0, lam) == pytest.approx(charge)
