"""Row-level security, proved through the role the API actually uses.

Every assertion here runs as `policypilot_app`, a non-owner role, over raw SQL
rather than through the retrieval code. That is deliberate: it shows the
database refuses to hand over the rows, so no amount of carelessness in Python
can leak them. Filtering after retrieval would pass a test written against the
API and fail this one.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from policypilot.db.session import apply_groups

PUBLIC = "Employees receive 24 days of annual leave."
FINANCE_ONLY = "Band 7 engineers are paid between 42 and 58 lakh."
LEADERSHIP_ONLY = "The Q3 reduction affects 12 roles in the Pune office."


async def _seed(owner_session) -> None:
    """Insert as the owner, which RLS does not apply to."""
    await owner_session.execute(
        text(
            """
            insert into documents
              (id, path, title, department, acl, checksum)
            values
              (1, 'hr/leave-policy.md', 'Leave Policy', 'hr', '{all}', 'c1'),
              (2, 'finance/salary-bands.md', 'Salary Bands', 'finance',
                  '{finance,leadership}', 'c2'),
              (3, 'leadership/layoff-plan.md', 'Layoff Plan', 'leadership',
                  '{leadership}', 'c3')
            """
        )
    )
    await owner_session.execute(
        text(
            """
            insert into chunks (document_id, ord, heading, content, acl) values
              (1, 0, 'Annual leave',  :public,     '{all}'),
              (2, 0, 'Engineering',   :finance,    '{finance,leadership}'),
              (3, 0, 'Scope',         :leadership, '{leadership}')
            """
        ),
        {"public": PUBLIC, "finance": FINANCE_ONLY, "leadership": LEADERSHIP_ONLY},
    )
    await owner_session.commit()


async def _visible_to(app_engine, groups) -> set[str]:
    """Everything the app role can read with these groups, by raw SQL."""
    async with async_sessionmaker(app_engine, expire_on_commit=False)() as session:
        async with session.begin():
            if groups is not None:
                await apply_groups(session, groups)
            rows = await session.scalars(text("select content from chunks"))
            return set(rows)


@pytest.fixture
async def seeded(owner_session, app_engine):
    await _seed(owner_session)
    return app_engine


async def test_an_ordinary_employee_sees_only_public_text(seeded):
    assert await _visible_to(seeded, ["all"]) == {PUBLIC}


async def test_finance_sees_salary_bands_but_not_the_layoff_plan(seeded):
    visible = await _visible_to(seeded, ["all", "finance"])

    assert FINANCE_ONLY in visible
    assert LEADERSHIP_ONLY not in visible


async def test_leadership_sees_both_restricted_documents(seeded):
    visible = await _visible_to(seeded, ["all", "finance", "leadership"])

    assert visible == {PUBLIC, FINANCE_ONLY, LEADERSHIP_ONLY}


async def test_with_no_groups_set_at_all_nothing_is_readable(seeded):
    """Failing closed: a request that forgets to set its groups reads nothing."""
    assert await _visible_to(seeded, None) == set()


async def test_an_empty_group_list_reads_nothing(seeded):
    assert await _visible_to(seeded, []) == set()


async def test_a_direct_query_for_restricted_text_returns_nothing(seeded):
    """Even naming the row explicitly does not get it out."""
    async with async_sessionmaker(seeded, expire_on_commit=False)() as session:
        async with session.begin():
            await apply_groups(session, ["all", "engineering"])
            found = await session.scalar(
                text("select count(*) from chunks where content = :c"), {"c": FINANCE_ONLY}
            )
            by_id = await session.scalar(text("select count(*) from chunks where document_id = 2"))

    assert found == 0
    assert by_id == 0


async def test_restricted_documents_are_hidden_too_not_just_their_chunks(seeded):
    """Otherwise the title alone tells you a layoff plan exists."""
    async with async_sessionmaker(seeded, expire_on_commit=False)() as session:
        async with session.begin():
            await apply_groups(session, ["all"])
            titles = set(await session.scalars(text("select title from documents")))

    assert titles == {"Leave Policy"}


async def test_groups_do_not_survive_into_the_next_transaction(seeded):
    """The pooled-connection leak: SET LOCAL must not outlive its transaction.

    A plain SET would leave one user's groups on the connection for whoever
    borrows it next, and nothing in a single-user test would notice.
    """
    maker = async_sessionmaker(seeded, expire_on_commit=False)

    async with maker() as privileged:
        async with privileged.begin():
            await apply_groups(privileged, ["all", "leadership"])
            assert LEADERSHIP_ONLY in set(
                await privileged.scalars(text("select content from chunks"))
            )

        # Same session, same pooled connection, new transaction, no groups set.
        async with privileged.begin():
            leaked = set(await privileged.scalars(text("select content from chunks")))

    assert leaked == set(), "the previous transaction's groups leaked into this one"


async def test_the_app_role_cannot_turn_row_level_security_off(seeded):
    """A leak would also follow from the app role being able to disable RLS."""
    async with async_sessionmaker(seeded, expire_on_commit=False)() as session:
        with pytest.raises(Exception, match="must be owner|permission denied"):
            async with session.begin():
                await session.execute(text("alter table chunks disable row level security"))


async def test_the_app_role_cannot_read_through_a_new_policy_of_its_own(seeded):
    async with async_sessionmaker(seeded, expire_on_commit=False)() as session:
        with pytest.raises(Exception, match="must be owner|permission denied"):
            async with session.begin():
                await session.execute(
                    text("create policy sneaky on chunks for select using (true)")
                )


@pytest.mark.parametrize(
    "injected",
    ["all,leadership", "all', true); select 1; --", "all,finance"],
)
async def test_group_values_cannot_be_injected_to_widen_access(seeded, injected):
    """`app.groups` is set through set_config() with a bind parameter.

    A caller who smuggles a comma into one group name would otherwise grant
    themselves a second group, so a comma is refused outright.
    """
    with pytest.raises(ValueError, match="cannot contain a comma"):
        async with async_sessionmaker(seeded, expire_on_commit=False)() as session:
            async with session.begin():
                await apply_groups(session, [injected])
