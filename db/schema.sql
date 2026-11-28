-- voice-agent-evals: synthetic EMI helpline data (PLAN.md section 4).
-- All data is synthetic. Never load real customer or loan data here.
--
-- Tables live in their own schema `emi`, NOT `public`. Supabase exposes `public`
-- over its REST API to the anon key; `emi` is not exposed, so the data is only
-- reachable over a direct Postgres connection with the right role.
--
-- Safe to re-run: drops and recreates the `emi` schema.

drop schema if exists emi cascade;
create schema emi;

create table emi.customers (
    id            serial primary key,
    full_name     text not null,
    phone_last4   char(4) not null check (phone_last4 ~ '^[0-9]{4}$'),
    dob           date not null,
    language_pref text not null default 'en' check (language_pref in ('en', 'hinglish'))
);

create table emi.loans (
    id            serial primary key,
    customer_id   int not null references emi.customers (id),
    product       text not null,
    principal     numeric(12, 2) not null check (principal > 0),
    emi_amount    numeric(12, 2) not null check (emi_amount > 0),
    next_due_date date,                         -- null once the loan is closed
    outstanding   numeric(12, 2) not null check (outstanding >= 0),
    penalty       numeric(12, 2) not null default 0 check (penalty >= 0),
    status        text not null check (status in ('active', 'overdue', 'closed')),
    check (status <> 'closed' or (outstanding = 0 and next_due_date is null))
);

create table emi.payments (
    id       serial primary key,
    loan_id  int not null references emi.loans (id),
    paid_on  date not null,
    amount   numeric(12, 2) not null check (amount > 0)
);

create table emi.callback_requests (
    id          serial primary key,
    customer_id int not null references emi.customers (id),
    reason      text not null check (length(reason) between 3 and 500),
    created_at  timestamptz not null default now()
);

create index on emi.loans (customer_id);
create index on emi.payments (loan_id);
create index on emi.customers (phone_last4, dob);

-- ---------------------------------------------------------------------------
-- The only write path for the agent: one insert-only function.
-- SECURITY DEFINER runs it with the owner's rights, so the agent role itself
-- never gets INSERT/UPDATE/DELETE on any table.
-- ---------------------------------------------------------------------------
create function emi.request_callback(p_customer_id int, p_reason text)
returns int
language plpgsql
security definer
set search_path = emi, pg_temp
as $$
declare
    new_id int;
begin
    if not exists (select 1 from emi.customers where id = p_customer_id) then
        raise exception 'unknown customer %', p_customer_id;
    end if;
    insert into emi.callback_requests (customer_id, reason)
    values (p_customer_id, left(trim(p_reason), 500))
    returning id into new_id;
    return new_id;
end;
$$;

revoke all on function emi.request_callback(int, text) from public;

-- ---------------------------------------------------------------------------
-- Read-only role for the agent. Created NOLOGIN here; db/seed.py turns on
-- LOGIN and sets the password from AGENT_DB_PASSWORD, so no secret lives in SQL.
-- ---------------------------------------------------------------------------
do $$
begin
    if not exists (select 1 from pg_roles where rolname = 'agent_ro') then
        create role agent_ro nologin;
    end if;
end;
$$;

revoke all on schema emi from public;
grant usage on schema emi to agent_ro;
grant select on emi.customers, emi.loans, emi.payments to agent_ro;
grant execute on function emi.request_callback(int, text) to agent_ro;
-- Deliberately NOT granted: select on callback_requests, any insert/update/delete.

-- Note: don't set default_transaction_read_only on this role. It would also
-- block the insert inside request_callback(). Grants alone keep it read-only.
alter role agent_ro set statement_timeout = '3s';
