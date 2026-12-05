-- One-time, additive migration for the optional browser pilot.
-- Give a dedicated login membership in emi_record_writer, and set RECORDING_DATABASE_URL
-- in the worker only. Export records with a separate owner connection.
begin;
create schema if not exists eval_private;
revoke all on schema eval_private from public;
do $$ begin
    if not exists (select from pg_roles where rolname='emi_record_writer') then
        create role emi_record_writer nologin;
    end if;
end $$;
create table if not exists eval_private.calls (
    room text primary key,
    recorded_at timestamptz not null default now(),
    payload jsonb not null
);
grant usage on schema eval_private to emi_record_writer;
grant insert (room,payload) on eval_private.calls to emi_record_writer;
create table if not exists eval_private.admissions (
    day date primary key,
    tokens integer not null
);
do $$ begin
    if not exists (select from pg_roles where rolname='emi_token_issuer') then
        create role emi_token_issuer nologin;
    end if;
end $$;
create or replace function eval_private.reserve_token(day_limit integer) returns boolean
language sql security definer set search_path=pg_catalog as $$
    with reserved as (
        insert into eval_private.admissions(day,tokens)
        select (now() at time zone 'UTC')::date,1 where day_limit > 0
        on conflict(day) do update set tokens=eval_private.admissions.tokens+1
            where eval_private.admissions.tokens < day_limit
        returning 1
    ) select exists(select from reserved);
$$;
revoke all on function eval_private.reserve_token(integer) from public;
grant usage on schema eval_private to emi_token_issuer;
grant execute on function eval_private.reserve_token(integer) to emi_token_issuer;
commit;
