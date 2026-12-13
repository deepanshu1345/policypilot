# Local row-level security check

On the synthetic corpus, after ingestion, the following read-only check was run against the PostgreSQL container as the non-owner `policypilot_app` role:

```sh
docker compose exec -T db psql -U policypilot_app -d policypilot -v ON_ERROR_STOP=1 \
  -c "select count(*) as no_groups_visible from documents;" \
  -c "begin; select set_config('app.groups','all,finance',true); select count(*) as finance_visible from documents; select count(*) as forbidden_forecast_visible from documents where path='finance/budget-forecast.pdf'; commit;"
```

Observed: no groups could read 0 documents; `all,finance` could read 31; the leadership-only forecast was not visible (0 rows). The corpus at the time contained 40 fictional documents, with 10 restricted by the manifest. This is a limited local check, not a measurement of the whole application's leakage rate.

The database receives group membership from the application; the demo `X-User` header is not authentication. A real deployment would need an authenticated, trusted source of identity and group membership.
